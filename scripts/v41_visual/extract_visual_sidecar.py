# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build, verify and measure the visual sidecar: exactly the tensors the visual path reads from the
official DeepSeek V4.1 Flash-1214 directory.

``measure`` reads only the safetensors headers of the Hugging Face shards through HTTP range requests
(no weight bytes) and records dtype, shape and byte size per tensor. ``build`` copies those tensors
from a local official checkpoint into a sidecar directory that works directly as ``--source`` for
``examples/v41_a3_visual_prefill.py``. ``verify`` checks a sidecar against its manifest and the list.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import VERIFIED, check, checks_table, now_iso, summary_counts, write_report  # noqa: E402

REPO_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"
TRUNK_LAYERS = 40
FAMILIES = {
    "vision": r"vision\..+",
    "aligner": r"aligner\..+",
    "image_bounds": r"image_(start|newline|end)",
    "trunk_bias_vl": r"layers\.\d+\.ffn\.gate\.bias_vl",
    "mtp_bias_vl": r"mtp\.\d+\.ffn\.gate\.bias_vl",
}
SESSION_FAMILIES = {
    "gate_bias": r"layers\.\d+\.ffn\.gate\.bias",
    "gate_weight": r"layers\.\d+\.ffn\.gate\.weight",
    "embedding": r"embed\.weight",
}
INDEX_NAME = "model.safetensors.index.json"
MANIFEST_NAME = "sidecar_manifest.json"


def family_of(name, families=FAMILIES):
    for family, pattern in families.items():
        if re.fullmatch(pattern, name):
            return family
    return None


def required_names(index_keys):
    """Names of every tensor the visual path reads, grouped by family, in index order."""
    groups = defaultdict(list)
    for key in sorted(index_keys):
        family = family_of(key)
        if family:
            groups[family].append(key)
    return dict(groups)


def tensor_digest(tensor):
    data = tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def load_index(directory):
    path = Path(directory) / INDEX_NAME
    if not path.is_file():
        raise SystemExit(f"{path} not found")
    return json.loads(path.read_text(encoding="utf-8"))["weight_map"]


def fetch_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": "v41-visual-sidecar/1"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def read_header(url):
    """Read one safetensors header with two range requests. Returns (header dict, status) or (None, reason)."""
    def ranged(start, length):
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}",
                                                       "User-Agent": "v41-visual-sidecar/1"})
        with urllib.request.urlopen(request, timeout=120) as response:
            if response.status != 206:
                raise RuntimeError(f"range request not honoured (HTTP {response.status})")
            return response.read(length)

    try:
        (size,) = struct.unpack("<Q", ranged(0, 8))
        return json.loads(ranged(8, size)), "ok"
    except (RuntimeError, OSError, ValueError) as exc:
        return None, str(exc)[:160]


def measure(repo, revision, out_dir):
    base = f"https://huggingface.co/{repo}/resolve/{revision}"
    weight_map = fetch_json(f"{base}/{INDEX_NAME}")["weight_map"]
    names = required_names(weight_map)
    wanted = {n for group in names.values() for n in group}
    optional = {k for k in weight_map if family_of(k, SESSION_FAMILIES)}
    shards = sorted({weight_map[n] for n in wanted | optional})
    headers, refused = {}, {}
    for shard in shards:
        header, status = read_header(f"{base}/{shard}")
        if header is None:
            refused[shard] = status
        else:
            headers[shard] = header
    tensors = {}
    for name in sorted(wanted | optional):
        shard = weight_map[name]
        header = headers.get(shard, {}).get(name)
        if header is None:
            tensors[name] = {"shard": shard, "measured": False}
            continue
        begin, end = header["data_offsets"]
        tensors[name] = {"shard": shard, "dtype": header["dtype"], "shape": header["shape"], "bytes": end - begin,
                         "measured": True, "family": family_of(name) or family_of(name, SESSION_FAMILIES),
                         "required": name in wanted}
    summary = {}
    for family in list(FAMILIES) + list(SESSION_FAMILIES):
        rows = [t for t in tensors.values() if t.get("family") == family]
        summary[family] = {"tensors": len(rows), "bytes": sum(t.get("bytes", 0) for t in rows),
                           "measured": sum(1 for t in rows if t["measured"])}
    required_bytes = sum(t.get("bytes", 0) for t in tensors.values() if t["required"] and t["measured"])
    report = {"generated_at": now_iso(), "repo": repo, "revision": revision, "index_url": f"{base}/{INDEX_NAME}",
              "shards_in_index": len(set(weight_map.values())), "tensors_in_index": len(weight_map),
              "headers_read": len(headers), "headers_refused": refused, "families": summary,
              "required_tensors": len(wanted), "required_bytes": required_bytes,
              "required_mib": round(required_bytes / 2**20, 2), "tensors": tensors}
    path = Path(out_dir) / "visual_sidecar_tensors.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "tensors"}, indent=1))
    print(f"wrote {path}")
    return 0 if not refused else 1


def build(source, out, include_session, include_embedding):
    weight_map = load_index(source)
    names = required_names(weight_map)
    if include_session:
        for key in sorted(weight_map):
            family = family_of(key, SESSION_FAMILIES)
            if family and (family != "embedding" or include_embedding):
                names.setdefault(family, []).append(key)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    from safetensors import safe_open
    from safetensors.torch import save_file

    manifest = {"created_at": now_iso(), "source": str(Path(source).resolve()), "tensors": {}}
    new_index = {}
    for family, members in names.items():
        payload = {}
        for name in members:
            shard = weight_map[name]
            with safe_open(Path(source) / shard, framework="pt", device="cpu") as handle:
                tensor = handle.get_tensor(name)
            payload[name] = tensor
            manifest["tensors"][name] = {"family": family, "dtype": str(tensor.dtype).replace("torch.", ""),
                                         "shape": list(tensor.shape), "bytes": tensor.numel() * tensor.element_size(),
                                         "sha256": tensor_digest(tensor), "file": f"{family}.safetensors"}
            new_index[name] = f"{family}.safetensors"
        save_file(payload, str(out / f"{family}.safetensors"), metadata={"format": "pt"})
    manifest["tensor_count"] = len(manifest["tensors"])
    manifest["total_bytes"] = sum(t["bytes"] for t in manifest["tensors"].values())
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    (out / INDEX_NAME).write_text(json.dumps({"weight_map": new_index}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "tensors": manifest["tensor_count"], "mib": round(manifest["total_bytes"] / 2**20, 2),
                      "files": sorted(set(new_index.values()))}))
    return 0


def verify(sidecar, list_path):
    from safetensors import safe_open

    sidecar = Path(sidecar)
    manifest = json.loads((sidecar / MANIFEST_NAME).read_text(encoding="utf-8"))
    expected = None
    if list_path:
        measured = json.loads(Path(list_path).read_text(encoding="utf-8"))["tensors"]
        expected = {k: v for k, v in measured.items() if v.get("required")}
    checks, actual = [], {}
    for file in sorted({t["file"] for t in manifest["tensors"].values()}):
        with safe_open(sidecar / file, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                tensor = handle.get_tensor(name)
                actual[name] = {"dtype": str(tensor.dtype).replace("torch.", ""), "shape": list(tensor.shape),
                                "bytes": tensor.numel() * tensor.element_size(), "sha256": tensor_digest(tensor)}
    mismatched = [n for n, t in manifest["tensors"].items()
                  if actual.get(n) is None or any(actual[n][k] != t[k] for k in ("dtype", "shape", "bytes", "sha256"))]
    checks.append(check("sidecar.matches_manifest", not mismatched and len(actual) == len(manifest["tensors"]),
                        f"{len(mismatched)} mismatched of {len(manifest['tensors'])}: {mismatched[:5]}"))
    families = {t["family"] for t in manifest["tensors"].values()}
    checks.append(check("sidecar.all_families_present", families == set(FAMILIES), str(sorted(families))))
    if expected is not None:
        missing = [n for n in expected if n not in actual]
        shape_diff = [n for n in expected if n in actual and (actual[n]["shape"] != expected[n]["shape"]
                                                              or actual[n]["dtype"] != expected[n]["dtype"])]
        checks.append(check("sidecar.matches_tensor_list", not missing and not shape_diff,
                            f"missing={missing[:5]} shape_or_dtype_diff={shape_diff[:5]}"))
    total = sum(t["bytes"] for t in actual.values())
    report = {"generated_at": now_iso(), "sidecar": str(sidecar), "tensors": len(actual), "bytes": total,
              "mib": round(total / 2**20, 2), "checks": checks, "summary": summary_counts(checks)}
    md = ["# Visual sidecar verification", "", checks_table(checks), ""]
    paths = write_report(str(sidecar), "sidecar_verify", report, "\n".join(md))
    print("\n".join(md))
    print(f"wrote {paths[0]}")
    return 0 if all(c["status"] == VERIFIED for c in checks) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    m = sub.add_parser("measure", help="Read safetensors headers from Hugging Face with range requests")
    m.add_argument("--repo", default=REPO_ID)
    m.add_argument("--revision", default=REVISION)
    m.add_argument("--out-dir", required=True)
    b = sub.add_parser("build", help="Copy the visual tensors from a local official checkpoint into a sidecar")
    b.add_argument("--source", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--include-session-tensors", action="store_true",
                   help="Also copy layers.N.ffn.gate.{bias,weight}, which the A3 session reads")
    b.add_argument("--include-embedding", action="store_true",
                   help="Also copy embed.weight (large); the A3 rotation check reads seven rows of it")
    v = sub.add_parser("verify", help="Verify a sidecar directory against its manifest and the tensor list")
    v.add_argument("--sidecar", required=True)
    v.add_argument("--list", help="visual_sidecar_tensors.json written by measure")
    opts = parser.parse_args()
    if opts.mode == "measure":
        return measure(opts.repo, opts.revision, opts.out_dir)
    if opts.mode == "build":
        return build(opts.source, opts.out, opts.include_session_tensors, opts.include_embedding)
    return verify(opts.sidecar, opts.list)


if __name__ == "__main__":
    sys.exit(main())
