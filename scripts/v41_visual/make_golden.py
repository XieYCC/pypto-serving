# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build or verify golden references for the V4.1 CPU visual reference with scaled synthetic weights.

The goldens anchor pypto-serving's own CPU reference (layout, preprocessing, vision features, per-row
gate routing with ``bias`` versus ``bias_vl``, Engram windows and masking). They are computed from
deterministic synthetic weights because no official checkpoint was available on the build machine, so
they are a regression anchor for the code, not a measure of model accuracy. Run with ``--verify`` on
another machine to prove the CPU side reproduces bit for bit before any device comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from _common import VERIFIED, check, checks_table, now_iso, summary_counts, write_report  # noqa: E402

from pypto_serving.model.deepseek_v41.visual_reference import Prompt, VisualReference, prepare_prompt  # noqa: E402

WIDTH, HEADS, BLOCKS, MLP, ALIGN, HIDDEN, EXPERTS = 256, 16, 4, 1024, 1024, 5120, 384
PATTERN = re.compile(
    r"^(?:(image_start|image_newline|image_end)|(vision\.patch_embed\.proj|vision\.norm|aligner\.w[12]|"
    r"vision\.blocks\.(\d+)\.(norm1|norm2|attn\.wqkv|attn\.wo|mlp\.w[12])|layers\.(\d+)\.ffn\.gate)\.(weight|bias|bias_vl))$"
)
SHAPES = {
    "vision.patch_embed.proj": {"weight": (WIDTH, 3 * 14 * 14), "bias": (WIDTH,)},
    "vision.norm": {"weight": (WIDTH,)},
    "aligner.w1": {"weight": (ALIGN, 9 * WIDTH), "bias": (ALIGN,)},
    "aligner.w2": {"weight": (HIDDEN, ALIGN), "bias": (HIDDEN,)},
    "vision.blocks.*.*norm1": {"weight": (WIDTH,)},
    "vision.blocks.*.*norm2": {"weight": (WIDTH,)},
    "vision.blocks.*.*attn.wqkv": {"weight": (3 * WIDTH, WIDTH), "bias": (3 * WIDTH,)},
    "vision.blocks.*.*attn.wo": {"weight": (WIDTH, WIDTH), "bias": (WIDTH,)},
    "vision.blocks.*.*mlp.w1": {"weight": (2 * MLP, WIDTH)},
    "vision.blocks.*.*mlp.w2": {"weight": (WIDTH, MLP)},
    "layers.*.*ffn.gate": {"weight": (EXPERTS, HIDDEN), "bias": (EXPERTS,), "bias_vl": (EXPERTS,)},
}


def _seed(name):
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % 2**31


class ScaledWeights:
    """Deterministic synthetic reader: every tensor is derived from its name and scaled like an init."""

    def __init__(self):
        self.cache = {}

    def tensor(self, name):
        if name in self.cache:
            return self.cache[name]
        match = PATTERN.match(name)
        if not match:
            raise KeyError(f"visual reference requested an unknown tensor: {name}")
        if match.group(1):
            shape, kind = (HIDDEN,), "weight"
        else:
            kind = match.group(6)
            key = re.sub(r"(blocks|layers)\.\d+\.", r"\1.*.*", name)[: -len(kind) - 1]
            shape = SHAPES[key][kind]
        generator = torch.Generator().manual_seed(_seed(name))
        if kind == "weight" and len(shape) == 2:
            value = torch.randn(*shape, generator=generator) / shape[1] ** 0.5
        elif kind == "weight" and match.group(1) is None:
            value = 1.0 + 0.02 * torch.randn(*shape, generator=generator)
        elif name.startswith("layers."):
            value = 0.3 * torch.randn(*shape, generator=generator)
        else:
            value = 0.01 * torch.randn(*shape, generator=generator)
            if name.startswith("image_"):
                value = value + 0.5
        self.cache[name] = value
        return value


def digest(tensor):
    data = tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def _stats(tensor):
    value = tensor.float()
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "sha256": digest(tensor),
            "finite": bool(torch.isfinite(value).all()), "mean": round(float(value.mean()), 6),
            "std": round(float(value.std()), 6)}


def _boundary_tensor(name):
    return ScaledWeights().tensor(name)


def compute(images_dir):
    """Recompute every golden from scratch. Returns a plain-data dict."""
    manifest = json.loads((images_dir / "manifest.json").read_text(encoding="utf-8"))
    names = sorted(manifest["images"])
    reference = VisualReference(ScaledWeights(), blocks=BLOCKS, heads=HEADS)
    out = {"weights": {"kind": "scaled-synthetic", "width": WIDTH, "heads": HEADS, "blocks": BLOCKS,
                       "hidden": HIDDEN, "experts": EXPERTS}, "images": {}}
    for name in names:
        with Image.open(images_dir / manifest["images"][name]["file"]) as pil:
            single = prepare_prompt([129264], [pil.convert("RGB")])
        image = single.images[0]
        encoded = reference.encode(image)
        out["images"][name] = {
            "grid": [image.grid.height, image.grid.width], "tokens": len(image.types),
            "token_types": image.types.tolist(), "patches": _stats(image.patches), "features": _stats(encoded),
            "types_match_grid": list(image.types) == list(image.grid.token_types()),
        }
    first = names[0]
    with Image.open(images_dir / manifest["images"][first]["file"]) as pil:
        prompt = prepare_prompt([101, 129264, 102, 103], [pil.convert("RGB")])
    out["prompt"] = {"ids": prompt.ids.tolist(), "types": prompt.types.tolist(),
                     "text_mask_sha256": digest(prompt.text_mask)}
    embedded = reference.embeddings(prompt, lambda ids: torch.zeros(len(ids), HIDDEN, dtype=torch.bfloat16))
    out["prompt"]["embedded_image_rows_sha256"] = digest(embedded[1:-2])
    out["prompt"]["embedded_text_rows_all_zero"] = bool((embedded[[0, -2, -1]] == 0).all())

    gate_reader = ScaledWeights()
    rows = len(prompt.ids)
    ffn = torch.randn(rows, HIDDEN, generator=torch.Generator().manual_seed(7)).bfloat16()
    text_only = Prompt(prompt.ids, torch.full_like(prompt.types, -1), ())
    out["routes"] = {}
    for layer in (0, 20, 39):
        weights_vl, ids_vl = reference.route(prompt, ffn, layer)
        weights_t, ids_t = reference.route(text_only, ffn, layer)
        image_rows = ~prompt.text_mask
        out["routes"][str(layer)] = {
            "text_rows_first": ids_t[0].tolist(), "image_rows_with_vl_first": ids_vl[1].tolist(),
            "image_rows_with_text_bias_first": ids_t[1].tolist(),
            "image_rows_where_bias_changes_experts": int((ids_vl[image_rows] != ids_t[image_rows]).any(1).sum()),
            "image_rows": int(image_rows.sum()),
            "text_rows_identical_under_both_prompts": bool(torch.equal(ids_vl[prompt.text_mask], ids_t[prompt.text_mask])),
            "weights_sum_x": round(float(weights_vl[0].sum()), 6),
            "weights_sha256": digest(weights_vl),
        }

    token_map = torch.arange(200_000)
    windows = prompt.windows(token_map, -1, depth=4)
    masked = prompt.apply_engram(torch.zeros(rows, 8), torch.ones(rows, 8))
    out["engram"] = {
        "first_image_row_window": windows[1].tolist(), "last_image_row_window": windows[-3].tolist(),
        "first_text_after_image_window": windows[-2].tolist(), "first_text_row_window": windows[0].tolist(),
        "image_windows_all_pad": bool((windows[1:-2] == -1).all()),
        "delta_suppressed_on_image_rows": bool((masked[1:-2] == 0).all() and (masked[[0, -2, -1]] == 1).all()),
    }
    out["boundaries"] = {name: _stats(_boundary_tensor(name)) for name in ("image_start", "image_newline", "image_end")}
    return out


def _diff(expected, actual, path=""):
    problems = []
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in sorted(set(expected) | set(actual)):
            problems += _diff(expected.get(key), actual.get(key), f"{path}.{key}")
    elif expected != actual:
        problems.append(f"{path}: expected {expected!r} got {actual!r}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", required=True, help="Directory written by gen_synthetic_images.py")
    parser.add_argument("--golden-dir", default=str(Path(__file__).resolve().parent / "golden"))
    parser.add_argument("--verify", action="store_true", help="Compare a fresh computation with the stored golden")
    parser.add_argument("--out-dir", help="Directory for the verify report (default: --golden-dir)")
    opts = parser.parse_args()
    golden_dir = Path(opts.golden_dir)
    torch.manual_seed(0)
    fresh = compute(Path(opts.images_dir))
    golden_path = golden_dir / "visual_reference_golden.json"
    if not opts.verify:
        golden_dir.mkdir(parents=True, exist_ok=True)
        fresh["generated_at"] = now_iso()
        fresh["torch"] = torch.__version__
        golden_path.write_text(json.dumps(fresh, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({"written": str(golden_path), "images": sorted(fresh["images"]),
                          "sha256": hashlib.sha256(golden_path.read_bytes()).hexdigest()}))
        return 0
    stored = json.loads(golden_path.read_text(encoding="utf-8"))
    problems = _diff({k: v for k, v in stored.items() if k not in ("generated_at", "torch")}, fresh)
    checks = [check("golden.visual_reference", not problems,
                    "all fields match" if not problems else "; ".join(problems[:5]))]
    report = {"generated_at": now_iso(), "torch": torch.__version__, "golden": str(golden_path),
              "problems": problems, "checks": checks, "summary": summary_counts(checks)}
    md = ["# Golden verification", "", checks_table(checks), ""]
    paths = write_report(opts.out_dir or str(golden_dir), "golden_verify", report, "\n".join(md))
    print("\n".join(md))
    print(f"wrote {paths[0]}")
    return 0 if checks[0]["status"] == VERIFIED else 1


if __name__ == "__main__":
    sys.exit(main())
