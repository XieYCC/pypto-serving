# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Diff a real checkpoint index against the A3 staging rules and the visual contract, in both directions.

The A3 staging code (``weights.py``) names its checkpoint tensors with f-strings. This script lifts
those patterns out of the source, turns them into regular expressions and checks (a) every pattern
finds at least one tensor in the index and (b) every index tensor matches at least one pattern or is
reported as unconsumed. It also checks the visual contract the prefill relies on: 40 trunk
``bias_vl`` vectors, the vision tower, the aligner and the three image boundary embeddings. No shard
is loaded; only the index and safetensors headers are read.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import VERIFIED, check, checks_table, now_iso, summary_counts, write_report  # noqa: E402

WEIGHTS_PY = REPO / "pypto_serving" / "model" / "deepseek_v41_a3" / "weights.py"
VISUAL_REFERENCE = REPO / "pypto_serving" / "model" / "deepseek_v41" / "visual_reference.py"
LITERAL = re.compile(r'f?"((?:layers|embed|image_|vision|aligner|dspark|mtp|draft)[^"]*)"')
PLACEHOLDER = re.compile(r"\{[a-z0-9_]+\}")


def staging_patterns():
    """Turn every checkpoint-name f-string in the staging code into an anchored regular expression.

    Strings ending in "." are prefixes that the code concatenates with a suffix; they match any
    tensor under that prefix.
    """
    numeric = ("{layer}", "{expert}", "{c1a_source}", "{i}")
    patterns = {}
    for source in (WEIGHTS_PY, VISUAL_REFERENCE):
        for raw in LITERAL.findall(source.read_text(encoding="utf-8")):
            if " " in raw:
                continue
            escaped = raw.replace(".", r"\.")
            regex = PLACEHOLDER.sub(lambda m: r"\d+" if m.group(0) in numeric else r"[A-Za-z0-9_.]+?", escaped)
            tail = r"[A-Za-z0-9_.]+" if raw.endswith(".") else ""
            patterns[raw] = re.compile("^" + regex + tail + "$")
    return patterns


INDEX_NAMES = ("quant_model_weights.safetensors.index.json", "model.safetensors.index.json")


def load_index(directory):
    directory = Path(directory)
    # Prefer the A3 loader index over a stale HF index left by conversion.
    for name in INDEX_NAMES:
        index = directory / name
        if index.is_file():
            return json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    single = sorted(directory.glob("*.safetensors"))
    if len(single) != 1:
        return None
    from safetensors import safe_open

    with safe_open(single[0], framework="pt", device="cpu") as shard:
        return {name: single[0].name for name in shard.keys()}


def vision_side_status(keys):
    """Whether the A3 W8A8 index already carries the tensors the visual path reads from the official directory."""
    from extract_visual_sidecar import FAMILIES, required_names

    present = required_names(keys)
    return {"present_families": {family: len(members) for family, members in present.items()},
            "missing_families": sorted(set(FAMILIES) - set(present)),
            "present": set(FAMILIES) <= set(present)}


def header_shapes(directory, names):
    from safetensors import safe_open

    shapes = {}
    for name in names:
        shard = Path(directory) / load_index(directory)[name]
        try:
            with safe_open(shard, framework="pt", device="cpu") as handle:
                slice_ = handle.get_slice(name)
                shapes[name] = {"shape": list(slice_.get_shape()), "dtype": slice_.get_dtype()}
        except Exception as exc:  # noqa: BLE001
            shapes[name] = {"error": str(exc)[:120]}
    return shapes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="A3 W8A8 checkpoint directory")
    parser.add_argument("--source-dir", help="Original Flash-1214 directory (vision tower, aligner, bias_vl)")
    parser.add_argument("--out-dir", required=True)
    opts = parser.parse_args()
    patterns = staging_patterns()
    report = {"generated_at": now_iso(), "patterns": len(patterns), "directories": {}}
    checks = []
    for label, directory in (("a3", opts.model_dir), ("source", opts.source_dir)):
        if not directory:
            continue
        weight_map = load_index(directory)
        entry = {"path": directory, "tensors": len(weight_map) if weight_map else None}
        if not weight_map:
            entry["error"] = f"no {INDEX_NAMES[0]} or {INDEX_NAMES[1]} and not exactly one safetensors shard"
            report["directories"][label] = entry
            checks.append(check(f"{label}.index", False, entry["error"]))
            continue
        keys = sorted(weight_map)
        matched = {key: [raw for raw, rx in patterns.items() if rx.match(key)] for key in keys}
        unconsumed = [key for key, hits in matched.items() if not hits]
        missing = [raw for raw, rx in patterns.items() if not any(rx.match(key) for key in keys)]
        families = Counter(re.sub(r"\d+", "N", k) for k in unconsumed)
        trunk_vl = [k for k in keys if re.fullmatch(r"layers\.\d+\.ffn\.gate\.bias_vl", k)
                    and int(k.split(".")[1]) < 40]
        other_vl = [k for k in keys if k.endswith("bias_vl") and k not in trunk_vl]
        vision = [k for k in keys if k.startswith("vision.")]
        aligner = [k for k in keys if k.startswith("aligner.")]
        bounds = [k for k in keys if k in ("image_start", "image_newline", "image_end")]
        entry.update({
            "unconsumed_families": dict(families.most_common(40)), "unconsumed_count": len(unconsumed),
            "missing_patterns": missing[:40], "missing_count": len(missing),
            "trunk_bias_vl": len(trunk_vl), "trunk_bias": sum(1 for k in keys if re.fullmatch(r"layers\.\d+\.ffn\.gate\.bias", k) and int(k.split(".")[1]) < 40),
            "other_bias_vl": other_vl[:10], "vision_tensors": len(vision), "aligner_tensors": aligner,
            "image_bounds": bounds,
            "sample_shapes": header_shapes(directory, [k for k in vision[:2] + aligner[:2] + bounds[:1]]),
        })
        if label == "a3":
            entry["vision_side"] = vision_side_status(keys)
        report["directories"][label] = entry
        if label == "source":
            checks.append(check("source.trunk_bias_vl_40", len(trunk_vl) == 40, f"{len(trunk_vl)} trunk bias_vl"))
            checks.append(check("source.vision_aligner_bounds", bool(vision) and len(aligner) >= 4 and len(bounds) == 3,
                                f"vision={len(vision)} aligner={aligner} bounds={bounds}"))
        checks.append(check(f"{label}.staging_patterns_covered", not missing, f"{len(missing)} missing: {missing[:8]}"))
        checks.append(check(f"{label}.no_unconsumed_tensors", not unconsumed,
                            f"{len(unconsumed)} unconsumed: {dict(families.most_common(8))}"))
        if label == "a3":
            side = entry["vision_side"]
            checks.append(check("a3.vision_side_status", True,
                                "W8A8 checkpoint contains the vision-side tensors; no sidecar needed"
                                if side["present"] else
                                f"W8A8 checkpoint lacks the vision-side tensors {side['missing_families']}; build the sidecar"))
    report["checks"] = checks
    report["summary"] = summary_counts(checks)
    md = ["# Weight coverage", "", checks_table(checks), "", "```json", json.dumps(report, indent=1, default=str), "```", ""]
    paths = write_report(opts.out_dir, "weight_coverage", report, "\n".join(md))
    print("\n".join(md[:6 + len(checks)]))
    print(f"wrote {paths[0]}")
    return 0 if all(c["status"] == VERIFIED for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
