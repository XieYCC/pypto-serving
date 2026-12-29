# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare two files written by text_logits_probe.py or the example's --logits-out (first-step logits)."""

from __future__ import annotations

import argparse
import json
import sys

import torch


def load_logits(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, torch.Tensor):
        payload = {"logits": payload}
    logits = payload["logits"]
    if not logits.is_floating_point() or not logits.numel() or not torch.isfinite(logits).all():
        raise ValueError(f"Expected finite, nonempty floating-point logits in {path}")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--require-bf16-linears", action="store_true")
    opts = parser.parse_args()
    base = load_logits(opts.baseline)
    cand = load_logits(opts.candidate)
    if opts.require_bf16_linears and base.get("precision") != "bf16-linears":
        parser.error("Expected a reference exported with --bf16-linears")
    a, b = base["logits"].float(), cand["logits"].float()
    report = {"baseline": opts.baseline, "candidate": opts.candidate, "shape_equal": a.shape == b.shape}
    if a.shape != b.shape:
        report.update(passed=False, reason=f"shape {tuple(a.shape)} versus {tuple(b.shape)}")
    else:
        diff = (a - b).abs()
        strict = torch.equal(a, b)
        loose = torch.allclose(a, b, atol=opts.atol, rtol=opts.rtol)
        same_argmax = torch.equal(a.argmax(-1), b.argmax(-1))
        report.update(
            passed=bool(loose and same_argmax), bit_identical=bool(strict), close=bool(loose),
            same_argmax=bool(same_argmax), max_abs_diff=float(diff.max()), mean_abs_diff=float(diff.mean()),
            baseline_greedy=base.get("greedy"), candidate_greedy=cand.get("greedy"),
            greedy_equal=(base["greedy"] == cand["greedy"] if "greedy" in base and "greedy" in cand else None),
            atol=opts.atol, rtol=opts.rtol,
        )
    print(json.dumps(report, indent=1))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
