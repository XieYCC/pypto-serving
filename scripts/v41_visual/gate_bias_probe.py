# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the pinned V4.1 W8A8 gate on one device with two bias vectors and compare against CPU references.

This imports pypto-lib's own ``l2_gate`` program and golden harness; it does not modify pypto-lib. It
checks the operator-level mechanism the visual prefill relies on: the correction bias is a per-launch
input, so an image segment can bind ``bias_vl`` while text keeps ``bias`` on the same resident program.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import VERIFIED, check, checks_table, now_iso, summary_counts, write_report  # noqa: E402

MODEL_DIR = "models/deepseek_v4_1_flash_w8a8"


def _serving_route(ffn_input, weight, bias, top_k):
    """Replicates pypto_serving.model.deepseek_v41.visual_reference.VisualReference.route (temperature 1)."""
    logits = F.linear(ffn_input.float(), weight.float())
    scores = F.softplus(logits).sqrt()
    indices = (scores + bias).topk(top_k).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(1, keepdim=True) + 1e-20)
    return weights * 1.5, indices


def _load_bias_file(path, n_experts):
    data = torch.load(path, map_location="cpu")
    if isinstance(data, dict) and "bias" in data and "bias_vl" in data:
        bias, vl = data["bias"].float(), data["bias_vl"].float()
    else:
        raise ValueError("bias file must hold tensors named 'bias' and 'bias_vl'")
    if bias.shape != (n_experts,) or vl.shape != (n_experts,):
        raise ValueError(f"bias vectors must have shape ({n_experts},)")
    return bias, vl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pypto-lib", default=os.environ.get("PYPTO_LIB_ROOT"),
                        help="pypto-lib checkout (default: $PYPTO_LIB_ROOT or <repo>/pypto-lib)")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--platform", choices=["a2a3"], default="a2a3")
    parser.add_argument("--sim", action="store_true", help="Run on the simulator instead of a device")
    parser.add_argument("--tokens", type=int, default=17, help="Active rows; the rest of the slab stays zero")
    parser.add_argument("--bias-file", help="Optional .pt with real 'bias' and 'bias_vl' tensors for one layer")
    parser.add_argument("--out-dir", required=True)
    opts = parser.parse_args()
    torch.set_num_threads(8)

    lib = Path(opts.pypto_lib or Path(__file__).resolve().parents[2] / "pypto-lib").resolve()
    model_dir = lib / MODEL_DIR
    sys.path.insert(0, str(model_dir))
    sys.path.insert(0, str(lib))
    gate = importlib.import_module("gate")
    golden = importlib.import_module("golden")
    rows, dim, experts, top_k = gate.VALIDATION_ROWS, gate.D, gate.N_EXPERTS, gate.TOPK
    count = min(max(opts.tokens, 1), rows)

    weight = torch.randn(experts, dim, generator=torch.Generator().manual_seed(4102)) * dim**-0.5
    source = torch.randn(rows, dim, generator=torch.Generator().manual_seed(4103)).bfloat16()
    text_bias = torch.linspace(-0.25, 0.25, experts)
    visual_bias = -text_bias
    if opts.bias_file:
        text_bias, visual_bias = _load_bias_file(opts.bias_file, experts)

    config = dict(backend_type=opts.platform, execution_mode=opts.sim, device_id=opts.device)
    compare = {"codes": golden.ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0),
               "scales": golden.ratio_allclose(atol=0.0, rtol=1e-6, max_error_ratio=0.0),
               "indices": golden.ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0),
               "weights": golden.ratio_allclose(atol=1e-6, rtol=3e-5, max_error_ratio=0.0)}
    report = {"generated_at": now_iso(), "pypto_lib": str(lib), "device": opts.device, "sim": opts.sim,
              "tokens": count, "experts": experts, "top_k": top_k, "bias_source": opts.bias_file or "synthetic",
              "runs": {}}
    device_indices = {}
    for label, bias in (("text", text_bias), ("visual", visual_bias)):
        specs = [golden.TensorSpec("source", [rows, dim], torch.bfloat16, init_value=source),
                 golden.TensorSpec("gate_weight", [experts, dim], torch.float32, init_value=weight),
                 golden.TensorSpec("gate_bias", [experts], torch.float32, init_value=bias),
                 golden.ScalarSpec("num_tokens", torch.int32, count),
                 golden.TensorSpec("codes", [rows, dim], torch.int8),
                 golden.TensorSpec("scales", [1, rows], torch.float32),
                 golden.TensorSpec("indices", [rows, top_k], torch.int32),
                 golden.TensorSpec("weights", [rows, top_k], torch.float32)]
        result = golden.run(gate.l2_gate, specs, golden_fn=gate.golden_gate, config=config, compare_fn=compare,
                            return_tensors=True)
        active = source[:count]
        ref_weights, ref_indices = gate.golden_gate_reference(active, weight, bias)
        serv_weights, serv_indices = _serving_route(active, weight, bias, top_k)
        entry = {"passed": result.passed, "error": result.error, "work_dir": str(result.work_dir),
                 "execution_time": result.execution_time}
        if result.tensors and "indices" in result.tensors:
            dev_idx = result.tensors["indices"][:count].long()
            dev_w = result.tensors["weights"][:count]
            entry["device_matches_lib_golden_ids"] = bool(torch.equal(dev_idx, ref_indices.long()))
            entry["device_matches_lib_golden_weights"] = bool(torch.allclose(dev_w, ref_weights, atol=1e-6, rtol=3e-5))
            entry["device_matches_serving_ids"] = bool(torch.equal(dev_idx, serv_indices))
            entry["device_matches_serving_weights"] = bool(
                torch.allclose(dev_w, serv_weights.float(), atol=1e-6, rtol=3e-5))
            device_indices[label] = set(tuple(sorted(row.tolist())) for row in dev_idx)
            entry["inactive_rows_zero"] = bool((result.tensors["indices"][count:] == 0).all())
        report["runs"][label] = entry

    if "text" in device_indices and "visual" in device_indices:
        differing = sum(1 for a, b in zip(device_indices["text"], device_indices["visual"], strict=True) if a != b)
        report["rows_with_different_experts"] = differing
        report["fraction_rows_differ"] = round(differing / count, 4)

    checks = []
    for label, entry in report["runs"].items():
        checks.append(check(f"gate.{label}.device_vs_golden", entry["passed"],
                            f"passed={entry['passed']} error={entry.get('error')} time={entry.get('execution_time')}"))
        if "device_matches_lib_golden_ids" in entry:
            checks.append(check(f"gate.{label}.ids_exact", entry["device_matches_lib_golden_ids"]
                                and entry["device_matches_serving_ids"], json.dumps(
                                    {k: v for k, v in entry.items() if k.startswith("device_")})))
            checks.append(check(f"gate.{label}.weights_close",
                                entry["device_matches_lib_golden_weights"] and entry["device_matches_serving_weights"],
                                "atol=1e-6 rtol=3e-5"))
    if "fraction_rows_differ" in report:
        checks.append(check("gate.bias_rebind_changes_routes", report["fraction_rows_differ"] > 0.0,
                            f"{report['rows_with_different_experts']}/{count} rows select different experts"))
    report["checks"] = checks
    report["summary"] = summary_counts(checks)
    md = [f"# Gate bias probe -- device {opts.device}{' (simulator)' if opts.sim else ''}", "",
          f"Generated {report['generated_at']}. pypto-lib `{lib}`. bias source: {report['bias_source']}.", "",
          checks_table(checks), "", "```json", json.dumps(report, indent=1, default=str), "```", ""]
    paths = write_report(opts.out_dir, "gate_bias_probe", report, "\n".join(md))
    print("\n".join(md[:6 + len(checks)]))
    print(f"wrote {paths[0]}")
    return 0 if all(c["status"] == VERIFIED for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
