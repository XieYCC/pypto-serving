# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU contracts for the visual validation runbook."""

import json
import sys
from pathlib import Path

import pytest
import torch

from examples.v41_visual_reference import expand_linears, expand_weight
from scripts.v41_visual import compare_logits, run_validation


def test_expand_linear_weights():
    if not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("FP4 requires the Flash-1214 PyTorch runtime")
    packed = torch.full((1, 16), 0xA7, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    decoded = expand_weight(packed, torch.tensor([[2.]]))
    assert decoded.dtype == torch.bfloat16
    assert decoded.tolist() == [[12., -2.] * 16]
    layer = torch.nn.Linear(32, 64, bias=False)
    layer.weight = torch.nn.Parameter(torch.ones(64, 32).to(torch.float8_e4m3fn), requires_grad=False)
    layer.scale = torch.tensor([[2.], [3.]])
    assert expand_linears(layer, torch.nn.Linear) == 1
    assert layer.weight.dtype == torch.bfloat16 and layer.scale is None
    assert layer.weight[:, 0].tolist() == [2.] * 32 + [3.] * 32
    with pytest.raises(ValueError):
        expand_weight(packed, torch.ones(1, 2))


def test_comparison_formats_and_precision(tmp_path, monkeypatch):
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    x = torch.tensor([[1., 2.]])
    torch.save({"logits": x, "precision": "bf16-linears"}, a)
    torch.save(x, b)
    monkeypatch.setattr(sys, "argv", ["compare", str(a), str(b), "--require-bf16-linears"])
    assert compare_logits.main() == 0
    torch.save(x.flip(-1), b)
    assert compare_logits.main() == 1
    torch.save({"logits": x, "precision": "official"}, a)
    with pytest.raises(SystemExit):
        compare_logits.main()
    torch.save(torch.tensor([float("inf")]), b)
    with pytest.raises(ValueError):
        compare_logits.load_logits(b)


def test_perf_requires_both_complete_series(tmp_path, monkeypatch):
    cfg = dict(run_validation.DEFAULTS, devices="0", model_dir="model", source_dir="src", perf_reps=2)
    steps = run_validation.Steps(cfg, tmp_path, False)
    calls = []

    def execute(step, name, cmd, cwd):
        calls.append(cmd)
        timing = {"prefill_seconds": 1., "total_seconds": 2., "vision_seconds": .5}
        return [{"rc": 1 if len(calls) == 4 else 0, "stdout_tail": json.dumps(timing)}]

    monkeypatch.setattr(steps, "execute", execute)
    assert steps.step7()[2][0]["status"] == run_validation.NOT_VERIFIED
    assert steps.step7()[2][0]["status"] == run_validation.VERIFIED
    assert Path(calls[2][calls[2].index("--ids") + 1]) == tmp_path / "ids" / "three_red_circles.json"
    assert calls[2].count("--new-tokens") == 1 and "--logits-out" not in calls[2]


def test_no_synthetic_text_on_device(tmp_path):
    with pytest.raises(ValueError):
        run_validation.prepare_ids({}, tmp_path)
    assert not (tmp_path / "ids" / "text.json").exists()


def test_probe_output_is_absolute_across_checkouts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = dict(run_validation.DEFAULTS, devices="0", model_dir="model")
    steps = run_validation.Steps(cfg, "out", True)
    cmd = steps.probe("base.pt", tmp_path)
    assert Path(cmd[cmd.index("--out") + 1]) == tmp_path / "out" / "step3" / "base.pt"
    assert Path(cmd[cmd.index("--ids") + 1]) == tmp_path / "out" / "ids" / "text.json"


def test_step9_uses_same_flags_in_mock_and_real_commands(tmp_path, monkeypatch):
    cfg = dict(run_validation.DEFAULTS, devices="0", bf16_logits="reference.pt")
    steps = run_validation.Steps(cfg, tmp_path, True)

    def execute(step, name, cmd, cwd, mock_cmd):
        assert cmd[2:4] == ["reference.pt", str(tmp_path / "step6" / "three_red_circles.pt")]
        assert cmd[4:] == mock_cmd[4:] == ["--atol", "0.02", "--rtol", "0.02", "--require-bf16-linears"]
        monkeypatch.setattr(sys, "argv", mock_cmd[1:])
        return [{"cmd": name, "rc": compare_logits.main(), "seconds": 0, "error": None}]

    monkeypatch.setattr(steps, "execute", execute)
    assert steps.step9()[2][0]["status"] == run_validation.VERIFIED
