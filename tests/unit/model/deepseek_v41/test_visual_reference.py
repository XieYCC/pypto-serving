# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
from types import SimpleNamespace

import pytest
import torch

Image = pytest.importorskip("PIL.Image")
from pypto_serving.model.deepseek_v41.visual_reference import (
    IndexedWeights, VisualReference, prepare_prompt, reference_prefill,
)


def test_mixed_span_history_and_unbiased_gate():
    with Image.new("RGB", (37, 31), "red") as image:
        p = prepare_prompt([1, 2, 9, 3, 4, 9, 5], [image, image], image_id=9)
    first, second = p.images
    assert first.start == 2 and second.start == 4 + len(first.types)
    assert set(first.types.tolist()) == {0, 1, 2, 3}
    assert p.ids[p.text_mask].tolist() == [1, 2, 3, 4, 5]
    windows = p.windows(torch.arange(10) + 10, 99)
    assert windows[p.text_mask].tolist() == [
        [11, 99, 99, 99], [12, 11, 99, 99], [13, 99, 99, 99], [14, 13, 99, 99], [15, 99, 99, 99],
    ]
    assert (windows[~p.text_mask] == 99).all()
    hidden = torch.ones(len(p.ids), 4, 2)
    result = p.apply_engram(hidden, hidden * 2)
    assert (result[p.text_mask] == 3).all() and (result[~p.text_mask] == 1).all()
    data = {
        "layers.1.ffn.gate.weight": torch.tensor([[1., 0.], [0., 1.], [-1., 0.]]),
        "layers.1.ffn.gate.bias": torch.tensor([100., 0., 0.]),
        "layers.1.ffn.gate.bias_vl": torch.tensor([0., 0., 20.]),
    }
    ref = VisualReference(SimpleNamespace(tensor=data.__getitem__))
    x = torch.tensor([[1., 2.]]).expand(len(p.ids), 2)
    weights, ids = ref.route(p, x, 1, top_k=2)
    assert ids[p.text_mask].unique(dim=0).tolist() == [[0, 1]]
    assert ids[~p.text_mask].unique(dim=0).tolist() == [[2, 1]]
    raw = torch.log1p(torch.exp(torch.tensor([1., 2., -1.]))).sqrt()[ids]
    torch.testing.assert_close(weights, raw / raw.sum(1, keepdim=True) * 1.5)
    del data["layers.1.ffn.gate.bias_vl"]
    with pytest.raises(KeyError, match="bias_vl"):
        ref.route(p, x, 1, top_k=2)
    ref.route(prepare_prompt([1], []), x[:1], 1, top_k=2)


def test_indexed_vision_and_aligner(tmp_path):
    import json
    save = pytest.importorskip("safetensors.torch").save_file
    rng = torch.Generator().manual_seed(7)
    data = {}

    def linear(name, output, width, bias=True):
        data[name + ".weight"] = torch.randn(output, width, generator=rng) / width**0.5
        if bias:
            data[name + ".bias"] = torch.zeros(output)

    linear("vision.patch_embed.proj", 4, 588)
    prefix = "vision.blocks.0."
    linear(prefix + "attn.wqkv", 12, 4)
    linear(prefix + "attn.wo", 4, 4)
    linear(prefix + "mlp.w1", 8, 4, False)
    linear(prefix + "mlp.w2", 4, 4, False)
    for name in ("vision.norm", prefix + "norm1", prefix + "norm2"):
        data[name + ".weight"] = torch.ones(4)
    linear("aligner.w1", 3, 36)
    linear("aligner.w2", 3, 3)
    for i, key in enumerate(("image_start", "image_newline", "image_end")):
        data[key] = torch.full((3,), float(i + 1))
    save(data, tmp_path / "part.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(data, "part.safetensors")
    }))
    ref = VisualReference(IndexedWeights(tmp_path), blocks=1, heads=1)
    with Image.new("RGB", (31, 37), "red") as image:
        p = prepare_prompt([2, 9, 3], [image], image_id=9)
    original = torch.zeros(len(p.ids), 3, dtype=torch.bfloat16)
    result = ref.embeddings(p, lambda ids: original)
    assert not original.any() and not result[p.text_mask].any()
    assert torch.isfinite(result).all() and result[p.types == 1].abs().sum() > 0
    for kind, value in ((0, 1), (2, 2), (3, 3)):
        assert (result[p.types == kind] == value).all()


def test_official_prefill_contract_and_guards():
    class Model:
        max_seq_len = 2048
        vision = aligner = image_start = image_end = image_newline = object()
        gate = SimpleNamespace(bias=torch.zeros(384), bias_vl=torch.ones(384))
        layers = [SimpleNamespace(ffn=SimpleNamespace(gate=gate))]

        def __call__(self, ids, start_pos, **kwargs):
            assert start_pos == 0
            return ids, kwargs

    model = Model()
    assert reference_prefill(model, [1, 2], [], device="cpu")[1] == {}
    with Image.new("RGB", (23, 34)) as img:
        ids, kwargs = reference_prefill(model, [1, 129264, 2], [img], device="cpu")
        image = kwargs["images"][0][0]
        assert torch.equal(kwargs["token_types"][0, 1:-1], image.types)
        assert (ids[0, 1:-1] == 129264).all()
        model.gate.bias_vl = None
        with pytest.raises(ValueError, match="bias_vl"):
            reference_prefill(model, [129264], [img], device="cpu")
        with pytest.raises(ValueError, match="context"):
            prepare_prompt([129264], [img], max_length=3)
        with pytest.raises(ValueError, match="placeholder"):
            prepare_prompt([1], [img])
