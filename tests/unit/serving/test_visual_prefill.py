# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest
import torch

from pypto_serving.serving.utils.prefill import pack_prefill_batch
from pypto_serving.serving.utils.visual import VisualSpan


def lookup(tokens):
    return tokens.float().unsqueeze(1).repeat(1, 2)


@pytest.mark.parametrize("start,length", [(0, 2), (2, 2), (3, 3), (5, 1), (0, 6)])
def test_visual_rows_follow_absolute_chunk_positions(start, length):
    tokens = [1, 99, 99, 99, 99, 2]
    features = torch.tensor([[10., 11.], [20., 21.], [30., 31.], [40., 41.]])
    expected = torch.tensor([[1., 1.], [10., 11.], [20., 21.], [30., 31.], [40., 41.], [2., 2.]])

    batch = pack_prefill_batch(
        request_ids=["image"], token_chunks=[tokens[start:start + length]],
        seq_lens=[start + length], chunk_starts=[start], prompt_lens=[6], device="cpu",
        embedding_lookup=lookup, visual_spans={"image": [VisualSpan(1, 99, features)]},
    )

    assert torch.equal(batch.input_embeddings, expected[start:start + length])
    assert batch.token_ids.tolist() == tokens[start:start + length]


def test_mixed_reordered_requests_and_multiple_images_preserve_text():
    features = torch.tensor([[7., 8.]])
    batch = pack_prefill_batch(
        request_ids=["text", "image"], token_chunks=[[3, 4], [99, 5, 99]],
        seq_lens=[2, 3], chunk_starts=[0, 0], prompt_lens=[2, 3], device="cpu",
        embedding_lookup=lookup,
        visual_spans={"image": [VisualSpan(0, 99, features), VisualSpan(2, 99, features + 10)]},
    )

    assert torch.equal(batch.input_embeddings, torch.tensor([[3., 3.], [4., 4.], [7., 8.], [5., 5.], [17., 18.]]))


@pytest.mark.parametrize("case", ["overlap", "outside", "width", "dtype", "placeholder", "prefix", "device_only", "unknown", "no_prompt"])
def test_invalid_visual_request_is_rejected(case):
    spans = [VisualSpan(0, 99, torch.ones(1, 2))]
    options = dict(
        request_ids=["image"], token_chunks=[[99, 99]], seq_lens=[2], chunk_starts=[0],
        prompt_lens=[2], device="cpu", embedding_lookup=lookup, visual_spans={"image": spans},
    )
    if case == "overlap":
        spans.append(VisualSpan(0, 99, torch.ones(1, 2)))
    elif case == "outside":
        spans.append(VisualSpan(2, 99, torch.ones(1, 2)))
    elif case == "width":
        spans[0] = VisualSpan(0, 99, torch.ones(1, 3))
    elif case == "dtype":
        spans[0] = VisualSpan(0, 99, torch.ones(1, 2, dtype=torch.bfloat16))
    elif case == "placeholder":
        options["token_chunks"] = [[1, 99]]
    elif case == "prefix":
        options["prefix_cache_hit_tokens"] = [1]
    elif case == "device_only":
        options["embedding_lookup"] = None
    elif case == "unknown":
        options["visual_spans"] = {"other": spans}
    elif case == "no_prompt":
        options["prompt_lens"] = []

    with pytest.raises(ValueError):
        pack_prefill_batch(**options)


@pytest.mark.parametrize("features", [torch.empty(0, 2), torch.ones(2), torch.ones(1, 2, dtype=torch.long), torch.tensor([[float("nan")]])])
def test_invalid_feature_tensor_is_rejected(features):
    with pytest.raises(ValueError):
        VisualSpan(0, 99, features)


def test_injection_does_not_modify_lookup_storage():
    original = torch.zeros(2, 2)
    batch = pack_prefill_batch(
        request_ids=["image"], token_chunks=[[99, 2]], seq_lens=[2], chunk_starts=[0],
        prompt_lens=[2], device="cpu", embedding_lookup=lambda _: original,
        visual_spans={"image": [VisualSpan(0, 99, torch.ones(1, 2))]},
    )
    assert torch.equal(original, torch.zeros(2, 2))
    assert torch.equal(batch.input_embeddings, torch.tensor([[1., 1.], [0., 0.]]))


def test_text_only_device_embedding_path_is_unchanged():
    batch = pack_prefill_batch(
        request_ids=["text"], token_chunks=[[1, 2]], seq_lens=[2], chunk_starts=[0], device="cpu",
    )
    assert batch.input_embeddings is None
    assert batch.token_ids.tolist() == [1, 2]
