# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Request-local visual features in expanded prompt coordinates.

Adapters own preprocessing, placeholder expansion and model-specific positioning.
This module only splices already aligned features into host prefill embeddings.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from pypto_serving.config.types import PrefillBatch


@dataclass(frozen=True)
class VisualSpan:
    """One image's aligned rows; retain features until request recompute ends."""

    start: int
    token_id: int
    features: torch.Tensor

    def __post_init__(self) -> None:
        if type(self.start) is not int or self.start < 0:
            raise ValueError("visual span start must be a nonnegative integer")
        if type(self.token_id) is not int or self.token_id < 0:
            raise ValueError("visual placeholder ID must be a nonnegative integer")
        if self.features.ndim != 2 or min(self.features.shape) <= 0:
            raise ValueError("visual features must have shape [positive rows, positive hidden width]")
        if self.features.device.type != "cpu" or not self.features.is_floating_point():
            raise ValueError("visual features must be floating-point CPU tensors")
        if not bool(torch.isfinite(self.features).all()):
            raise ValueError("visual features must be finite")

    @property
    def end(self) -> int:
        return self.start + self.features.shape[0]


def inject_visual_embeddings(
    batch: PrefillBatch,
    spans_by_request: Mapping[str, Sequence[VisualSpan]],
) -> torch.Tensor:
    """Return a private packed embedding tensor, including partial image spans.

Visual prefix reuse is deliberately rejected until image-aware cache identity
exists. Features use absolute prompt coordinates, including on recomputation.
The caller owns the tensors and must not mutate them during dispatch.
"""
    embeddings = batch.input_embeddings
    if embeddings is None:
        raise ValueError("visual prefill requires host embeddings; token-only executors are unsupported")
    if embeddings.ndim != 2 or embeddings.shape[0] != batch.token_ids.numel():
        raise ValueError("packed embeddings must have one row per token")
    if len(set(batch.request_ids)) != len(batch.request_ids):
        raise ValueError("visual prefill request IDs must be unique")
    if set(spans_by_request) - set(batch.request_ids):
        raise ValueError("visual features refer to requests outside this batch")
    count = len(batch.request_ids)
    if any(len(values) != count for values in (
        batch.chunk_starts, batch.chunk_lens, batch.chunk_offsets, batch.prompt_lens,
    )):
        raise ValueError("visual prefill metadata must have one entry per request")
    if batch.prefix_cache_hit_tokens and len(batch.prefix_cache_hit_tokens) != count:
        raise ValueError("prefix metadata must have one entry per request")

    result = embeddings.clone()
    for index, request_id in enumerate(batch.request_ids):
        spans = spans_by_request.get(request_id, ())
        if spans and batch.prefix_cache_hit_tokens and batch.prefix_cache_hit_tokens[index]:
            raise ValueError("visual requests cannot reuse text-only prefix cache entries")
        start = batch.chunk_starts[index]
        length = batch.chunk_lens[index]
        offset = batch.chunk_offsets[index]
        if min(start, length, offset) < 0 or offset + length > result.shape[0]:
            raise ValueError("visual prefill chunk is outside the packed embedding buffer")
        previous_end = 0
        for span in spans:
            if span.start < previous_end or span.end > batch.prompt_lens[index]:
                raise ValueError("visual spans must be ordered, disjoint and inside the prompt")
            previous_end = span.end
            if span.features.shape[1] != result.shape[1] or span.features.dtype != result.dtype:
                raise ValueError("visual features must match the language embedding width and dtype")
            begin, end = max(start, span.start), min(start + length, span.end)
            if begin >= end:
                continue
            destination = offset + begin - start
            tokens = batch.token_ids[destination:destination + end - begin]
            if not bool((tokens == span.token_id).all()):
                raise ValueError("visual span does not match expanded image placeholder tokens")
            result[destination:destination + end - begin].copy_(
                span.features[begin - span.start:end - span.start]
            )
    return result
