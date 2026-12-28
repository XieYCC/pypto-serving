# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bounded same-host feature transport; no pickle or filesystem references."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

import msgspec
import torch

from pypto_serving.serving.utils.visual import VisualSpan

MAX_VISUAL_BYTES: Final = 8 * 1024 * 1024
MAX_VISUAL_IMAGES: Final = 16
DTYPES: Final = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


class VisualPayload(msgspec.Struct, frozen=True):
    start: int
    token_id: int
    rows: int
    width: int
    dtype: Literal["float32", "float16", "bfloat16"]
    data: bytes


@dataclass(frozen=True)
class PreparedVisualPrompt:
    token_ids: tuple[int, ...]
    visual_payloads: tuple[VisualPayload, ...]
    text: str = ""


def encode_visual_spans(spans: Sequence[VisualSpan]) -> tuple[VisualPayload, ...]:
    if len(spans) > MAX_VISUAL_IMAGES:
        raise ValueError("too many images in a visual request")
    total = sum(span.features.numel() * span.features.element_size() for span in spans)
    if total > MAX_VISUAL_BYTES:
        raise ValueError("visual request exceeds the feature transport budget")
    result = []
    for span in spans:
        name = str(span.features.dtype).removeprefix("torch.")
        if name not in DTYPES:
            raise ValueError("unsupported visual feature dtype")
        data = bytes(span.features.detach().contiguous().view(torch.uint8).flatten().tolist())
        result.append(VisualPayload(span.start, span.token_id, span.features.shape[0],
                                    span.features.shape[1], name, data))
    return tuple(result)


def decode_visual_spans(payloads: Sequence[VisualPayload]) -> tuple[VisualSpan, ...]:
    if len(payloads) > MAX_VISUAL_IMAGES or sum(len(p.data) for p in payloads) > MAX_VISUAL_BYTES:
        raise ValueError("visual request exceeds the feature transport budget")
    result = []
    for payload in payloads:
        if payload.dtype not in DTYPES or min(payload.rows, payload.width) <= 0:
            raise ValueError("invalid visual tensor metadata")
        dtype = DTYPES[payload.dtype]
        element_size = 4 if dtype == torch.float32 else 2
        if payload.rows * payload.width * element_size != len(payload.data):
            raise ValueError("visual tensor shape does not match its byte length")
        features = torch.frombuffer(bytearray(payload.data), dtype=dtype).reshape(payload.rows, payload.width)
        result.append(VisualSpan(payload.start, payload.token_id, features))
    return tuple(result)
