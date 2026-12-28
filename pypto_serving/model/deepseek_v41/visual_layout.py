# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""V4.1 image span layout from the official inference/image_processor.py contract."""

from dataclasses import dataclass
from enum import IntEnum

import torch


class ImageTokenType(IntEnum):
    TEXT = -1
    START = 0
    PATCH = 1
    NEWLINE = 2
    END = 3


@dataclass(frozen=True)
class ImageGrid:
    height: int
    width: int

    def __post_init__(self) -> None:
        if type(self.height) is not int or type(self.width) is not int or min(self.height, self.width) <= 0:
            raise ValueError("image token grid dimensions must be positive integers")
        if self.token_count > 1024:
            raise ValueError("image token grid exceeds the released V4.1 1024-token limit")

    @property
    def token_count(self) -> int:
        return self.height * (self.width + 1) + 2

    def token_types(self) -> tuple[int, ...]:
        row = (int(ImageTokenType.PATCH),) * self.width + (int(ImageTokenType.NEWLINE),)
        return (int(ImageTokenType.START),) + row * self.height + (int(ImageTokenType.END),)


@dataclass(frozen=True)
class ImageBoundaryEmbeddings:
    start: torch.Tensor
    newline: torch.Tensor
    end: torch.Tensor


def assemble_image_embeddings(
    grid: ImageGrid, aligned: torch.Tensor, boundaries: ImageBoundaryEmbeddings,
) -> torch.Tensor:
    """Include learned delimiters; their rows are not outputs of the aligner."""
    if aligned.ndim != 2 or aligned.shape[0] != grid.height * grid.width or aligned.shape[1] == 0:
        raise ValueError("aligner output must contain one row per image grid cell")
    if aligned.device.type != "cpu" or not aligned.is_floating_point():
        raise ValueError("aligned image features must be floating-point CPU tensors")
    for boundary in (boundaries.start, boundaries.newline, boundaries.end):
        if boundary.shape != (aligned.shape[1],) or boundary.dtype != aligned.dtype or boundary.device != aligned.device:
            raise ValueError("image delimiter embeddings must match the aligner hidden width, dtype and device")
    if not all(bool(torch.isfinite(tensor).all()) for tensor in (
        aligned, boundaries.start, boundaries.newline, boundaries.end,
    )):
        raise ValueError("image embeddings must be finite")
    result = torch.empty((grid.token_count, aligned.shape[1]), dtype=aligned.dtype)
    result[0].copy_(boundaries.start)
    result[-1].copy_(boundaries.end)
    rows = result[1:-1].reshape(grid.height, grid.width + 1, aligned.shape[1])
    rows[:, :grid.width].copy_(aligned.reshape(grid.height, grid.width, aligned.shape[1]))
    rows[:, grid.width].copy_(boundaries.newline)
    return result
