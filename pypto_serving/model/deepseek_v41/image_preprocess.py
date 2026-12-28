# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Released V4.1 image preprocessing, independent of vision weights and devices."""

from dataclasses import dataclass
import math

import torch
from PIL import Image, ImageOps

from .visual_layout import ImageGrid


@dataclass(frozen=True)
class PatchPlan:
    pixel_height: int
    pixel_width: int
    grid: ImageGrid


def plan_image(width: int, height: int) -> PatchPlan:
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise ValueError("image dimensions must be positive integers")
    if width * height < 295936:
        scale = math.sqrt(295936 / (width * height))
        width, height = int(width * scale), int(height * scale)
    best_width = math.ceil(width / 14) * 14
    best_height = math.ceil(height / 14) * 14
    rows, columns = math.ceil(best_height / 42), math.ceil(best_width / 42)
    if rows * (columns + 1) + 2 > 1024:
        ratio = height / width
        max_width = math.sqrt(1022 / ratio + 0.25) - 0.5
        max_height = max_width * ratio
        if max_width < 1:
            best_height, best_width = 511 * 42, 42
        elif max_height < 1:
            best_height, best_width = 42, 1021 * 42
        else:
            scale = min(math.floor(max_width) * 42 / width, math.floor(max_height) * 42 / height)
            best_height = math.floor(height * scale / 14) * 14
            best_width = math.floor(width * scale / 14) * 14
        rows, columns = math.ceil(best_height / 42), math.ceil(best_width / 42)
    return PatchPlan(best_height, best_width, ImageGrid(rows, columns))


def prepare_image(image: Image.Image) -> tuple[torch.Tensor, PatchPlan]:
    plan = plan_image(image.width, image.height)
    with image.convert("RGB") as rgb:
        with ImageOps.pad(rgb, (plan.pixel_width, plan.pixel_height), color=(127, 127, 127)) as padded:
            pixels = torch.frombuffer(bytearray(padded.tobytes()), dtype=torch.uint8)
            pixels = pixels.reshape(plan.pixel_height, plan.pixel_width, 3).permute(2, 0, 1).float()
            pixels = ((pixels / 255 - 0.5) / 0.5).to(torch.bfloat16)
    h, w = plan.pixel_height // 14, plan.pixel_width // 14
    patches = pixels.reshape(3, h, 14, w, 14).permute(1, 3, 0, 2, 4).reshape(h * w, 3, 14, 14)
    return patches, plan
