# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bounded inline images; remote URLs and local paths are deliberately unsupported."""

import base64
import binascii
from io import BytesIO
from typing import Final

MAX_IMAGE_BYTES: Final = 8 * 1024 * 1024
MAX_IMAGE_PIXELS: Final = 16 * 1024 * 1024


def decode_image_data_url(url: str):
    from PIL import Image, UnidentifiedImageError

    header, separator, encoded = url.partition(",")
    formats = {"data:image/png;base64": "PNG", "data:image/jpeg;base64": "JPEG"}
    if not separator or header not in formats:
        raise ValueError("images must be inline PNG or JPEG base64 data URLs")
    if len(encoded) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
        raise ValueError("encoded image exceeds the byte budget")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("invalid image base64") from exc
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("image exceeds the byte budget or is empty")
    try:
        with Image.open(BytesIO(data), formats=[formats[header]]) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("image exceeds the pixel budget")
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("animated images are unsupported")
            image.load()
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("invalid or oversized image") from exc
