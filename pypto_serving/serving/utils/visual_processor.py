# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Processor contract shared by DeepSeek versions, without guessing model preprocessing."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from pypto_serving.serving.utils.image_input import decode_image_data_url
from pypto_serving.serving.utils.visual import VisualSpan
from pypto_serving.serving.utils.visual_wire import PreparedVisualPrompt, encode_visual_spans, MAX_VISUAL_IMAGES

if TYPE_CHECKING:
    from PIL.Image import Image
    from pypto_serving.serving.server.server import ChatCompletionRequest


@dataclass(frozen=True)
class DecodedChatImage:
    message_index: int
    content_index: int
    image: "Image"


@dataclass(frozen=True)
class EncodedVisualChat:
    token_ids: tuple[int, ...]
    spans: tuple[VisualSpan, ...]


class VisualChatAdapter(Protocol):
    def encode_chat(self, request: "ChatCompletionRequest", images: tuple[DecodedChatImage, ...]) -> EncodedVisualChat: ...


class InlineVisualProcessor:
    def __init__(self, adapter: VisualChatAdapter):
        self.adapter = adapter

    def __call__(self, request: "ChatCompletionRequest") -> PreparedVisualPrompt:
        sources = [
            (message_index, content_index, block["image_url"]["url"])
            for message_index, message in enumerate(request.messages)
            if isinstance(message.content, list)
            for content_index, block in enumerate(message.content)
            if block.get("type") == "image_url"
        ]
        if not 1 <= len(sources) <= MAX_VISUAL_IMAGES:
            raise ValueError("visual request image count is outside the supported budget")
        images = []
        try:
            for message_index, content_index, url in sources:
                images.append(DecodedChatImage(message_index, content_index, decode_image_data_url(url)))
            encoded = self.adapter.encode_chat(request, tuple(images))
            if len(encoded.spans) != len(images):
                raise ValueError("adapter must return one contiguous visual span per image")
            previous_end = 0
            for span in encoded.spans:
                if span.start < previous_end or span.end > len(encoded.token_ids):
                    raise ValueError("adapter visual spans must be ordered and inside expanded tokens")
                if any(token != span.token_id for token in encoded.token_ids[span.start:span.end]):
                    raise ValueError("adapter placeholder IDs do not match image spans")
                previous_end = span.end
            return PreparedVisualPrompt(encoded.token_ids, encode_visual_spans(encoded.spans))
        finally:
            for item in images:
                item.image.close()
