# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Format prompts with the official Flash-1214 tokenizer into the token-ID files the A3 example takes.

The official ``inference/`` and ``encoding/`` packages must be on disk (``--ref``). The example
``examples/v41_a3_visual_prefill.py`` consumes the resulting JSON list, which carries exactly one
image placeholder (129264) per image before expansion. ``--decode`` turns generated IDs back into text.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

IMAGE_TOKEN = 129264


def _content(images, text):
    items = [{"type": "image_url", "image_url": {"url": str(Path(p).resolve(strict=True))}} for p in images]
    return [*items, {"type": "text", "text": text}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", type=Path, help="Trusted Flash-1214 checkout with inference/ and encoding/")
    parser.add_argument("--tokenizer", type=Path, help="Official tokenizer directory")
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument("--question")
    parser.add_argument("--assistant-text", help="First-turn answer text when building a two-turn prompt")
    parser.add_argument("--follow-up", help="Second-turn question (requires --assistant-text)")
    parser.add_argument("--out", type=Path, help="Write the formatted token IDs to this JSON file")
    parser.add_argument("--decode", type=Path, help="Decode the token ID list in this JSON file and print the text")
    parser.add_argument("--dry-run", action="store_true", help="Validate arguments and print the plan only")
    opts = parser.parse_args()

    if opts.decode is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(opts.tokenizer, local_files_only=True)
        ids = json.loads(opts.decode.read_text(encoding="utf-8"))
        print(json.dumps({"text": tokenizer.decode(ids), "tokens": len(ids)}, ensure_ascii=False))
        return 0
    if opts.ref is None or opts.tokenizer is None or (opts.question is None and opts.follow_up is None):
        parser.error("--ref, --tokenizer and --question (or --follow-up) are required")
    if opts.follow_up is not None and not opts.assistant_text:
        parser.error("--follow-up needs --assistant-text")
    if opts.out is None and not opts.dry_run:
        parser.error("--out is required")
    messages = [{"role": "user", "content": _content(opts.image, opts.question or "")}]
    if opts.follow_up is not None:
        messages.append({"role": "assistant", "content": opts.assistant_text})
        messages.append({"role": "user", "content": [{"type": "text", "text": opts.follow_up}]})
    plan = {"ref": str(opts.ref), "tokenizer": str(opts.tokenizer), "images": [str(p) for p in opts.image],
            "turns": len(messages), "out": str(opts.out) if opts.out else None}
    if opts.dry_run:
        print(json.dumps(plan))
        return 0
    if not (opts.ref / "inference").is_dir() or not (opts.ref / "encoding").is_dir():
        parser.error(f"{opts.ref} does not contain inference/ and encoding/")
    sys.path.insert(0, str(opts.ref / "inference"))
    sys.path.insert(0, str(opts.ref / "encoding"))
    from encoding import encode_case, tokenize_prompt
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(opts.tokenizer, local_files_only=True)
    prompt, _records = encode_case({"messages": messages}, "chat")
    tokens = tokenize_prompt(prompt, tokenizer)
    tokens = [int(t) for t in tokens]
    if tokens.count(IMAGE_TOKEN) != len(opts.image):
        raise ValueError(f"expected {len(opts.image)} image placeholders, found {tokens.count(IMAGE_TOKEN)}")
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    opts.out.write_text(json.dumps(tokens), encoding="utf-8")
    print(json.dumps({**plan, "tokens": len(tokens), "image_placeholders": tokens.count(IMAGE_TOKEN)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
