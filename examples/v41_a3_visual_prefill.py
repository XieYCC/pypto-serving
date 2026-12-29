# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exclusive A3 validation only. Inputs are formatted token IDs, before image expansion."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image

from pypto_serving.config.types import DecodeBatch, RuntimeConfig
from pypto_serving.model.deepseek_v41.visual_reference import IndexedWeights, prepare_prompt
from pypto_serving.model.deepseek_v41_a3.npu_runner import A3ModelRunner
from pypto_serving.model.deepseek_v41_a3.serving_config import configure
from pypto_serving.model.deepseek_v41_a3.visual_prefill import VisualRequest
from pypto_serving.model.deepseek_v41_a3.weights import V41_A3_DEFAULTS
from pypto_serving.model.serving_config import ServingOptions


def build_runtime(path, devices):
    options = ServingOptions(
        model_dir=str(path), checkpoint=json.loads((path / "config.json").read_text(encoding="utf-8")),
        runtime=RuntimeConfig(page_size=128, max_batch_size=4, max_seq_len=8192,
                              max_num_batched_tokens=8192, bounded_decoder_replay=False),
        devices=devices, platform="a2a3", dp_size=4, tp_size=4, ep_size=16,
        data_parallel_routing="least_pending_tokens", lm_head_tp=None, pd_role=None,
        enable_chunked_prefill=True, long_prefill_token_threshold=0, enable_prefix_caching=False, eplb=None,
    )
    return configure(options).runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="A3 W8A8 directory")
    parser.add_argument("--source", type=Path, required=True, help="Matching original Flash-1214 directory")
    parser.add_argument("--devices", required=True, help="16 comma-separated device IDs")
    parser.add_argument("--ids", type=Path, required=True, help="JSON list, one 129264 per image")
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument("--new-tokens", type=int, default=5)
    parser.add_argument("--bias-mode", choices=["vl", "text"], default="vl",
                        help="Correction bias for image segments; 'text' is a validation ablation")
    parser.add_argument("--logits-out", type=Path, help="Save the first-step logits tensor to this .pt file")
    parser.add_argument("--text-segment-tokens", type=int,
                        help="Debug split of text spans into fixed-size continuation launches")
    parser.add_argument("--measure-vision", action="store_true",
                        help="Also time CPU vision encoding separately from the prefill")
    parser.add_argument("--dry-run", action="store_true", help="Validate prompt and config without an NPU")
    opts = parser.parse_args()
    if not 1 <= opts.new_tokens < 8192:
        parser.error("--new-tokens must be between 1 and 8191")
    if opts.text_segment_tokens is not None and opts.text_segment_tokens < 1:
        parser.error("--text-segment-tokens must be positive")
    devices = tuple(int(i) for i in opts.devices.split(","))
    runtime = build_runtime(opts.model, devices)
    source = IndexedWeights(opts.source)
    images = []
    for path in opts.image:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    ids = json.loads(opts.ids.read_text(encoding="utf-8"))
    prompt = prepare_prompt(ids, images, max_length=runtime.max_seq_len - opts.new_tokens)
    if opts.text_segment_tokens and len(ids) <= opts.text_segment_tokens and not images:
        parser.error("Text prompt must be longer than the split size")
    if opts.dry_run:
        print(json.dumps({"prompt_tokens": len(prompt.ids), "images": len(images)}))
        return
    runner = A3ModelRunner(
        model_dir=opts.model, device_ids=devices, runtime=runtime, vocab_size=V41_A3_DEFAULTS.vocab_size,
        visual_prefill=True, execution_role="mixed", engram_storage="host",
    )
    try:
        session = runner.visual_prefill_session(source, bias_mode=opts.bias_mode,
                                                text_segment_tokens=opts.text_segment_tokens)
        # This process owns an otherwise empty runner. Reserve the first local pages
        # for the complete prompt and generation on DP0. Never use on a shared engine.
        size = len(prompt.ids) + opts.new_tokens
        blocks = {key: list(range((size + width - 1) // width))
                  for key, width in (("window", 128), ("c1a", 128), ("c2a", 256))}
        request = VisualRequest("validate", prompt, 0, blocks)
        vision = 0.0
        if opts.measure_vision:
            vision = sum(_timed_encode(session.vision, image) for image in prompt.images)
        start = perf_counter()
        logits = session.run([request]).logits
        prefill = perf_counter() - start
        if opts.logits_out is not None:
            opts.logits_out.parent.mkdir(parents=True, exist_ok=True)
            torch.save(logits.cpu(), opts.logits_out)
        output = []
        while True:
            if not torch.isfinite(logits).all():
                raise RuntimeError("non-finite A3 logits")
            token = logits.argmax(-1)
            output.append(token.item())
            if len(output) == opts.new_tokens:
                break
            logits = runner.run_prepared_decode(DecodeBatch(
                request_ids=[request.request_id], token_ids=token, hidden_states=None,
                seq_lens=torch.tensor([len(prompt.ids) + len(output)]), block_ids_by_group=[blocks],
            )).logits
        print(json.dumps({"prompt_tokens": len(prompt.ids), "image_segments": len(prompt.images),
                          "bias_mode": opts.bias_mode, "text_segment_tokens": opts.text_segment_tokens,
                          "output_ids": output, "prefill_seconds": prefill, "vision_seconds": vision,
                          "total_seconds": perf_counter() - start}))
    finally:
        runner.close()


def _timed_encode(vision, image):
    start = perf_counter()
    vision.encode(image)
    return perf_counter() - start


if __name__ == "__main__":
    main()
