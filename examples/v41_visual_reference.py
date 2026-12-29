# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Offline Flash-1214 oracle on the official CUDA runtime, separate from A3 serving."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from pypto_serving.model.deepseek_v41.visual_reference import reference_prefill


def expand_weight(weight, scale):
    """Decode Flash-1214 MP linear weights with the stored per-block scales."""
    rows, cols = weight.shape
    if weight.dtype == torch.float4_e2m1fn_x2:
        if scale.shape != (rows, cols * 2 // 32) or cols % 16:
            raise ValueError("Expected one FP4 scale per 32 values in each row")
        packed = weight.view(torch.uint8)
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(rows, -1, 32)
        levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=weight.device, dtype=torch.float32)
        values = levels[(codes & 7).long()]
        values = torch.where(codes >= 8, -values, values)
        return (values * scale.float().unsqueeze(-1)).flatten(1).bfloat16()
    if weight.dtype != torch.float8_e4m3fn or scale.shape != ((rows + 31) // 32, (cols + 31) // 32):
        raise ValueError("Expected FP8 E4M3 with 32x32 block scales")
    factors = scale.float().repeat_interleave(32, 0).repeat_interleave(32, 1)
    return (weight.float() * factors[:rows, :cols]).bfloat16()


@torch.no_grad()
def expand_linears(model, linear_type):
    """Replace quantized Linear weights only. Engram still dequantizes rows on lookup."""
    count = 0
    for layer in model.modules():
        if isinstance(layer, linear_type) and getattr(layer, "scale", None) is not None:
            weight = expand_weight(layer.weight, layer.scale)
            layer.weight = torch.nn.Parameter(weight, requires_grad=False)
            layer.scale = None
            count += 1
    if not count:
        raise ValueError("No quantized Flash-1214 Linear weights found")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Official converted MP directory")
    parser.add_argument("--config", type=Path, required=True, help="Flash-1214 inference/config.json")
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument("--question", required=True)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--bf16-linears", action="store_true", help="Expand FP4/FP8 Linear weights to BF16")
    parser.add_argument("--ids", type=Path, help="Require identical unexpanded A3 token IDs")
    parser.add_argument("--logits-out", type=Path, help="Rank-zero first-step logits and precision metadata")
    parser.add_argument("--dry-run", action="store_true", help="Check arguments without loading CUDA or weights")
    opts = parser.parse_args()
    if opts.tokens < 1:
        parser.error("--tokens must be positive")
    expected = json.loads(opts.ids.read_text(encoding="utf-8")) if opts.ids else None
    if opts.logits_out and not opts.ids:
        parser.error("--logits-out requires --ids to check prompt alignment")
    if expected is not None and expected.count(129264) != len(opts.image):
        parser.error("Image count differs from --ids")
    for path in opts.image:
        path.resolve(strict=True)
    if opts.dry_run:
        print(json.dumps(vars(opts), default=str))
        return
    if not torch.cuda.is_available():
        parser.error("the official Transformer requires a CUDA reference environment")

    from PIL import Image
    from safetensors.torch import load_model
    from transformers import AutoTokenizer
    from encoding import encode_case, tokenize_prompt
    from image_processor import prepare_vl_inputs
    from model import Linear, ModelArgs, Transformer

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if world > 1:
        dist.init_process_group("nccl")
    try:
        args = ModelArgs(**json.loads(opts.config.read_text(encoding="utf-8")))
        args.temperature = 0.0
        args.max_batch_size = 1
        tokenizer = AutoTokenizer.from_pretrained(opts.checkpoint, local_files_only=True)
        content = [{"type": "image_url", "image_url": {"url": str(p.resolve(strict=True))}}
                   for p in opts.image]
        content.append({"type": "text", "text": opts.question})
        prompt, records = encode_case({"messages": [{"role": "user", "content": content}]}, "chat")
        tokens = tokenize_prompt(prompt, tokenizer)
        if expected is not None and list(tokens) != expected:
            raise ValueError("Reference tokens differ from --ids before image expansion")
        ids, types, spans = prepare_vl_inputs(prompt, records, tokenizer, args)
        if len(ids) + opts.tokens > args.max_seq_len:
            raise ValueError("prompt plus completion exceeds model context")
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            model = Transformer(args, tokenizer)
        load_model(model, str(opts.checkpoint / f"model{rank}-mp{world}.safetensors"), strict=True)
        model.eval()
        expanded = expand_linears(model, Linear) if opts.bf16_linears else 0
        images = []
        for path in opts.image:
            with Image.open(path) as source:
                images.append(source.convert("RGB"))

        with torch.device("cuda"), torch.inference_mode():
            _, baseline, _ = model(
                torch.tensor([ids]), start_pos=0, images=[spans] if spans else None,
                token_types=torch.tensor([types]) if spans else None,
            )
            torch.cuda.synchronize()
            start = perf_counter()
            token, logits, _ = reference_prefill(model, tokens, images, device="cuda", image_id=args.image_token_id)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            torch.testing.assert_close(logits, baseline, rtol=1e-4, atol=1e-4)
            if not torch.isfinite(baseline).all():
                raise ValueError("Non-finite reference logits")
            generated = [token.item()]
            while len(generated) < opts.tokens and generated[-1] != tokenizer.eos_token_id:
                token, _, _ = model(token.reshape(1, 1), start_pos=len(ids) + len(generated) - 1)
                generated.append(token.item())
            if rank == 0:
                if opts.logits_out:
                    opts.logits_out.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"logits": baseline.detach().float().cpu().clone(), "greedy": generated,
                                "precision": "bf16-linears" if expanded else "official",
                                "expanded_linears_per_rank": expanded, "prompt_tokens": len(ids)},
                               opts.logits_out)
                print(json.dumps({
                    "reference_prefill_seconds": elapsed,
                    "max_logit_error": (logits - baseline).abs().max().item(),
                    "prompt_length": len(ids), "output_ids": generated,
                    "text": tokenizer.decode(generated),
                }, ensure_ascii=False))
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
