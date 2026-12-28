# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare reduced CPU operators with a trusted local Flash-1214 inference checkout."""

import argparse
import ast
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch
import torch.nn.functional as F
from PIL import Image

from pypto_serving.model.deepseek_v41.visual_reference import VisualReference, prepare_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inference", type=Path, help="Trusted official inference directory (executes local Python code)"
    )
    root = parser.parse_args().inference.resolve(strict=True)
    sys.path.insert(0, str(root))
    import image_processor as ip
    import vision

    if not __debug__:
        raise RuntimeError("Run without Python optimization to enable all oracle checks")
    torch.manual_seed(22)
    torch.set_num_threads(2)
    args = NS(**json.loads(Path(root / "config.json").read_text()))
    args.vision_dim = 8
    args.vision_n_heads = 2
    args.vision_inter_dim = 12
    args.vision_n_layers = 2
    args.dim = 16
    v = vision.ViT(args).bfloat16()
    a = vision.Aligner(args).bfloat16()
    data = {"vision." + k: t for k, t in v.state_dict().items()}
    data.update({"aligner." + k: t for k, t in a.state_dict().items()})
    data.update({"image_" + k: torch.randn(16).bfloat16() for k in ["start", "end", "newline"]})
    ref = VisualReference(NS(tensor=data.__getitem__), blocks=2, heads=2)

    def method(file, cls, name):
        # Evaluate unchanged CPU-compatible functions in an isolated namespace.
        # The full model imports CUDA-only kernels at module scope. Gate.forward
        # explicitly casts its operands to FP32, so linear dispatches to F.linear.

        tree = ast.parse(Path(root / (file + ".py")).read_text(encoding="utf8"))
        body = next(c for c in tree.body if getattr(c, "name", None) == cls).body if cls else tree.body
        fn = next(c for c in body if getattr(c, "name", None) == name)
        ns = dict(torch=torch, F=F, linear=F.linear, IMAGE=1, IMAGE_START=0, IMAGE_END=3, IMAGE_NEW_LINE=2)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), file, "exec"), ns)
        return ns[name]

    with torch.inference_mode():
        images = [Image.linear_gradient("L").resize((613, 541)), Image.new("RGB", (23, 37), "blue")]
        p = prepare_prompt([4, 129264, 8, 9, 129264, 7], images)
        for image, span in zip(images, p.images):
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            patch, h, w, r, c = ip.load_image({"data": buf.getvalue()}, args)
            assert (span.n_vit_h, span.n_vit_w) == (h, w)
            assert torch.equal(span.patches, patch) and torch.equal(span.types, ip.image_token_types(r, c))
        m = NS(
            **{k: v for k, v in data.items() if k.startswith("image_")},
            encode_image=lambda x, h, w: a(v(x, h, w), h, w),
        )
        x = torch.randn(len(p.ids), 16, dtype=torch.bfloat16)
        expected = x.clone()
        method("model", "Transformer", "merge_image_embeddings")(m, [p.images], expected[None])
        result = ref.embeddings(p, lambda ids: x)
        print("vision", result.shape, (result - expected).abs().max().item())
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        gate = NS(
            weight=torch.randn(384, 16),
            bias=torch.randn(384),
            bias_vl=torch.randn(384),
            score_func="sqrtsoftplus",
            gate_temp=1.0,
            route_scale=1.5,
            topk=6,
            norm_topk_prob=True,
        )
        data.update({"layers.0.ffn.gate." + k: t for k, t in vars(gate).items()})
        for prompt, hidden in [(p, result), (prepare_prompt([1, 2, 3], []), x[:3])]:
            gt = method("model", "Gate", "forward")(
                gate, hidden, ~prompt.text_mask if prompt.images else None
            )
            weights, idx = ref.route(prompt, hidden, 0)
            print("gate", len(idx), (idx != gt[1]).sum().item(), (weights - gt[0]).abs().max().item())
            assert torch.equal(idx, gt[1]) and torch.equal(weights, gt[0])
            state = NS(
                layout=NS(max_ngram_size=4),
                token_map=torch.arange(129280),
                DEAD=-1,
                cache=torch.empty(1, len(idx), dtype=torch.long),
                pad_id=2,
                multipliers=torch.tensor([[5, 3, 7, 11]]),
                primes=torch.tensor([[[31], [37], [41]]]),
                offsets=torch.tensor([[0, 31, 68]]),
            )
            hashed = method("engram", "NgramHashState", "forward")(
                state, prompt.ids[None], 0, prompt.text_mask[None]
            )
            win = prompt.windows(state.token_map, 2)
            # Native homogeneous image launches commit pad IDs. Check every
            # subsequent text window against the official blocked-history rule.
            padded_ids = prompt.ids.masked_fill(~prompt.text_mask, state.pad_id)
            padded_windows = F.pad(padded_ids, (3, 0), value=state.pad_id).unfold(0, 4, 1).flip(1)
            assert torch.equal(padded_windows[prompt.text_mask], win[prompt.text_mask])
            prod = win * state.multipliers
            roll = prod[:, 0]
            for i in range(1, 4):
                roll = roll ^ prod[:, i]
                assert torch.equal(
                    roll % state.primes[0, i - 1] + state.offsets[0, i - 1], hashed[0, :, 0, i - 1]
                )
            e = NS(
                embed=torch.nn.Embedding(109, 2),
                wkv=torch.nn.Linear(6, 48),
                hc_mult=2,
                dim=16,
                q_weight=torch.ones(2, 16),
                k_weight=torch.ones(2, 16),
                eps=1e-20,
                clamp_value=1e-6,
            )
            z = hidden.float()[:, None, :].repeat(1, 2, 1)
            fn = method("model", "Engram", "forward")
            unmasked = fn(e, z[None], hashed[:, :, 0])[0]
            masked = fn(e, z[None], hashed[:, :, 0], prompt.text_mask[None])[0]
            assert torch.equal(prompt.apply_engram(z, unmasked - z), masked)
            print("engram hashes and masked output exact")


if __name__ == "__main__":
    main()
