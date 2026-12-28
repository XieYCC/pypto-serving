# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Offline Flash-1214 reference. Never installed on the compiled A3 dispatch path."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import torch
import torch.nn.functional as F

from .image_preprocess import prepare_image
from .visual_layout import ImageBoundaryEmbeddings, assemble_image_embeddings, ImageGrid


@dataclass(frozen=True)
class ImageInput:
    start: int
    patches: torch.Tensor
    n_vit_h: int
    n_vit_w: int
    types: torch.Tensor
    grid: ImageGrid


@dataclass(frozen=True)
class Prompt:
    ids: torch.Tensor
    types: torch.Tensor
    images: tuple[ImageInput, ...]

    @property
    def text_mask(self):
        return self.types == -1

    def windows(self, token_map, pad_id, depth=4):
        """Current token first. No lookback may cross a non-text position."""
        if depth < 1:
            raise ValueError("depth must be positive")
        live = F.pad(self.text_mask, (depth - 1, 0)).unfold(0, depth, 1).flip(1)
        ids = F.pad(token_map[self.ids], (depth - 1, 0)).unfold(0, depth, 1).flip(1)
        return ids.masked_fill((~live).cumsum(1) > 0, pad_id)

    def apply_engram(self, hidden, delta):
        if hidden.shape != delta.shape or hidden.shape[0] != len(self.ids):
            raise ValueError("Engram requires matching token-major tensors")
        mask = self.text_mask.view(-1, *([1] * (hidden.ndim - 1)))
        return torch.where(mask, hidden + delta, hidden)


def prepare_prompt(tokens, images, *, image_id=129264, max_length=65536):
    """Expand one formatted prompt, with one placeholder per ordered PIL image."""
    tokens = tuple(tokens)
    if not tokens or any(type(t) is not int or t < 0 for t in tokens):
        raise ValueError("expected a nonempty sequence of nonnegative token IDs")
    if tokens.count(image_id) != len(images):
        raise ValueError("image count does not match placeholders")
    if len(tokens) > max_length:
        raise ValueError("prompt exceeds context")
    ids, types, inputs = [], [], []
    for token in tokens:
        if token != image_id:
            ids.append(token)
            types.append(-1)
            continue
        patches, plan = prepare_image(images[len(inputs)])
        span = plan.grid.token_types()
        inputs.append(ImageInput(len(ids), patches, plan.pixel_height // 14, plan.pixel_width // 14,
                                 torch.tensor(span), plan.grid))
        ids.extend([token] * len(span))
        types.extend(span)
        if len(ids) > max_length:
            raise ValueError("expanded prompt exceeds context")
    if len(ids) > max_length:
        raise ValueError("expanded prompt exceeds context")
    return Prompt(torch.tensor(ids), torch.tensor(types), tuple(inputs))


@torch.inference_mode()
def reference_prefill(model, tokens, images, *, device, image_id=129264):
    """Call a trusted, fully loaded official Transformer, one fresh sequence at a time."""
    prompt = prepare_prompt(tokens, images, image_id=image_id, max_length=model.max_seq_len)
    ids = prompt.ids[None].to(device)
    if not prompt.images:
        return model(ids, start_pos=0)
    for name in ("vision", "aligner", "image_start", "image_end", "image_newline"):
        if getattr(model, name, None) is None:
            raise ValueError(f"missing {name}")
    for i, layer in enumerate(model.layers):
        gate = layer.ffn.gate
        visual = getattr(gate, "bias_vl", None)
        if visual is None or visual.shape != gate.bias.shape or visual.is_meta:
            raise ValueError(f"missing or invalid layers.{i}.ffn.gate.bias_vl")
    return model(ids, start_pos=0, images=[prompt.images], token_types=prompt.types[None].to(device))


class IndexedWeights:
    """Read only requested CPU tensors from a local official safetensors index."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        index = self.root / "model.safetensors.index.json"
        self.files = json.loads(index.read_text(encoding="utf-8"))["weight_map"]

    def _shard(self, name):
        from safetensors import safe_open

        path = (self.root / self.files[name]).resolve()
        if self.root not in path.parents:
            raise ValueError("invalid checkpoint shard path")
        return safe_open(path, framework="pt", device="cpu")

    def tensor(self, name):
        with self._shard(name) as shard:
            return shard.get_tensor(name)

    def tensor_rows(self, name, rows):
        with self._shard(name) as shard:
            table = shard.get_slice(name)
            return torch.cat([table[i:i + 1] for i in rows.tolist()])


class VisualReference:
    """CPU diagnostics for official or A3 Checkpoint.tensor readers, with no model code loading."""

    def __init__(self, reader, *, blocks=32, heads=16):
        self.reader = reader
        self.blocks = blocks
        self.heads = heads

    def read(self, name):
        value = self.reader.tensor(name)
        if value.device.type != "cpu" or value.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError(f"{name} needs dequantized floating-point CPU weights")
        return value

    def _linear(self, x, key, bias=True):
        b = self.read(key + ".bias").to(x.dtype) if bias else None
        return F.linear(x, self.read(key + ".weight").to(x.dtype), b)

    def _norm(self, x, key):
        return F.rms_norm(x.float(), (x.size(-1),), self.read(key + ".weight").float(), 1e-6).to(x.dtype)

    @torch.inference_mode()
    def encode(self, image):
        x = self._linear(image.patches.flatten(1), "vision.patch_embed.proj")
        h, w = image.n_vit_h, image.n_vit_w
        dim = x.size(1) // self.heads
        if dim % 4 or x.size(1) % self.heads:
            raise ValueError("invalid vision head dimensions")
        coords = torch.cartesian_prod(torch.arange(h), torch.arange(w))
        freq = 1 / (10000 ** (torch.arange(0, dim // 2, 2).float() / (dim // 2)))
        angles = (coords[..., None] * freq).reshape(h * w, 1, -1)
        cos, sin = angles.cos(), angles.sin()

        def rotate(t):
            a, b = t.float().chunk(2, -1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(t.dtype)

        for i in range(self.blocks):
            prefix = f"vision.blocks.{i}."
            qkv = self._linear(self._norm(x, prefix + "norm1"), prefix + "attn.wqkv")
            q, k, v = qkv.view(h * w, 3, self.heads, dim).unbind(1)
            attention = F.scaled_dot_product_attention(
                rotate(q).transpose(0, 1), rotate(k).transpose(0, 1), v.transpose(0, 1)
            )
            x = x + self._linear(attention.transpose(0, 1).reshape_as(x), prefix + "attn.wo")
            mlp = self._linear(self._norm(x, prefix + "norm2"), prefix + "mlp.w1", False)
            gate, up = mlp.chunk(2, -1)
            x = x + self._linear(F.silu(gate) * up, prefix + "mlp.w2", False)
        features = self._norm(x, "vision.norm").T.reshape(1, -1, h, w)
        padded = F.pad(features, (0, -w % 3, 0, -h % 3))
        cells = F.unfold(padded, 3, stride=3)[0].T
        aligned = self._linear(F.gelu(self._linear(cells, "aligner.w1")), "aligner.w2")
        bounds = ImageBoundaryEmbeddings(*(
            self.read("image_" + key).to(aligned.dtype) for key in ("start", "newline", "end")
        ))
        return assemble_image_embeddings(image.grid, aligned, bounds)

    @torch.inference_mode()
    def embeddings(self, prompt, lookup_rows):
        hidden = lookup_rows(prompt.ids).clone()
        for image in prompt.images:
            rows = self.encode(image)
            if rows.shape != (len(image.types), hidden.size(1)):
                raise ValueError("visual width or span length mismatch")
            hidden[image.start:image.start + len(rows)] = rows
        return hidden

    @torch.inference_mode()
    def route(self, prompt, ffn_input, layer, *, top_k=6):
        """Use actual post-norm FFN input for model comparisons, not raw embedding rows."""
        prefix = f"layers.{layer}.ffn.gate."
        if ffn_input.ndim != 2 or len(ffn_input) != len(prompt.ids):
            raise ValueError("expected one FFN row per token")
        logits = F.linear(ffn_input.float(), self.read(prefix + "weight").float())
        scores = F.softplus(logits).sqrt()
        bias = self.read(prefix + "bias").float()
        if bias.shape != (scores.shape[1],):
            raise ValueError("invalid gate bias")
        if prompt.images:
            visual = self.read(prefix + "bias_vl").float()
            if visual.shape != bias.shape:
                raise ValueError("invalid gate bias_vl")
            bias = torch.where(prompt.text_mask[:, None], bias, visual)
        indices = (scores + bias).topk(top_k).indices
        weights = scores.gather(1, indices)
        if top_k > 1:
            weights = weights / (weights.sum(1, keepdim=True) + 1e-20)
        return weights * 1.5, indices
