# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Experimental, exclusive A3 mixed-role prefill using homogeneous causal continuations."""

from dataclasses import dataclass

import torch

from pypto_serving.config.types import PrefillResult
from pypto_serving.model.deepseek_v41.visual_reference import Prompt, VisualReference
from pypto_serving.serving.utils.prefill import pack_prefill_batch

from .weights import V41_A3_DEFAULTS as DIMS


@dataclass(frozen=True)
class VisualRequest:
    request_id: str
    prompt: Prompt
    partition: int
    blocks: dict[str, list[int]]


def _rotate(rows, blocks):
    grouped = rows.float().reshape(len(rows), -1, 32)
    return torch.einsum("tbi,bij->tbj", grouped, blocks).flatten(1).bfloat16()


def _checked_rotation(source, checkpoint):
    # Check orientation and checkpoint compatibility against actual rotated
    # embeddings. Do not silently feed the original residual basis to W8A8.
    ids = torch.tensor([1, 42, 333, 4096, 32768, 65536, 120000])
    reference = source.tensor_rows("embed.weight", ids).float()
    target = checkpoint.tensor_rows("embed.weight", ids).float()
    blocks = checkpoint.rotation_blocks()
    if not torch.isfinite(target).all() or not target.norm():
        raise ValueError("invalid A3 anchor embeddings")
    candidates = (blocks, blocks.transpose(1, 2))
    errors = [(_rotate(reference, r).float() - target).norm() / target.norm() for r in candidates]
    if min(errors) < 0.005:
        return candidates[int(errors[1] < errors[0])]
    raise ValueError("visual source and A3 embedding rotation do not match")


def _upload_bias(runner, bias):
    from pypto.runtime import StackedDeviceTensor

    ranks = list(range(runner.ep_size))
    shards = [runner.worker.alloc_tensor(bias.shape, bias.dtype, init=bias, worker_id=i) for i in ranks]
    return StackedDeviceTensor(shards, (runner.ep_size, bias.numel()), ranks)


class A3VisualPrefill:
    """Use only on an exclusive runner with scheduler-owned, fresh local KV pages.

    bias_mode selects the correction bias bound to image segments: "vl" uses the checkpoint's
    bias_vl vectors (the validated behaviour); "text" binds the ordinary text bias instead while
    keeping Engram masking and pad history, so a validation run can isolate the bias effect.
    """

    def __init__(self, runner, source, bias_mode="vl", text_segment_tokens=None):
        runtime = runner.runtime_config
        if bias_mode not in ("vl", "text"):
            raise ValueError("bias_mode must be 'vl' or 'text'")
        if text_segment_tokens is not None and (type(text_segment_tokens) is not int or text_segment_tokens < 1):
            raise ValueError("text_segment_tokens must be a positive integer or None")
        if (runner.execution_role != "mixed" or runner.device_embedding or runner.device_engram_forward
                or runner.has_draft_cache or runner.extension is not None or runner.cache_offload is not None
                or runtime.bounded_decoder_replay or runtime.prefix_cache_replay_before_hit):
            raise ValueError("requires mixed role, host embedding/Engram, full replay, no PD, offload or drafts")
        if "correction_bias" not in runner.programs["prefill"].param_names:
            raise ValueError("prefill graph has no correction_bias input")
        self.runner = runner
        self.bias_mode = bias_mode
        self.text_segment_tokens = text_segment_tokens
        self.vision = VisualReference(source)
        self.rotation = _checked_rotation(source, runner.checkpoint)
        biases = []
        for layer in range(DIMS.num_hidden_layers):
            prefix = f"layers.{layer}.ffn.gate."
            bias = self.vision.read(prefix + "bias_vl")
            if bias.shape != (DIMS.n_routed_experts,) or not torch.isfinite(bias).all():
                raise ValueError(f"invalid {prefix}bias_vl")
            # A different expert order or revision makes visual IDs unsafe.
            text = self.vision.read(prefix + "bias").float()
            if not torch.equal(text, runner.checkpoint.tensor(prefix + "bias").float()):
                raise ValueError(f"incompatible {prefix}bias")
            biases.append(bias.float() if bias_mode == "vl" else text)
        with runner.device_control():
            self.bias = _upload_bias(runner, torch.cat(biases))

    def _text_segments(self, start, end):
        step = self.text_segment_tokens
        while start < end:
            stop = end if step is None else min(start + step, end)
            yield start, stop, None
            start = stop

    def _segments(self, request):
        p = request.prompt
        start = 0
        for image in p.images:
            end = image.start + len(image.types)
            if (image.start < start or end > len(p.ids)
                    or not p.text_mask[start:image.start].all()
                    or image.types.tolist() != list(image.grid.token_types())
                    or not torch.equal(p.types[image.start:end], image.types)
                    or not (p.ids[image.start:end] == 129264).all()):
                raise ValueError("invalid image layout")
            if start < image.start:
                yield from self._text_segments(start, image.start)
            yield image.start, end, image
            start = end
        if not p.text_mask[start:].all():
            raise ValueError("missing visual input")
        if start < len(p.ids):
            yield from self._text_segments(start, len(p.ids))

    @torch.inference_mode()
    def run(self, requests):
        """Return terminal logits in request order. Decode continues on the same runner."""
        runner = self.runner
        requests = tuple(requests)
        ids = [r.request_id for r in requests]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("expected unique fresh request IDs")
        plans = []
        pages = set()
        limits = runner.cache_group_sizes()
        for r in requests:
            size = len(r.prompt.ids)
            if not 0 < size <= min(runner.context_capacity, runner.prefill_capacity):
                raise ValueError("full prompt must fit one prefill slot")
            if not 0 <= r.partition < runner.dp_size:
                raise ValueError("invalid DP partition")
            if r.prompt.ids.shape != r.prompt.types.shape or r.prompt.ids.ndim != 1:
                raise ValueError("invalid token layout")
            if ((r.prompt.ids < 0) | (r.prompt.ids >= DIMS.vocab_size)).any():
                raise ValueError("token outside the vocabulary")
            if not torch.equal(r.prompt.ids == 129264, ~r.prompt.text_mask):
                raise ValueError("image placeholder and token types disagree")
            for key, width in (("window", 128), ("c1a", 128), ("c2a", 256)):
                table = r.blocks[key]
                if len(table) * width < size or len(table) > runner.groups[key].max_blocks_per_seq:
                    raise ValueError(f"invalid number of fresh {key} pages")
                for page in table:
                    handle = (r.partition, key, page)
                    if type(page) is not int or not 0 <= page < limits[key] or handle in pages:
                        raise ValueError("expected disjoint allocated KV pages")
                    pages.add(handle)
            plans.append(list(self._segments(r)))

        logits = []
        with runner.device_control():
            if runner._requests:
                raise ValueError("visual validation requires an idle dedicated runner")
            try:
                for r, plan in zip(requests, plans, strict=True):
                    for start, end, image in plan:
                        tokens = r.prompt.ids[start:end]
                        if image is None:
                            rows = runner.weights.lookup_rows(tokens)
                        else:
                            rows = _rotate(self.vision.encode(image), self.rotation)
                        batch = pack_prefill_batch(
                            request_ids=[r.request_id], token_chunks=[tokens.tolist()],
                            seq_lens=[end], chunk_starts=[start], prompt_lens=[len(r.prompt.ids)],
                            cache_partitions=[r.partition], block_ids_by_group=[r.blocks], device="cpu",
                        )
                        batch.input_embeddings = rows
                        prepared = runner.prepare_prefill(batch, buffer_slot=0)
                        pending = runner.dispatch_prepared_prefill(
                            batch, prepared, _image_bias=self.bias if image is not None else None,
                        )
                        result = runner.reclaim_prepared_prefill(pending)
                    logits.append(result.logits)
            except BaseException:
                runner.release(ids)
                raise
        return PrefillResult(last_hidden=None, logits=torch.cat(logits))
