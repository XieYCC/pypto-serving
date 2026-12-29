# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Text-only first-step logits probe for the base-versus-branch regression check on 16 devices.

Only runner APIs that exist at commit 6d2e45ad and on the branch are used, so the same script runs
on both checkouts. ``--dry-run`` validates the arguments and prints the plan without touching a device.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

# Select the checkout before importing any serving module, including for --dry-run.
repo_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
repo_parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
REPO = repo_parser.parse_known_args()[0].repo.resolve()
if not (REPO / "pypto_serving").is_dir():
    repo_parser.error("--repo must contain pypto_serving")
os.environ["PYPTO_LIB_ROOT"] = str(REPO / "pypto-lib")
sys.path.insert(0, str(REPO))
from _common import git_info, now_iso  # noqa: E402

from pypto_serving.config.types import DecodeBatch, RuntimeConfig  # noqa: E402
from pypto_serving.model.deepseek_v41_a3.npu_runner import A3ModelRunner  # noqa: E402
from pypto_serving.model.deepseek_v41_a3.serving_config import configure  # noqa: E402
from pypto_serving.model.deepseek_v41_a3.weights import V41_A3_DEFAULTS  # noqa: E402
from pypto_serving.model.serving_config import ServingOptions  # noqa: E402
from pypto_serving.serving.utils.prefill import pack_prefill_batch  # noqa: E402

GROUP_WIDTHS = (("window", 128), ("c1a", 128), ("c2a", 256))


def build_runtime(path, devices, tp):
    checkpoint = json.loads((Path(path) / "config.json").read_text(encoding="utf-8"))
    options = ServingOptions(
        model_dir=str(path), checkpoint=checkpoint,
        runtime=RuntimeConfig(page_size=128, max_batch_size=4, max_seq_len=8192,
                              max_num_batched_tokens=8192, bounded_decoder_replay=False),
        devices=devices, platform="a2a3", dp_size=16 // tp, tp_size=tp, ep_size=16,
        data_parallel_routing="least_pending_tokens", lm_head_tp=None, pd_role=None,
        enable_chunked_prefill=True, long_prefill_token_threshold=0, enable_prefix_caching=False, eplb=None,
    )
    return configure(options).runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__, parents=[repo_parser], allow_abbrev=False)
    parser.add_argument("--model", type=Path, required=True, help="A3 W8A8 directory")
    parser.add_argument("--devices", required=True, help="16 comma-separated device IDs")
    parser.add_argument("--tp", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--ids", type=Path, required=True, help="JSON list of text token IDs (no image placeholder)")
    parser.add_argument("--out", type=Path, help="Where to save logits and greedy IDs (.pt)")
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    opts = parser.parse_args()
    devices = tuple(int(i) for i in opts.devices.split(","))
    ids = json.loads(opts.ids.read_text(encoding="utf-8"))
    if not ids or any(type(t) is not int or not 0 <= t < V41_A3_DEFAULTS.vocab_size for t in ids):
        parser.error("--ids must be a non-empty list of vocabulary token IDs")
    if 129264 in ids:
        parser.error("--ids must not contain the image placeholder 129264")
    if not 1 <= opts.new_tokens <= 64:
        parser.error("--new-tokens must be between 1 and 64")
    runtime = build_runtime(opts.model, devices, opts.tp)
    size = len(ids) + opts.new_tokens
    if size > runtime.max_seq_len:
        parser.error(f"prompt plus generation ({size}) exceeds max_seq_len {runtime.max_seq_len}")
    blocks = {key: list(range((size + width - 1) // width)) for key, width in GROUP_WIDTHS}
    plan = {"model": str(opts.model), "devices": list(devices), "tp": opts.tp, "dp": 16 // opts.tp,
            "prompt_tokens": len(ids), "new_tokens": opts.new_tokens, "blocks": blocks,
            "repo": git_info(REPO), "generated_at": now_iso()}
    if opts.dry_run or opts.out is None:
        print(json.dumps(plan, default=str))
        return 0
    runner = A3ModelRunner(
        model_dir=opts.model, device_ids=devices, runtime=runtime, vocab_size=V41_A3_DEFAULTS.vocab_size,
        execution_role="mixed", engram_storage="host",
    )
    try:
        with runner.device_control():
            batch = pack_prefill_batch(
                request_ids=["probe"], token_chunks=[ids], seq_lens=[len(ids)], chunk_starts=[0],
                prompt_lens=[len(ids)], cache_partitions=[0], block_ids_by_group=[blocks], device="cpu",
            )
            prepared = runner.prepare_prefill(batch, buffer_slot=0)
            pending = runner.dispatch_prepared_prefill(batch, prepared)
            result = runner.reclaim_prepared_prefill(pending)
        first = result.logits.detach().cpu().clone()
        greedy = [int(first.argmax(-1))]
        for step in range(1, opts.new_tokens):
            logits = runner.run_prepared_decode(DecodeBatch(
                request_ids=["probe"], token_ids=torch.tensor([greedy[-1]]), hidden_states=None,
                seq_lens=torch.tensor([len(ids) + step]), block_ids_by_group=[blocks],
            )).logits
            greedy.append(int(logits.argmax(-1)))
        runner.release(["probe"])
    finally:
        runner.close()
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"logits": first.detach().cpu(), "greedy": greedy, "prompt_tokens": len(ids), "plan": plan},
               opts.out)
    print(json.dumps({**plan, "greedy": greedy, "logits_shape": list(first.shape),
                      "finite": bool(torch.isfinite(first).all()), "out": str(opts.out)}, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
