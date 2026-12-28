# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU dry run of the 16-card visual prefill entry with a recording worker. No device and no weights.

It proves the host side of the visual prefill: topology gating in ``configure``, same-modality
segmentation, per-segment correction-bias binding, Engram zero-lookups and pad history on image
segments, the KV hand-off into decode, cleanup after a failed submission, and the ``text`` bias
ablation. Device arithmetic is not simulated; nothing here is device validation.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import VERIFIED, check, checks_table, git_info, now_iso, summary_counts, write_report  # noqa: E402

from pypto_serving.config.types import DecodeBatch, RuntimeConfig  # noqa: E402
from pypto_serving.model.deepseek_v41.visual_reference import prepare_prompt  # noqa: E402
from pypto_serving.model.deepseek_v41_a3 import visual_prefill as vl  # noqa: E402
from pypto_serving.model.deepseek_v41_a3.serving_config import configure  # noqa: E402
from pypto_serving.model.deepseek_v41_a3.weights import V41_A3_DEFAULTS  # noqa: E402
from pypto_serving.model.serving_config import ServingOptions  # noqa: E402
from tests.unit.model.deepseek_v41_a3.test_a3_runner import (  # noqa: E402
    _make_lightweight_prefill_runner, _v41_checkpoint_meta,
)

PAD = V41_A3_DEFAULTS.engram_pad_token_id
IMAGE_ROWS = 7
GROUP_WIDTHS = (("window", 128), ("c1a", 128), ("c2a", 256))


def _options(path, devices, tp):
    return ServingOptions(
        model_dir=str(path), checkpoint=_v41_checkpoint_meta(),
        runtime=RuntimeConfig(page_size=128, max_batch_size=4, max_seq_len=8192,
                              max_num_batched_tokens=8192, bounded_decoder_replay=False),
        devices=devices, platform="a2a3", dp_size=16 // tp, tp_size=tp, ep_size=16,
        data_parallel_routing="least_pending_tokens", lm_head_tp=None, pd_role=None,
        enable_chunked_prefill=True, long_prefill_token_threshold=0, enable_prefix_caching=False, eplb=None,
    )


def topology_gate(report):
    """configure() must accept TP1/2/4 on 16 devices and reject 8 devices for every TP."""
    checks = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "config.json").write_text(json.dumps(_v41_checkpoint_meta()), encoding="utf-8")
        accepted = {}
        for tp in (1, 2, 4):
            runtime = configure(_options(path, tuple(range(16)), tp)).runtime
            accepted[tp] = {"dp": 16 // tp, "prefill_tokens_per_request": runtime.max_prefill_tokens_per_request,
                            "kv_groups": [g.name for g in runtime.kv_cache_groups]}
        report["accepted_topologies"] = accepted
        checks.append(check("topology.accepts_tp1_tp2_tp4_ep16", set(accepted) == {1, 2, 4}, json.dumps(accepted)))
        rejected = {}
        for tp in (1, 2, 4):
            try:
                configure(_options(path, tuple(range(8)), tp))
                rejected[tp] = "accepted"
            except ValueError as exc:
                rejected[tp] = str(exc)
        report["eight_device_rejections"] = rejected
        checks.append(check("topology.rejects_8_devices", all(v != "accepted" for v in rejected.values()),
                            json.dumps(rejected)))
    return checks


def _make_session(runner, bias_mode):
    runner.runtime_config = NS(bounded_decoder_replay=False, prefix_cache_replay_before_hit=False)
    runner.execution_role = "mixed"
    runner.device_embedding = runner.device_engram_forward = False
    runner.cache_offload = None
    runner.cache_layout = NS(window_usable_blocks=256, c1a_usable_blocks=256, c2a_usable_blocks=128)
    runner.groups = {k: NS(max_blocks_per_seq=64) for k in ("window", "c1a", "c2a")}
    runner.programs["prefill"] = NS(compiled="prefill_prog", param_names=("slot", "correction_bias"))
    runner._prefill_bound_args = [(0, "text"), (1, "text")]
    runner.cache_pools = NS(reset_state_slot=lambda *args, **kwargs: None)
    reader = NS(
        tensor_rows=lambda name, ids: torch.ones(7, 5120),
        tensor=lambda name: torch.full((384,), 1.0 if name.endswith("bias_vl") else 0.0),
        rotation_blocks=lambda: torch.eye(32).expand(160, -1, -1),
    )
    runner.checkpoint = reader
    original, tags = vl._upload_bias, {"vl": "visual", "text": "stacked-text"}

    def upload(owner, bias):
        if owner is not runner or bias.shape != (40 * 384,) or not torch.isfinite(bias).all():
            raise AssertionError("unexpected bias upload")
        return tags[bias_mode]

    vl._upload_bias = upload
    try:
        session = runner.visual_prefill_session(reader, bias_mode=bias_mode)
    finally:
        vl._upload_bias = original
    session.vision = NS(encode=lambda image: torch.full((len(image.types), 5120), float(IMAGE_ROWS),
                                                        dtype=torch.bfloat16))
    return session


def _pages(partition):
    counts = {"window": 16, "c1a": 16, "c2a": 6}
    return {key: list(range(partition * 100, partition * 100 + counts[key])) for key, _ in GROUP_WIDTHS}


def _record_submit(runner, calls, window_table, fail_on=None):
    history = {}
    runner.engram.hash_ids = lambda ids, start_pos, request_id: history.setdefault(request_id, []).extend(
        list(ids)) or torch.zeros(2, len(ids), 24, dtype=torch.long)
    runner.engram.prepare_wave = lambda hashes, cap: {
        "engram_inverse": torch.tensor([1 + hashes.size(1)], dtype=torch.int32)
    }

    def submit(program, slot, bias, config):
        b = runner._prefill_host_slots[slot]
        active = (b["counts"][:, 0] > 0).nonzero().flatten().tolist()
        owner = active[0]
        n = int(b["counts"][owner, 0])
        pos = b["position_ids"][owner, 0, :n]
        table = torch.tensor(window_table, dtype=pos.dtype)
        expected_slots = table[pos // 128] * 128 + pos % 128
        image = bias is not None and bias != "text"
        calls.append({
            "owner": owner, "start": int(pos[0]), "tokens": n, "bias": bias,
            "engram_header": int(b["engram_inverse"][active, 0][0]),
            "embedding_rows_constant": bool((b["embedding"][owner, :n] == IMAGE_ROWS).all()),
            "window_slots_match_page_table": bool(torch.equal(b["window_slots"][owner, 0, :n], expected_slots)),
            "state_block": int(b["state_block_table"][owner, 0, 0]),
        })
        if len(calls) == fail_on:
            raise RuntimeError("forced submit failure")
        b["logits"][owner, 0].fill_(len(calls))
        return NS(result=lambda: None)

    runner.worker = NS(submit=submit)
    return history


def _expected_segments(prompt, split=None):
    def text_spans(start, end):
        spans, cursor = [], start
        while cursor < end:
            stop = end if split is None else min(cursor + split, end)
            spans.append(("text", cursor, stop))
            cursor = stop
        return spans

    start, plan = 0, []
    for image in prompt.images:
        end = image.start + len(image.types)
        plan += text_spans(start, image.start)
        plan.append(("image", image.start, end))
        start = end
    plan += text_spans(start, len(prompt.ids))
    return plan


def _run_scenario(session, name, tokens, images, partition):
    runner = session.runner
    prompt = prepare_prompt(tokens, images)
    request = vl.VisualRequest(name, prompt, partition, _pages(partition))
    calls = []
    history = _record_submit(runner, calls, request.blocks["window"])
    result = session.run([request])
    segments = _expected_segments(prompt, session.text_segment_tokens)
    ok = len(calls) == len(segments) and all(
        (call["bias"] is not None and call["bias"] != "text") == (kind == "image")
        and call["start"] == start and call["tokens"] == end - start
        and call["engram_header"] == (1 if kind == "image" else end - start + 1)
        and call["embedding_rows_constant"] == (kind == "image")
        and call["window_slots_match_page_table"] and call["state_block"] == 0
        for call, (kind, start, end) in zip(calls, segments, strict=True)
    )
    committed = history.get(name, [])
    expected_history = []
    for kind, start, end in segments:
        expected_history += [PAD] * (end - start) if kind == "image" else prompt.ids[start:end].tolist()
    ok = ok and committed == expected_history
    ok = ok and result.logits[:, 0].tolist() == [float(len(calls))]
    record = {"segments": segments, "calls": calls, "committed_matches": committed == expected_history,
              "prompt_tokens": len(prompt.ids), "passed": ok}
    runner.release([name])
    record["released"] = not runner._requests
    return record, prompt


def scenario_checks(name, record):
    detail = json.dumps(record["segments"])
    return [check(f"scenario.{name}", record["passed"] and record["released"], detail)]


def decode_handoff(session, tokens, images, partition):
    runner = session.runner
    prompt = prepare_prompt(tokens, images)
    length = len(prompt.ids)
    request = vl.VisualRequest("decode", prompt, partition, _pages(partition))
    calls = []
    _record_submit(runner, calls, request.blocks["window"])
    session.run([request])
    prefill_state = calls[-1]["state_block"]
    runner._decode_host_slots = [runner._alloc_decode_host_slot()]
    runner._decode_bound_args = [(0, "text")]
    runner.programs["decode"] = NS(compiled="decode")
    runner._decode_device_embed = False
    runner.engram.lookup_batch = lambda ids, starts, names, **kwargs: torch.zeros((1, 2, 6144), dtype=torch.bfloat16)
    seen = {}

    def decode(program, slot, bias, config):
        b = runner._decode_host_slots[slot]
        row = partition * runner.tp_size
        seen.update(program=program, bias=bias, position=int(b["position_ids"][row, 0]),
                    window_slot=int(b["window_slots"][row, 0]), state_block=int(b["state_block_table"][row, 0, 0]),
                    c1a=b["c1a_index_block_table"][row, 0, :2].tolist())
        return NS(result=lambda: None)

    runner.worker = NS(submit=decode)
    runner.run_prepared_decode(DecodeBatch(
        request_ids=["decode"], token_ids=torch.tensor([5]), hidden_states=None,
        seq_lens=torch.tensor([length + 1]), block_ids_by_group=[request.blocks],
    ))
    ok = (seen["program"] == "decode" and seen["bias"] == "text" and seen["position"] == length
          and seen["window_slot"] == length and seen["state_block"] == prefill_state
          and runner._requests["decode"].committed == length + 1)
    runner.release(["decode"])
    return [check("decode.handoff", ok and not runner._requests, json.dumps(seen))], seen


def failure_cleanup(session, tokens, images, partition):
    runner = session.runner
    prompt = prepare_prompt(tokens, images)
    request = vl.VisualRequest("cleanup", prompt, partition, _pages(partition))
    calls = []
    _record_submit(runner, calls, request.blocks["window"], fail_on=2)
    raised = None
    try:
        session.run([request])
    except RuntimeError as exc:
        raised = str(exc)
    ok = raised == "forced submit failure" and not runner._requests and runner._free_slots[partition] == [0, 1, 2, 3]
    return [check("failure.cleanup", ok, f"raised={raised!r} requests={list(runner._requests)} "
                                          f"free={runner._free_slots[partition]}")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    opts = parser.parse_args()
    torch.manual_seed(0)
    report = {"generated_at": now_iso(), "repo": git_info(REPO), "scenarios": {}}
    checks = topology_gate(report)

    def image(color):
        with Image.new("RGB", (64, 64), color) as img:
            return img.convert("RGB")

    layouts = {
        "image_then_text": ([129264, 11, 12], [image("blue")], 0),
        "text_image_text": ([11, 129264, 12], [image("red")], 1),
        "two_images": ([129264, 11, 129264, 12], [image("blue"), image("green")], 0),
        "text_only": ([11, 12, 13], [], 1),
        "text_then_image": ([11, 129264], [image("black")], 0),
    }
    runner = _make_lightweight_prefill_runner(has_draft_cache=False, prefill_capacity=2048)
    session = _make_session(runner, "vl")
    for name, (tokens, images, partition) in layouts.items():
        record, _ = _run_scenario(session, name, tokens, images, partition)
        report["scenarios"][name] = record
        checks += scenario_checks(name, record)
    handoff_checks, seen = decode_handoff(session, *layouts["image_then_text"])
    checks += handoff_checks
    report["decode_handoff"] = seen
    checks += failure_cleanup(session, *layouts["text_image_text"])
    session.text_segment_tokens = 1
    split, _ = _run_scenario(session, "text_split_per_token", *layouts["text_only"])
    session.text_segment_tokens = None
    report["text_split_per_token"] = split
    checks.append(check("scenario.text_split_per_token", split["passed"] and len(split["calls"]) == 3
                        and [c["tokens"] for c in split["calls"]] == [1, 1, 1], json.dumps(split["calls"])))
    ablation = _make_session(_make_lightweight_prefill_runner(has_draft_cache=False, prefill_capacity=2048), "text")
    record, _ = _run_scenario(ablation, "text_bias_ablation", *layouts["text_image_text"])
    report["text_bias_ablation"] = record
    image_call = [c for c in record["calls"] if c["bias"] == "stacked-text"]
    checks.append(check("ablation.text_bias_on_image_segment", len(image_call) == 1
                        and image_call[0]["engram_header"] == 1 and image_call[0]["embedding_rows_constant"]
                        and record["committed_matches"], json.dumps(record["calls"])))

    report["checks"] = checks
    report["summary"] = summary_counts(checks)
    md = [f"# Visual prefill mock dry run -- {report['repo'].get('commit')}", "",
          f"Generated {report['generated_at']}. Recording worker only; no device arithmetic.", "",
          checks_table(checks), "", "## Recorded submissions", ""]
    for name, record in report["scenarios"].items():
        md += [f"### {name} ({record['prompt_tokens']} prompt tokens)", "", "```json",
               json.dumps(record["calls"]), "```", ""]
    md += ["## Full report", "", "```json", json.dumps(report, indent=1, default=str), "```", ""]
    paths = write_report(opts.out_dir, "mock_dry_run", report, "\n".join(md))
    print("\n".join(md[:6 + len(checks)]))
    print(f"wrote {paths[0]}")
    return 0 if all(c["status"] == VERIFIED for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
