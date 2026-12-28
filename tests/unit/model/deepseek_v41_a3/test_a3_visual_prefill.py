# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host scheduling and binding checks. No device arithmetic is simulated."""

from types import SimpleNamespace as NS

import pytest
import torch

Image = pytest.importorskip("PIL.Image")

from pypto_serving.model.deepseek_v41.visual_reference import prepare_prompt
from pypto_serving.config.types import DecodeBatch
from pypto_serving.model.deepseek_v41_a3 import visual_prefill as vl
from tests.unit.model.deepseek_v41_a3.test_a3_runner import _make_lightweight_prefill_runner


def _session(monkeypatch, bias_mode="vl"):
    runner = _make_lightweight_prefill_runner(has_draft_cache=False)
    runner.runtime_config = NS(bounded_decoder_replay=False, prefix_cache_replay_before_hit=False)
    runner.execution_role = "mixed"
    runner.device_embedding = runner.device_engram_forward = False
    runner.cache_offload = None
    runner.cache_layout = NS(window_usable_blocks=8, c1a_usable_blocks=16, c2a_usable_blocks=8)
    runner.groups = {k: NS(max_blocks_per_seq=4) for k in ("window", "c1a", "c2a")}
    runner.programs["prefill"].param_names = ("slot", "correction_bias")
    runner._prefill_bound_args = [(0, "text"), (1, "text")]
    runner.cache_pools = NS(reset_state_slot=lambda *args, **kwargs: None)
    anchors = torch.ones(7, 5120)
    is_visual = {"vl": True, "text": False}[bias_mode]
    reader = NS(
        tensor_rows=lambda name, ids: anchors,
        tensor=lambda name: torch.full((384,), float(name.endswith("bias_vl") == is_visual)),
        rotation_blocks=lambda: torch.eye(32).expand(160, -1, -1),
    )
    runner.checkpoint = reader

    def upload(owner, bias):
        assert owner is runner and bias.shape == (40 * 384,) and (bias == 1).all()
        return {"vl": "visual", "text": "stacked-text"}[bias_mode]

    monkeypatch.setattr(vl, "_upload_bias", upload)
    session = runner.visual_prefill_session(reader, bias_mode=bias_mode)
    session.vision = NS(encode=lambda image: torch.full((len(image.types), 5120), 7., dtype=torch.bfloat16))
    return session


def _requests():
    with Image.new("RGB", (544, 544), "blue") as image:
        mixed = prepare_prompt([11, 129264, 8], [image])
    pages = {"window": [0, 1], "c1a": [0, 1], "c2a": [0]}
    return [vl.VisualRequest("mixed", mixed, 1, pages),
            vl.VisualRequest("plain", prepare_prompt([12, 13], []), 0, pages)]


def test_native_mixed_prefill_rebinds_bias_and_retains_pages(monkeypatch):
    session = _session(monkeypatch)
    runner = session.runner
    requests = _requests()
    length = len(requests[0].prompt.ids)
    calls, history = [], {}

    def commit(ids, start_pos, request_id):
        h = history.setdefault(request_id, [])
        assert len(h) == start_pos
        h.extend(ids)
        return torch.zeros(2, len(ids), 24, dtype=torch.long)

    runner.engram.hash_ids = commit
    runner.engram.prepare_wave = lambda hashes, cap: {
        "engram_inverse": torch.tensor([1 + hashes.size(1)], dtype=torch.int32)
    }

    def submit(program, slot, bias, config):
        b = runner._prefill_host_slots[slot]
        active = (b["counts"][:, 0] > 0).nonzero().flatten().tolist()
        owner = active[0]
        n = int(b["counts"][owner, 0])
        pos = b["position_ids"][owner, 0, :n]
        assert torch.equal(b["window_slots"][owner, 0, :n], pos)
        assert b["c2a_index_block_table"][owner, 0, 0] == 0
        assert b["c1a_index_block_table"][owner, 0, :2].tolist() == [0, 1]
        if bias == "visual":
            assert (b["embedding"][owner, :n] == 7).all()
            assert (b["engram_inverse"][active, 0] == 1).all()
        else:
            assert (b["engram_inverse"][active, 0] == n + 1).all()
        calls.append((owner, int(pos[0]), n, bias, int(b["state_block_table"][owner, 0, 0])))
        b["logits"][owner, 0].fill_(len(calls))
        return NS(result=lambda: None)

    runner.worker = NS(submit=submit)
    result = session.run(requests)
    assert calls == [(2, 0, 1, "text", 0), (2, 1, length - 2, "visual", 0),
                     (2, length - 1, 1, "text", 0), (0, 0, 2, "text", 0)]
    assert result.logits[:, 0].tolist() == [3., 4.]
    assert history == {"mixed": [11] + [2] * (length - 2) + [8], "plain": [12, 13]}
    assert runner._requests["mixed"].engram_tail == (8, 2, 2)
    assert runner._requests["mixed"].committed == length
    assert runner._prefill_bound_args[0] == (0, "text")

    runner._decode_host_slots = [runner._alloc_decode_host_slot()]
    runner._decode_bound_args = [(0, "text")]
    runner.programs["decode"] = NS(compiled="decode")
    runner._decode_device_embed = False

    def lookup(ids, starts, names, **kwargs):
        assert names == ["plain", "mixed"] and starts == [2, length]
        return torch.zeros((2, 2, 6144), dtype=torch.bfloat16)

    def decode(program, slot, bias, config):
        b = runner._decode_host_slots[slot]
        assert program == "decode" and bias == "text"
        assert b["position_ids"][2, 0] == length
        assert b["window_slots"][2, 0] == length
        assert b["state_block_table"][2, 0, 0] == 0
        assert b["c1a_index_block_table"][2, 0, :2].tolist() == [0, 1]
        return NS(result=lambda: None)

    runner.engram.lookup_batch = lookup
    runner.worker = NS(submit=decode)
    runner.run_prepared_decode(DecodeBatch(
        request_ids=["mixed", "plain"], seq_lens=torch.tensor([length + 1, 3]),
        token_ids=torch.tensor([5, 6]), hidden_states=None,
        block_ids_by_group=[r.blocks for r in requests],
    ))
    assert runner._requests["mixed"].committed == length + 1


def test_text_bias_mode_binds_text_bias_but_keeps_engram_mask(monkeypatch):
    session = _session(monkeypatch, bias_mode="text")
    runner = session.runner
    requests = _requests()
    length = len(requests[0].prompt.ids)
    calls = []
    runner.engram.hash_ids = lambda ids, start_pos, request_id: torch.zeros(2, len(ids), 24, dtype=torch.long)
    runner.engram.prepare_wave = lambda hashes, cap: {
        "engram_inverse": torch.tensor([1 + hashes.size(1)], dtype=torch.int32)
    }

    def submit(program, slot, bias, config):
        b = runner._prefill_host_slots[slot]
        active = (b["counts"][:, 0] > 0).nonzero().flatten().tolist()
        n = int(b["counts"][active[0], 0])
        calls.append((n, bias, int(b["engram_inverse"][active, 0][0])))
        b["logits"][active[0], 0].fill_(len(calls))
        return NS(result=lambda: None)

    runner.worker = NS(submit=submit)
    result = session.run(requests)
    assert calls == [(1, "text", 2), (length - 2, "stacked-text", 1), (1, "text", 2), (2, "text", 3)]
    assert result.logits[:, 0].tolist() == [3., 4.]
    with pytest.raises(ValueError, match="bias_mode"):
        runner.visual_prefill_session(runner.checkpoint, bias_mode="none")


def test_text_segment_split_keeps_causal_continuity(monkeypatch):
    session = _session(monkeypatch)
    session.text_segment_tokens = 2
    runner = session.runner
    request = vl.VisualRequest("split", prepare_prompt([11, 12, 13, 14], []), 0,
                               {"window": [0], "c1a": [0], "c2a": [0]})
    calls = []
    history = []
    runner.engram.hash_ids = lambda ids, start_pos, request_id: history.append((list(ids), start_pos)) or \
        torch.zeros(2, len(ids), 24, dtype=torch.long)
    runner.engram.prepare_wave = lambda hashes, cap: {"engram_inverse": torch.tensor([1], dtype=torch.int32)}

    def submit(program, slot, bias, config):
        b = runner._prefill_host_slots[slot]
        n = int(b["counts"][0, 0])
        calls.append((int(b["position_ids"][0, 0, 0]), n, bias))
        b["logits"][0, 0].fill_(len(calls))
        return NS(result=lambda: None)

    runner.worker = NS(submit=submit)
    session.run([request])
    assert calls == [(0, 2, "text"), (2, 2, "text")]
    assert history == [([11, 12], 0), ([13, 14], 2)]
    assert runner._requests["split"].committed == 4
    with pytest.raises(ValueError, match="text_segment_tokens"):
        runner.visual_prefill_session(runner.checkpoint, text_segment_tokens=0)


def test_visual_preflight_and_failed_submit(monkeypatch):
    session = _session(monkeypatch)
    runner = session.runner
    requests = _requests()
    runner.runtime_config.bounded_decoder_replay = True
    with pytest.raises(ValueError, match="full replay"):
        runner.visual_prefill_session(runner.checkpoint)
    runner.runtime_config.bounded_decoder_replay = False
    requests[0].blocks["window"][1] = 8
    with pytest.raises(ValueError, match="KV pages"):
        session.run(requests)
    assert not runner._requests
    requests[0].blocks["window"][1] = 1

    def fail(*args, **kwargs):
        raise RuntimeError("submit error")

    runner.worker = NS(submit=fail)
    with pytest.raises(RuntimeError, match="submit error"):
        session.run(requests)
    assert not runner._requests
    assert runner._free_slots[1] == list(range(4))


def test_rotation_rejects_unrelated_checkpoint():
    source = NS(tensor_rows=lambda name, ids: torch.ones(7, 32))
    target = NS(tensor_rows=lambda name, ids: torch.zeros(7, 32),
                rotation_blocks=lambda: torch.eye(32)[None])
    with pytest.raises(ValueError, match="anchor"):
        vl._checked_rotation(source, target)
    target.tensor_rows = lambda name, ids: -torch.ones(7, 32)
    with pytest.raises(ValueError, match="rotation"):
        vl._checked_rotation(source, target)


def test_original_shard_rows_and_rotation_orientation(tmp_path):
    from pypto_serving.model.deepseek_v41.visual_reference import IndexedWeights

    save = pytest.importorskip("safetensors.torch").save_file
    data = torch.arange(120001, dtype=torch.float32).view(-1, 1).expand(-1, 32).clone()
    data[:, 0] *= -1
    save({"embed.weight": data}, tmp_path / "part.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map":{"embed.weight":"part.safetensors"}}'
    )
    source = IndexedWeights(tmp_path)
    rotation = torch.eye(32).roll(1, 1)[None]
    checkpoint = NS(
        tensor_rows=lambda name, ids: (data[ids] @ rotation[0].T).bfloat16(),
        rotation_blocks=lambda: rotation,
    )
    assert torch.equal(vl._checked_rotation(source, checkpoint), rotation.transpose(1, 2))
