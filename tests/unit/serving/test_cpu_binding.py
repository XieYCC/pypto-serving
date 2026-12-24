# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""CPU-only placement and Linux affinity lifecycle tests."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from pypto_serving.serving import cpu_binding as cpu


def test_physical_cores_respect_allowed_siblings(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {1, 2, 3}, raising=False)
    for n in (1, 2, 3):
        path = tmp_path / f"cpu{n}"
        (path / "topology").mkdir(parents=True)
        (path / "topology/thread_siblings_list").write_text("0-1" if n == 1 else "2-3")
        (path / f"node{n // 2}").mkdir()
    assert cpu._physical_cores(tmp_path) == [(0, 1), (1, 2)]


def test_overlapped_eight_chips_and_one_host():
    cores = [(i // 32, i) for i in range(64)]
    plan = cpu._allocate([tuple(range(8))], cores, None, None, False)[0]
    assert len(plan.worker) == 8
    assert all(len(pool) == 7 for pool in plan.chips.values())
    assert sorted((*plan.worker, *sum(plan.chips.values(), ()))) == list(range(64))


def test_replica_device_mapping_and_uneven_budget(monkeypatch):
    monkeypatch.setattr(os, "sched_setaffinity", None, raising=False)
    monkeypatch.setattr(cpu, "_physical_cores", lambda _: [(i // 8, i) for i in range(15)])
    monkeypatch.setenv("PYPTO_SERVING_CPU_BINDING", "preview")
    monkeypatch.setenv("PYPTO_SERVING_DEVICE_NUMA", '{"5":0,"3":1,"9":0,"1":1}')
    monkeypatch.setenv("PYPTO_SERVING_WORKER_CORES", "2")
    plans = cpu.plan_bindings(((5, 3), (9, 1)), "a2a3")
    assert all(p.preview and len(p.worker) == 2 for p in plans.values())
    assert min(plans[0].chips[3]) >= 8 and max(plans[1].chips[9]) < 8
    used = [c for p in plans.values() for pool in [p.worker, *p.chips.values()] for c in pool]
    assert sorted(used) == list(range(15))


@pytest.mark.parametrize("mode,platform", [("off", "a2a3"), ("apply", "a2a3sim"), ("bad", "a2a3")])
def test_disabled_or_unsupported_never_probe(monkeypatch, mode, platform):
    monkeypatch.setenv("PYPTO_SERVING_CPU_BINDING", mode)
    monkeypatch.setattr(cpu, "_physical_cores", lambda _: pytest.fail("unexpected CPU probe"))
    assert cpu.plan_bindings(((0,),), platform) == {}


@pytest.mark.parametrize("nodes,count", [({0: 0}, 1), ({0: 1, 1: 1}, 1), (None, 3), (None, 0)])
def test_unusable_layout_rejected(nodes, count):
    with pytest.raises(ValueError):
        cpu._allocate(((0, 1),), [(0, i) for i in range(4)], nodes, count, False)


def _executor(chips, subs=()):
    local = NS(_chip_pids=chips, _sub_pids=subs)
    distributed = NS(dc=NS(device_ids=[5, 3]), _w=local)
    return NS(_runners={"m": NS(_l3_worker=distributed)})


@pytest.mark.parametrize("mode", ["preview", "apply", "denied", "mismatch", "foreign", "missing", "narrow"])
def test_thread_binding_and_rollback(monkeypatch, mode, caplog):
    plan = cpu.CpuBinding(mode == "preview", (0, 1), {3: (2, 3), 5: (4, 5)})
    parent = os.getpid()
    chips = [parent + 100, parent + 200]
    sub = parent + 300
    targets = {chips[0]: {4, 5}, chips[1]: {2, 3}, sub: {0, 1}, parent: {0, 1}}
    before = {pid + i: set(range(6)) for pid in targets for i in range(2)}
    before[chips[0] + 1] = {4} if mode != "narrow" else {2}
    masks = before.copy()
    writes = []

    def set_mask(tid, mask):
        if mode == "denied" and tid == parent:
            raise PermissionError
        writes.append(tid)
        masks[tid] = {2} if mode == "mismatch" and mask == {2, 3} else mask

    owner = 0 if mode == "foreign" else parent
    monkeypatch.setattr(Path, "read_text", lambda self: f"PPid:\t{owner}\n")
    snapshots = {pid: iter([{pid}, {pid, pid + 1}]) for pid in targets}
    monkeypatch.setattr(cpu, "_threads", lambda pid: next(snapshots[pid]))
    monkeypatch.setattr(os, "sched_getaffinity", masks.__getitem__, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", set_mask, raising=False)
    cpu.bind_worker(plan, _executor(chips[:1] if mode == "missing" else chips, [sub]), "m")
    if mode == "apply":
        for pid, expected in targets.items():
            assert masks[pid] == expected
            assert masks[pid + 1] == expected & before[pid + 1]
    else:
        assert masks == before
        assert bool(writes) == (mode in ("denied", "mismatch", "narrow"))
        assert ("aborted" in caplog.text) == (mode != "preview")


def test_disappearing_helper_thread(monkeypatch):
    plan = cpu.CpuBinding(False, (0,), {1: (1,)})
    monkeypatch.setattr(cpu, "_targets", lambda *_: [(10, plan.worker)])
    monkeypatch.setattr(cpu, "_threads", lambda _: {10, 11, 12})
    masks = {10: {0, 1}, 12: {0, 1}}

    def read(tid):
        if tid == 11:
            raise ProcessLookupError
        return masks[tid]

    monkeypatch.setattr(os, "sched_getaffinity", read, raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", masks.__setitem__, raising=False)
    cpu.bind_worker(plan, None, "m")
    assert masks == {10: {0}, 12: {0}}


def test_binding_runs_between_initialization_and_ready(monkeypatch):
    import signal

    from pypto_serving.serving.server import serving_worker as server

    events = []
    plan = cpu.CpuBinding(True, (0,), {1: (1,)})
    config = NS(cpu_binding=plan, model_id="m", resolve_runtime_config=lambda: NS(kv_cache_groups=()))
    executor = NS(cache_group_sizes=lambda _: {})
    worker = NS(executor=executor, init_device_and_model=lambda: events.append("init") or 7,
                busy_loop=lambda: events.append("loop"), close=lambda: events.append("close"))
    monkeypatch.setattr(server, "WorkerProcess", lambda *args: worker)
    monkeypatch.setattr(server, "bind_worker", lambda *args: events.append(args))
    monkeypatch.setattr(server, "freeze_gc_heap", lambda: None)
    monkeypatch.setattr(server, "configure_runtime_logging", lambda: None)
    monkeypatch.setattr(server.logging, "basicConfig", lambda **kw: None)
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    server._worker_entry(config, None, None, NS(set=lambda: events.append("ready")), [0])
    assert events == ["init", (plan, executor, "m"), "ready", "loop", "close"]


def test_engine_routes_plan_to_matching_replica(monkeypatch):
    from pypto_serving.config.parallel import ParallelConfig
    from pypto_serving.serving.engine.async_engine import AsyncLLMEngine, EngineConfig

    monkeypatch.setenv("PYPTO_SERVING_CPU_BINDING", "preview")
    monkeypatch.delenv("PYPTO_SERVING_DEVICE_NUMA", raising=False)
    monkeypatch.delenv("PYPTO_SERVING_WORKER_CORES", raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", None, raising=False)
    monkeypatch.setattr(cpu, "_physical_cores", lambda _: [(0, i) for i in range(8)])
    config = EngineConfig(model_id="m", model_dir="/tmp/model",
                          parallel_config=ParallelConfig(data_parallel_size=2, devices=(5, 3)))
    engine = AsyncLLMEngine(config, NS(eos_token_id=0, bos_token_id=1), core_factory=NS)
    assert [core.config.cpu_binding.chips for core in engine._cores] == [{5: (4, 5)}, {3: (0, 1)}]


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux affinity and procfs")
def test_real_process_masks():
    # Exercise the actual kernel API inside a disposable parent and its children.
    import subprocess

    code = """
import os
import subprocess
import sys
from types import SimpleNamespace as NS
from pypto_serving.serving.cpu_binding import CpuBinding, bind_worker
a, b = sorted(os.sched_getaffinity(0))[:2]
with subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE) as child:
    local = NS(_chip_pids=[child.pid], _sub_pids=[])
    runner = NS(_l3_worker=NS(dc=NS(device_ids=[0]), _w=local))
    bind_worker(CpuBinding(False, (a,), {0: (b,)}), NS(_runners={'m': runner}), 'm')
    assert os.sched_getaffinity(0) == {a}
    assert os.sched_getaffinity(child.pid) == {b}
"""
    if len(os.sched_getaffinity(0)) < 2:
        pytest.skip("requires two CPUs")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=20)
