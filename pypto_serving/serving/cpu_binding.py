# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Opt-in Linux CPU pools for local Serving and Simpler processes."""

from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CpuBinding:
    preview: bool
    worker: tuple[int, ...]
    chips: dict[int, tuple[int, ...]]


def _physical_cores(root: Path) -> list[tuple[int, int]]:
    """Keep one allowed logical CPU per physical core, ordered by NUMA node."""
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = root / f"cpu{cpu}"
        siblings = (path / "topology/thread_siblings_list").read_text().strip()
        node = next(path.glob("node[0-9]*"), None)
        cores.setdefault(siblings, (int(node.name[4:]) if node else -1, cpu))
    return sorted(cores.values())


def _allocate(groups, cores, nodes, worker_cores, preview):
    devices = sorted(device for group in groups for device in group)
    if len(set(devices)) != len(devices):
        raise ValueError("duplicate device in CPU plan")
    if nodes is not None and (
        set(nodes) != set(devices) or any(type(n) is not int or n < 0 for n in nodes.values())
    ):
        raise ValueError("expected one NUMA node for each configured device ID")

    # Slice once across all replicas. Device ordinals alone do not imply NUMA locality.
    by_node = defaultdict(list)
    for device in devices:
        by_node[nodes[device] if nodes is not None else None].append(device)
    pools = {}
    for node, ids in by_node.items():
        cpus = [cpu for numa, cpu in cores if node is None or node == numa]
        if len(cpus) < len(ids):
            raise ValueError(f"insufficient allowed cores for devices {ids} on node {node}")
        for i, device in enumerate(ids):
            pools[device] = cpus[i * len(cpus) // len(ids):(i + 1) * len(cpus) // len(ids)]

    plans = {}
    for rank, group in enumerate(groups):
        spare = sum(len(pools[d]) - 1 for d in group)
        count = min(max(2, len(group)), spare) if worker_cores is None else worker_cores
        if not 1 <= count <= spare:
            raise ValueError(f"cannot reserve {count} worker cores for devices {group}")
        host = []
        for _ in range(count):
            largest = max(group, key=lambda d: len(pools[d]))
            host.append(pools[largest].pop())
        plans[rank] = CpuBinding(preview, tuple(sorted(host)), {d: tuple(pools[d]) for d in group})
    return plans


def plan_bindings(groups, platform: str) -> dict[int, CpuBinding]:
    mode = os.getenv("PYPTO_SERVING_CPU_BINDING", "off")
    if mode == "off":
        return {}
    try:
        if mode not in ("preview", "apply"):
            raise ValueError("expected off, preview or apply")
        if platform not in ("a2a3", "a3") or not hasattr(os, "sched_setaffinity"):
            raise ValueError("requires Linux and local A2/A3 devices")
        mapping = os.getenv("PYPTO_SERVING_DEVICE_NUMA")
        nodes = {int(k): v for k, v in json.loads(mapping).items()} if mapping is not None else None
        count = os.getenv("PYPTO_SERVING_WORKER_CORES")
        cores = _physical_cores(Path("/sys/devices/system/cpu"))
        plans = _allocate(groups, cores, nodes, int(count) if count is not None else None, mode == "preview")
        logger.info("CPU binding %s (%s): %s", mode, nodes or "global slice", plans)
        return plans
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        logger.warning("CPU binding skipped: %s", exc)
        return {}


def _targets(plan: CpuBinding, executor, model_id: str):
    # Keep private PyPTO/Simpler access here. Never infer device order from PID order.
    distributed = executor._runners[model_id]._l3_worker
    local = distributed._w
    devices = tuple(distributed.dc.device_ids)
    if set(devices) != set(plan.chips) or len(devices) != len(plan.chips):
        raise ValueError("L3 devices disagree with CPU plan")
    targets = [(pid, plan.chips[d]) for d, pid in zip(devices, local._chip_pids, strict=True)]
    targets.extend((pid, plan.worker) for pid in local._sub_pids)
    if len({pid for pid, _ in targets}) != len(targets):
        raise ValueError("duplicate Simpler child PID")
    for pid, _ in targets:
        status = Path(f"/proc/{pid}/status").read_text()
        if f"PPid:\t{os.getpid()}" not in status.splitlines():
            raise ValueError(f"PID {pid} is not a direct child")
    return [*targets, (os.getpid(), plan.worker)]


def _threads(pid: int):
    return {int(task.name) for task in Path(f"/proc/{pid}/task").iterdir()}


def bind_worker(plan: CpuBinding, executor, model_id: str) -> None:
    """Narrow live thread masks at startup. Undo changes on failure before serving."""
    changed = []
    try:
        targets = _targets(plan, executor, model_id)
        logger.info("CPU binding %s pid/pool=%s", "preview" if plan.preview else "apply", targets)
        verified = 0
        for pid, pool in targets:
            seen = set()
            # A second pass catches threads started while enumerating the first snapshot.
            for _ in range(2):
                for tid in sorted(_threads(pid) - seen):
                    seen.add(tid)
                    try:
                        before = os.sched_getaffinity(tid)
                        mask = before.intersection(pool)
                        if not mask:
                            raise ValueError(f"thread {tid} has no allowed CPU in {pool}")
                        if not plan.preview and mask != before:
                            os.sched_setaffinity(tid, mask)
                            changed.append((tid, before))
                            if os.sched_getaffinity(tid) != mask:
                                raise RuntimeError(f"mask mismatch for thread {tid}")
                        verified += 1
                    except ProcessLookupError:
                        if tid == pid:
                            raise
        logger.info("CPU binding checked %d threads, changed %d", verified, len(changed))
    except Exception:
        logger.warning("CPU binding aborted, restoring changed masks", exc_info=True)
        for tid, mask in reversed(changed):
            try:
                os.sched_setaffinity(tid, mask)
            except ProcessLookupError:
                pass
            except OSError:
                logger.warning("Cannot restore CPU mask for thread %d", tid, exc_info=True)
