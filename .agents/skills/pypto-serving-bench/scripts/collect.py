# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Sample one warmed Linux serving tree during a foreground benchmark command."""

import argparse
import ast
import csv
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import time


def fields(path):
    return {k.strip(): v.strip() for k, _, v in
            (line.partition(":") for line in path.read_text(errors="replace").splitlines()) if v}


def topology(root):
    result = {}
    for path in root.glob("cpu[0-9]*"):
        if not path.name[3:].isdigit():
            continue
        node = next(path.glob("node[0-9]*"), None)
        siblings = path / "topology/thread_siblings_list"
        result[path.name[3:]] = dict(node=node.name if node else None,
                                     siblings=siblings.read_text().strip() if siblings.exists() else None)
    return result


def discover(server, steps, chips, replicas, subs, proc):
    roles = {server: "frontend"}
    for file in sorted(steps.glob("decode-steps.*.jsonl")):
        pid = int(file.name.split(".")[1])
        if int(fields(proc / str(pid) / "status")["PPid"]) != server:
            raise ValueError(f"worker {pid} is not a child of {server}, use a fresh step directory")
        roles[pid] = "worker"
        for task in (proc / str(pid) / "task").iterdir():
            try:
                children = (task / "children").read_text().split()
            except FileNotFoundError:
                continue
            for child in map(int, children):
                roles[child] = "sub" if child in subs else "chip"
    if (list(roles.values()).count("worker") != replicas or list(roles.values()).count("chip") != chips
            or not subs.issubset(roles)):
        raise ValueError(f"check the PID tree and --sub-pids, discovered {roles}")
    return roles


def snapshot(proc, roles):
    rows = {}
    for pid, role in roles.items():
        tasks = proc / str(pid) / "task"
        for task in tasks.iterdir():
            try:
                stat = (task / "stat").read_text().rsplit(")", 1)[1].split()
                status = fields(task / "status")
                try:
                    runtime, wait, _ = map(int, (task / "schedstat").read_text().split())
                except (OSError, ValueError):
                    runtime = wait = None
                try:
                    migrations = fields(task / "sched").get("se.nr_migrations")
                except OSError:
                    migrations = None
                # Check the start tick again to discard a recycled TID during sampling.
                if (task / "stat").read_text().rsplit(")", 1)[1].split()[19] != stat[19]:
                    continue
            except (FileNotFoundError, ProcessLookupError):
                continue
            key = (pid, int(task.name), int(stat[19]))
            rows[key] = dict(role=role, name=status["Name"], cpus=status["Cpus_allowed_list"],
                             cpu=int(stat[36]), runtime=runtime, wait=wait,
                             migrations=int(migrations) if migrations is not None else None,
                             preemptions=int(status["nonvoluntary_ctxt_switches"]),
                             switches=int(status["voluntary_ctxt_switches"]), stamp=time.monotonic_ns())
        if not any(k[:2] == (pid, pid) for k in rows):
            raise RuntimeError(f"lost process leader {pid}")
    return rows


def deltas(previous, current):
    for key, row in current.items():
        if key not in previous:
            continue
        old = previous[key]
        result = dict(zip(("pid", "tid", "start_ticks"), key))
        result.update({k: row[k] for k in ("role", "name", "cpus", "cpu", "stamp")})
        result["interval_ns"] = row["stamp"] - old["stamp"]
        for k in ("runtime", "wait", "migrations", "preemptions", "switches"):
            a, b = old[k], row[k]
            result[k] = b - a if a is not None and b is not None and b >= a else None
        yield result


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def extract_steps(steps, out, start, end):
    count = 0
    with out.open("w", encoding="utf-8") as stream:
        for path in steps.glob("decode-steps.*.jsonl"):
            with path.open(encoding="utf-8") as src:
                for line in src:
                    if not line.endswith("\n"):
                        break  # live writer may have started the next record
                    step = json.loads(line)
                    if start <= step["start_ns"] <= step["end_ns"] <= end:
                        for req in step["requests"]:
                            req.pop("request_id", None)
                        stream.write(json.dumps(step) + "\n")
                        count += 1
    if not count:
        raise ValueError("no completed decode steps inside the measurement window")


def verify(args):
    if args.mode == "apply":
        script = Path(__file__).resolve().parents[2] / "pypto-serving-affinity/scripts/verify.py"
        runpy.run_path(str(script))["check"](args.log.read_text(errors="replace"), args.replicas, args.chips)


def collect(args, proc=Path("/proc")):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    roles = discover(args.server, args.steps, args.chips, args.replicas, set(args.sub_pids), proc)
    for pid, role in roles.items():
        if role != "worker":
            continue
        env = (proc / str(pid) / "environ").read_bytes().split(b"\0")
        mode = next((v.split(b"=", 1)[1] for v in env if v.startswith(b"PYPTO_SERVING_CPU_BINDING=")), b"off")
        if mode != args.mode.encode():
            raise ValueError(f"worker {pid} mode differs from --mode")
    expected = {}
    if args.mode == "apply":
        log = args.log.read_text(errors="replace")
        for line in re.findall(r"CPU binding apply pid/pool=(\[.*?\])", log):
            entries = ast.literal_eval(line)
            owner, host = entries[-1]
            for pid, pool in entries:
                if pid != owner and roles.get(pid) != ("sub" if pool == host else "chip"):
                    raise ValueError("check --sub-pids against the apply log")
                expected[pid] = set(pool)
        if set(expected) != set(roles) - {args.server}:
            raise ValueError("apply log PIDs disagree with sampled tree")
    verify(args)
    tree = {pid: dict(role=role, ppid=int(fields(proc / str(pid) / "status")["PPid"]))
            for pid, role in roles.items()}
    write_json(out / "process_tree.json", tree)
    write_json(out / "cpu_topology.json", topology(Path("/sys/devices/system/cpu")))
    previous = snapshot(proc, roles)
    leaders = {key for key in previous if key[0] == key[1]}
    budget = next(v["cpus"] for k, v in previous.items() if k[:2] == (args.server, args.server))
    history = {}

    def masks(rows):
        for key, row in rows.items():
            entry = history.setdefault("/".join(map(str, key)), [])
            if not entry or entry[-1] != row["cpus"]:
                entry.append(row["cpus"])
                if key[0] in expected:
                    for part in row["cpus"].split(","):
                        bounds = part.split("-")
                        if not expected[key[0]].issuperset(range(int(bounds[0]), int(bounds[-1]) + 1)):
                            raise ValueError(f"thread {key[1]} outside apply pool: {row['cpus']}")

    masks(previous)
    start = time.perf_counter_ns()
    with (out / "threads.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        with subprocess.Popen(args.command, env={**os.environ, "DIAG_OUT": str(out.resolve())}) as client:
            try:
                while True:
                    try:
                        client.wait(timeout=args.interval)
                    except subprocess.TimeoutExpired:
                        pass
                    finished = client.returncode is not None
                    end = time.perf_counter_ns()
                    current = snapshot(proc, roles)
                    if not leaders.issubset(current):
                        raise ValueError("server process changed during measurement")
                    masks(current)
                    for row in deltas(previous, current):
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    previous = current
                    if finished:
                        break
            except BaseException:
                if client.poll() is None:
                    client.terminate()
                raise
    if client.returncode:
        raise SystemExit(client.returncode)
    verify(args)
    write_json(out / "thread_affinity.json", history)
    extract_steps(args.steps, out / "decode_steps.jsonl", start, end)
    write_json(out / "run.json", dict(mode=args.mode, case=args.case, budget=budget, replicas=args.replicas,
                                      chips=args.chips, start_ns=start, end_ns=end))
    print(f"Captured {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=int, required=True)
    parser.add_argument("--steps", type=Path, required=True)
    parser.add_argument("--mode", choices=["off", "apply"], required=True)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--case", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--chips", type=int, default=8)
    parser.add_argument("--sub-pids", type=int, nargs="*", default=[])
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    if not args.command or not 0.1 <= args.interval <= 60 or (args.mode == "apply" and not args.log):
        parser.error("supply -- CLIENT ... and interval 0.1..60, plus --log for apply")
    collect(args)
