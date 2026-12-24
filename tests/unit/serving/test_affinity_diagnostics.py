# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Exercise the benchmark helpers with a synthetic Linux process tree."""

import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[3] / ".agents/skills/pypto-serving-bench/scripts"
collector = runpy.run_path(str(SCRIPTS / "collect.py"))
report = runpy.run_path(str(SCRIPTS / "compare.py"))


def process(proc, pid, parent, cpus, children=""):
    base = proc / str(pid)
    task = base / "task" / str(pid)
    task.mkdir(parents=True, exist_ok=True)
    status = (f"Name:\t<thread>\nPPid:\t{parent}\nCpus_allowed_list:\t{cpus}\n"
              "voluntary_ctxt_switches:\t2\nnonvoluntary_ctxt_switches:\t4\n")
    (base / "status").write_text(status)
    (task / "status").write_text(status)
    (task / "children").write_text(children)
    (task / "stat").write_text(f"{pid} (python ) worker) S " + "1 " * 45)
    (task / "schedstat").write_text("100 20 3")
    (task / "sched").write_text("se.nr_migrations : 123")


CLIENT = """
import json, os, pathlib, sys, time
out = pathlib.Path(os.environ["DIAG_OUT"])
path = pathlib.Path(sys.argv[1])
now = time.perf_counter_ns()
with path.open("a") as f:
    for i in range(3):
        step = dict(worker_id="a", start_ns=now + 100*i, end_ns=now + 150 + 100*i,
                    step_time_ms=0.00015, mode="async", prefill_requests=0,
                    requests=[dict(request_id="sensitive", accepted_tokens=2, proposed_drafts=1)])
        print(json.dumps(step), file=f)
pathlib.Path(sys.argv[2]).write_text("120 30 5")
(out / "bench.json").write_text(json.dumps(dict(output_throughput=100, completed=5)))
"""


def test_diagnostic_pair(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    process(proc, 10, 1, "0-7")
    process(proc, 20, 10, "0-1", "30")
    process(proc, 30, 20, "2-7")
    steps = tmp_path / "steps"
    steps.mkdir()
    source = steps / "decode-steps.20.jsonl"
    log = tmp_path / "apply.log"
    log.write_text("CPU binding apply pid/pool=[(30, (2, 3, 4, 5, 6, 7)), (20, (0, 1))]\n"
                   "CPU binding checked 2 threads, changed 2\n")
    counter = proc / "30/task/30/schedstat"
    verifier = runpy.run_path(str(SCRIPTS.parents[1] / "pypto-serving-affinity/scripts/verify.py"))
    original = runpy.run_path
    monkeypatch.setattr(runpy, "run_path", lambda file: {
        "check": lambda *args: verifier["check"](*args, root=proc)
    } if Path(file).name == "verify.py" else original(file))
    for mode in ("off", "apply"):
        (proc / "20/environ").write_bytes(f"PYPTO_SERVING_CPU_BINDING={mode}\0".encode())
        source.write_text('{"start_ns": 1, "end_ns": 2}\n')
        counter.write_text("100 20 3")
        out = tmp_path / mode
        args = SimpleNamespace(mode=mode, case="B1", server=10, steps=steps, chips=1,
                               replicas=1, sub_pids=[], out=out, interval=0.1, log=log,
                               command=[sys.executable, "-c", CLIENT, str(source), str(counter)])
        collector["collect"](args, proc=proc)
        assert "sensitive" not in (out / "decode_steps.jsonl").read_text()
        _, metrics, groups, _ = report["summarize"](out)
        assert metrics["chip wait (ms/s)"] > 0
        assert metrics["uncovered p99 (ms)"] == 0
        assert groups["async / B1 / P0"][0] == 3

    html = tmp_path / "comparison.html"
    report["compare"](tmp_path / "off", tmp_path / "apply", html)
    assert "&lt;thread&gt;" in html.read_text(encoding="utf-8")
    summary = out / "run.json"
    summary.write_text(json.dumps(dict(json.loads(summary.read_text()), budget="1-7")))
    with pytest.raises(ValueError, match="budget"):
        report["compare"](tmp_path / "off", tmp_path / "apply", html)


def test_reused_tid_is_not_charged():
    assert not list(collector["deltas"]({(1, 2, 10): {}}, {(1, 2, 11): {}}))


def test_reject_ambiguous_process_tree(tmp_path):
    process(tmp_path, 20, 10, "0-1", "30 40")
    (tmp_path / "decode-steps.20.jsonl").touch()
    with pytest.raises(ValueError, match="PID tree"):
        collector["discover"](10, tmp_path, 1, 1, set(), tmp_path)
    roles = collector["discover"](10, tmp_path, 1, 1, {40}, tmp_path)
    assert roles == {10: "frontend", 20: "worker", 30: "chip", 40: "sub"}
