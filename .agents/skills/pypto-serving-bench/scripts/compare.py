# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compare two capture directories without importing the inference stack."""

import argparse
from collections import defaultdict
import csv
from html import escape
import json
import math
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def p99(values):
    return sorted(values)[math.ceil(len(values) * 0.99) - 1]


def summarize(folder):
    run = load(folder / "run.json")
    duration = (run["end_ns"] - run["start_ns"]) / 1e9
    totals = defaultdict(lambda: defaultdict(float))
    with (folder / "threads.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["role"], row["pid"], row["tid"], row["start_ticks"], row["name"])
            for k in ("runtime", "wait", "migrations", "preemptions", "switches"):
                if row[k]:
                    totals[key][k] += int(row[k])
    if not totals or duration <= 0:
        raise ValueError("empty CPU window")
    metrics = {}
    hotspots = []
    for role in sorted({key[0] for key in totals}):
        group = [v for key, v in totals.items() if key[0] == role]
        for k, scale, unit in [("runtime", 1e9, "cores"), ("wait", 1e6, "ms/s"),
                               ("migrations", 1, "/s"), ("preemptions", 1, "/s"), ("switches", 1, "/s")]:
            if all(k in row for row in group):
                metrics[f"{role} {k} ({unit})"] = sum(row[k] for row in group) / duration / scale
    chip_wait = defaultdict(float)
    for (role, pid, tid, _, name), counters in totals.items():
        wait = counters.get("wait")
        if wait is not None:
            wait /= 1e6 * duration
            if role == "chip":
                chip_wait[pid] += wait
        runtime = counters.get("runtime")
        hotspots.append([role, pid, tid, name, wait, None if runtime is None else runtime / 1e9 / duration])
    if len(chip_wait) == run["chips"]:
        metrics["chip median wait (ms/s)"] = median(chip_wait.values())
        metrics["chip worst wait (ms/s)"] = max(chip_wait.values())
    buckets = defaultdict(list)
    timeline = defaultdict(list)
    with (folder / "decode_steps.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            step = json.loads(line)
            requests = step["requests"]
            label = (step["mode"], len(requests), step["prefill_requests"])
            buckets[label].append(step)
            timeline[step["worker_id"]].append(step)
    if len(timeline) != run["replicas"]:
        raise ValueError("missing per-worker decode data")
    gaps, intervals = [], []
    for steps in timeline.values():
        last = frontier = None
        for step in sorted(steps, key=lambda x: x["start_ns"]):
            start = step["start_ns"]
            if last is not None:
                intervals.append((start - last) / 1e6)
                gaps.append(max(0, start - frontier) / 1e6)
            last = start
            frontier = max(step["end_ns"], frontier or 0)
    if intervals:
        metrics["start interval p99 (ms)"] = p99(intervals)
        metrics["uncovered p99 (ms)"] = p99(gaps)
    groups = {}
    for (mode, batch, prefill), steps in buckets.items():
        times = [s["step_time_ms"] for s in steps]
        requests = [r for s in steps for r in s["requests"]]
        groups[f"{mode} / B{batch} / P{prefill}"] = [
            len(times), median(times), p99(times),
            sum(r["accepted_tokens"] for r in requests) / max(1, len(requests)),
            sum(r["proposed_drafts"] for r in requests) / max(1, len(requests)),
        ]
    client = load(folder / "bench.json") if (folder / "bench.json").exists() else {}
    for k in ("completed", "failed", "total_output_tokens", "output_throughput", "request_throughput",
              "mean_ttft_ms", "p99_ttft_ms", "mean_tpot_ms", "p99_tpot_ms", "p99_itl_ms"):
        if isinstance(client.get(k), (int, float)) and math.isfinite(client[k]):
            metrics[k] = client[k]
    return run, metrics, groups, hotspots


def diagnose(a, b, ga, gb):
    notes = []
    if not all("completed" in arm and "output_throughput" in arm for arm in (a, b)):
        notes.append("Client data incomplete. Check bench.json before drawing end-to-end conclusions.")
    if any(a.get(k) != b.get(k) for k in ("completed", "total_output_tokens")) or any(
            arm.get("failed") for arm in (a, b)):
        notes.append("Request outcomes differ or include failures. Match successful work before comparing.")
    if min(a.get("completed", 0), b.get("completed", 0)) < 1000:
        notes.append("Request P99 is exploratory below 1000 completed requests per arm.")
    common = ga.keys() & gb.keys()
    if ga.keys() != gb.keys() or any(abs(ga[k][3] - gb[k][3]) > 0.05 for k in common):
        notes.append("Batch mix or accepted tokens differ. Replay identical prompts and compare matched bins.")
    if not all(arm.get("chip wait (ms/s)") and arm.get("worker wait (ms/s)") for arm in (a, b)):
        notes.append("Missing or zero runqueue counters. Check kernel schedstats before interpreting waits.")

    def rises(k):
        return k in a and k in b and b[k] > a[k] * 1.1 and b[k] - a[k] > 0.1

    if rises("worker wait (ms/s)"):
        notes.append("Worker wait rose. Check L3 launch gaps. Increase worker cores one step and recheck chip wait.")
    if rises("chip worst wait (ms/s)"):
        notes.append("Worst chip wait rose. Check its PID, SMT siblings and node mapping before moving host cores.")
    if rises("uncovered p99 (ms)"):
        notes.append("Longer uncovered gaps. Check D backlog and KV arrivals against a sustained decode replay.")
    if a.get("chip migrations (/s)", 0) > b.get("chip migrations (/s)", math.inf):
        notes.append("Chip migrations fell. Verify whether matched step times and actual NPU launch gaps fell too.")
    notes.append("Check a matched Simpler trace for launch skew and kernel duration. Repeat in reverse order.")
    return notes


def fmt(x):
    return "-" if x is None else f"{x:,.3f}" if isinstance(x, float) else str(x)


def table(headers, rows):
    def line(tag, cells):
        return "<tr>" + "".join(f"<{tag}>{escape(fmt(v))}</{tag}>" for v in cells) + "</tr>"
    return "<div><table>" + line("th", headers) + "".join(line("td", r) for r in rows) + "</table></div>"


def compare(off, apply, output):
    first, a, ga, ha = summarize(off)
    second, b, gb, hb = summarize(apply)
    if (first["mode"], second["mode"]) != ("off", "apply"):
        raise ValueError("expected off then apply")
    for k in ("case", "budget", "replicas", "chips"):
        if first[k] != second[k]:
            raise ValueError(f"mismatched {k}")
    if load(off / "cpu_topology.json") != load(apply / "cpu_topology.json"):
        raise ValueError("CPU topology mismatch")
    notes = diagnose(a, b, ga, gb)
    rows = []
    for k in sorted(a.keys() | b.keys()):
        delta = (b[k] / a[k] - 1) * 100 if a.get(k) and k in b else None
        rows.append([k, a.get(k), b.get(k), delta])
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><title>CPU affinity comparison</title>
<style>body{font:16px/1.55 system-ui;color:#182943;background:#f2f6fa;max-width:1100px;margin:auto;padding:3%}
h2{margin-top:2em}div{overflow:auto}table{border-collapse:collapse;width:100%;background:white}
td,th{padding:7px 12px;text-align:right;font-variant-numeric:tabular-nums;border-bottom:1px solid #dde5ee}
th{background:#15385c;color:white}td:first-child,th:first-child{text-align:left}li{padding:4px}
tr:hover{background:#def3ee}</style><h1>CPU affinity comparison</h1>"""
    html += f"<p>{escape(first['case'])} | {first['chips']} chips | CPUs {escape(first['budget'])}</p>"
    html += "<h2>Checks and next experiments</h2><ul>" + "".join(f"<li>{escape(n)}</li>" for n in notes)
    html += """</ul><p>One diagnostic pair. Flags are hypotheses. Wait and gap alerts use a 10% increase
and an absolute change above 0.1 in the displayed units. Check baseline noise before attributing gains.</p>
<h2>Client and host</h2><p>Signed change = 100 x (apply/off - 1). Lower latency is better.
CPU rates cover the whole client process, including startup. Wait sums can exceed 1000 ms/s.
Uncovered time includes gaps in demand and is not NPU idle time.</p>"""
    html += table(["Metric", "Off", "Apply", "Change %"], rows)
    html += "<h2>Decode by mode, batch and prefill count</h2><p>Dispatch to reclaim, including host waits. "
    html += "Accepted tokens precede clipping. Small bins give unstable percentiles.</p>"
    html += table(["Group", "Arm", "Steps", "Median ms", "P99 ms", "Tokens/request/step", "Drafts/request/step"],
                  [[k, arm, *groups.get(k, [None] * 5)] for k in sorted(ga.keys() | gb.keys())
                   for arm, groups in (("off", ga), ("apply", gb))])
    for arm, hot in (("off", ha), ("apply", hb)):
        html += f"<h2>Top threads by runnable wait / {arm}</h2>"
        html += table(["Role", "PID", "TID", "Name", "Wait ms/s", "CPU cores"],
                      sorted(hot, key=lambda r: (r[4] or 0, r[5] or 0), reverse=True)[:20])
    output.write_text(html + "</html>", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("off", type=Path)
    parser.add_argument("apply", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.off, args.apply, args.output)
