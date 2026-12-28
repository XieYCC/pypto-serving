# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Single-writer v2 projection. Keep terminal order independent of event arrival."""

from collections import OrderedDict, deque
from html import escape
import json
import math
import os
import re

_NUMBERS = (
    "pid",
    "step_id",
    "decode_step",
    "device_id",
    "tp_rank",
    "engine_index",
    "prompt_tokens",
    "output_tokens",
    "http_status",
    "entry_unix_ns",
)
_LABEL = re.compile(r"[a-zA-Z0-9_.:-]{1,128}")


def number(value):
    return type(value) is int and 0 <= value < 2**63


class Window:
    def __init__(self, n, role):
        self.n = n
        self.role = role
        self.done = deque()
        self.events = OrderedDict()
        self.size = 0
        self.dropped = 0

    def add(self, source, payload):
        row = json.loads(payload) if isinstance(payload, bytes) else payload
        if row.get("version") != 2 or not _LABEL.fullmatch(row["span"]) or not number(row["wall_ns"]):
            return False
        members = [row["request_id"]] if row.get("request_id") else row.get("request_ids", [])
        if not isinstance(members, list):
            return False
        args = {key: row[key] for key in _NUMBERS if number(row.get(key))}
        role = row.get("role", self.role)
        if role not in ("router", "single", "prefill", "decode"):
            return False
        status = row.get("status")
        args.update(role=role, source=source, status=status if status in ("ok", "cancelled") else "error")
        for key in ("ttft_ms", "e2e_ms"):
            value = row.get(key)
            if type(value) in (float, int) and 0 <= value < 1e12 and math.isfinite(value):
                args[key] = value
        duration = row.get("duration_ns")
        if not number(duration):
            duration = int(args.get("e2e_ms", 0) * 1e6)
        start = row["wall_ns"] - duration
        if number(row.get("start_ns")) and number(row.get("emit_mono_ns")):
            start = row["wall_ns"] + row["start_ns"] - row["emit_mono_ns"]
        elif "entry_unix_ns" in args:
            start = args["entry_unix_ns"]
        else:
            args["estimated_start"] = True
        for rid in dict.fromkeys(m for m in members if isinstance(m, str) and _LABEL.fullmatch(m)):
            data = self.events.setdefault(rid, deque())
            self.events.move_to_end(rid)
            ordinal = row.get("request_steps", {}).get(rid)
            data.append((start, duration, row["span"], args, ordinal if number(ordinal) else None))
            self.size += 1
            if len(data) > 4096:
                data.popleft()
                self.size -= 1
                self.dropped += 1
            while self.size > 65536:
                removed = len(self.events.popitem(last=False)[1])
                self.size -= removed
                self.dropped += removed
        return True

    def finish(self, request):
        self.done.append(request)
        if len(self.done) > self.n:
            old = self.done.popleft()
            for rid in old.attempts:
                self.size -= len(self.events.pop(rid, ()))

    def project(self, request, index, events):
        ids = list(request.attempts)
        rid = ids[-1] if ids else f"unbound-{request.start}"
        missing = []
        if not ids:
            missing.append("request_id")
        if len(ids) < request.count:
            missing.append("earlier attempts")
        metrics = dict(
            request_id=rid,
            status=request.status,
            attempts=request.count,
            http_status=request.http,
            prompt_tokens=request.prompt,
            output_tokens=request.tokens,
            e2e_ms=(request.end - request.start) / 1e6,
        )
        intervals = []
        detail = []
        for attempt, key in enumerate(ids, request.count - len(ids) + 1):
            rows = self.events.get(key, ())
            steps = {
                (a["source"], a["step_id"]): step
                for _, _, name, a, step in rows
                if name == "schedule" and "step_id" in a
            }
            # Cross-host ordering is approximate. Preserve the producer duration.
            # Align a skewed node clock only when its receive precedes dispatch.
            dispatch = {
                a["source"]: start + duration
                for start, duration, name, a, _ in rows
                if name == "router" and "entry_unix_ns" in a
            }
            shifts = {
                a["source"]: max(0, dispatch[a["source"]] - start)
                for start, _, name, a, _ in rows
                if name == "req_resolve" and a["source"] in dispatch
            }
            if not rows:
                missing.append(f"attempt {attempt} spans")
            if key == rid and self.role == "router":
                for needed in ("pd_proxy_request", "prefill_ttft", "decode_ttft"):
                    if not any(row[2] == needed for row in rows):
                        missing.append(needed)
            for start, duration, name, args, _ in sorted(rows, key=lambda row: row[0]):
                ordinal = args.get("decode_step", steps.get((args["source"], args.get("step_id"))))
                fields = dict(args, request_id=key, attempt=attempt, request_step=ordinal)
                if name != "router" and shifts.get(args["source"]):
                    fields["clock_adjustment_ns"] = shifts[args["source"]]
                    start += shifts[args["source"]]
                lane = (attempt, args["source"], args["role"], args.get("pid"), args.get("tp_rank"), name)
                events.append(
                    dict(
                        name=name,
                        cat=args["role"],
                        ph="X",
                        pid=index,
                        tid=lane,
                        ts=start / 1000,
                        dur=duration / 1000,
                        args=fields,
                    )
                )
                detail.append((attempt, args["role"], name, ordinal, duration / 1e6))
                if key != rid:
                    continue
                if name == "pd_proxy_request":
                    metrics.update({k: args[k] for k in ("ttft_ms", "e2e_ms") if k in args})
                    if args["status"] == "error" and metrics["status"] == "ok":
                        metrics["status"] = "error"
                elif name == "request_summary":
                    metrics.update({k: args[k] for k in ("prompt_tokens", "output_tokens") if k in args})
                elif args["status"] == "ok":
                    if name in ("first_output", "end_to_end_ttft"):
                        metrics.setdefault("ttft_ms", duration / 1e6)
                    elif name in ("prefill_ttft", "decode_ttft"):
                        metrics[name] = duration / 1e6
                    elif name == "output_interval":
                        intervals.append(duration / 1e6)
        if self.role in ("prefill", "decode") and self.role + "_ttft" in metrics:
            metrics["ttft_ms"] = metrics[self.role + "_ttft"]
        if intervals:
            metrics["tpot_ms"] = sum(intervals) / len(intervals)
        for field in ("ttft_ms", "tpot_ms"):
            if field not in metrics:
                missing.append(field)
        metrics["missing"] = ", ".join(missing)
        events.append(dict(ph="M", name="process_name", pid=index, tid=0, args=dict(name=rid)))
        events.append(
            dict(
                name="request",
                cat=self.role,
                ph="X",
                pid=index,
                tid=0,
                ts=(request.wall - request.end + request.start) / 1000,
                dur=(request.end - request.start) / 1000,
                args=metrics,
            )
        )
        return metrics, detail

    def write(self, path, losses):
        path.mkdir(parents=True, exist_ok=True)
        events = []
        rows = [self.project(request, i, events) for i, request in enumerate(self.done, 1)]
        lanes = {}
        for event in events:
            if event["tid"]:
                event["tid"] = lanes.setdefault(event["tid"], len(lanes) + 1)
        lost = losses + self.dropped
        data = dict(traceEvents=events, displayTimeUnit="ms", dropped=lost)
        for filename, body in (
            ("trace.json", json.dumps(data, allow_nan=False, separators=(",", ":"))),
            ("index.html", dashboard(rows, lost)),
        ):
            tmp = path / (filename + ".tmp")
            tmp.write_text(body, encoding="utf8")
            os.replace(tmp, path / filename)


def dashboard(rows, lost):
    def cells(values):
        def show(value):
            if isinstance(value, float):
                return f"{value:.3f}"
            return escape(str(value)) if value is not None else "&mdash;"

        return "".join(f"<td>{show(value)}</td>" for value in values)

    parts = [
        """<!doctype html><meta charset="utf-8"><title>ServingBench</title>
<style>body{font:14px system-ui;background:#f4f7fa;color:#17314b;margin:3%}
table{width:100%;background:white;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:9px;text-align:left;border-bottom:1px solid #dde5ed}
th{background:#193952;color:white}summary{cursor:pointer;color:#07665d}
tr:hover{background:#eef9f9}details table{font-size:13px}</style>
<h1>ServingBench &middot; Recent requests</h1>""",
        f"<p>{len(rows)} terminal requests &middot; {lost} dropped records or gaps &middot; "
        "Newest first &middot; Times in ms &middot; <a href='trace.json'>Perfetto JSON</a></p>",
        "<table><tr><th>Request<th>Status<th>HTTP<th>Attempts<th>Input<th>Output<th>E2E<th>TTFT"
        "<th>TPOT<th>Prefill<th>Decode<th>Missing</tr>",
    ]
    for metrics, detail in reversed(rows):
        parts.append(
            "<tr>"
            + cells(
                metrics.get(k)
                for k in (
                    "request_id",
                    "status",
                    "http_status",
                    "attempts",
                    "prompt_tokens",
                    "output_tokens",
                    "e2e_ms",
                    "ttft_ms",
                    "tpot_ms",
                    "prefill_ttft",
                    "decode_ttft",
                    "missing",
                )
            )
            + "</tr>"
        )
        if detail:
            parts.append(
                f"<tr><td colspan=12><details><summary>{len(detail)} spans</summary>"
                "<table><tr><th>Attempt<th>Role<th>Stage<th>Step<th>Duration</tr>"
            )
            scale = max(max(row[-1] for row in detail), 0.001)
            for row in detail:
                width = 100 * row[-1] / scale
                bar = f"linear-gradient(to right,#bde8df {width:.2f}%,transparent {width:.2f}%)"
                parts.append(f'<tr>{cells(row[:-1])}<td style="background:{bar}">{row[-1]:.3f}</td></tr>')
            parts.append("</table></details></td></tr>")
    return "".join(parts) + "</table>"
