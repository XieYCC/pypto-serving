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
import json
import math
import os
import re

from . import trace_stages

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
    "start_ns",
    "end_ns",
    "duration_ns",
)
_LABEL = re.compile(r"[a-zA-Z0-9_.:-]{1,128}")


def number(value):
    return type(value) is int and 0 <= value < 2**63


def _lane_name(lane):
    attempt, source, role, pid, rank, name = lane
    label = " ".join(part for part in (source, role, f"pid {pid}" if pid else None, f"rank {rank}" if rank else None)
                     if part)
    return f"{label} {name}" if label else name


class Window:
    def __init__(self, n, role, build=None):
        self.n = n
        self.role = role
        self.build = build
        self.done = deque()
        self.events = OrderedDict()
        self.size = 0
        self.dropped = 0
        # One wall-minus-monotonic offset per source: its processes share the
        # monotonic clock, and per-row pairing misplaces spans by up to a clock tick.
        self.offset = {}
        self.local_pid = os.getpid()
        self.worker_seen = False
        self.worker_link = None

    def add(self, source, payload):
        row = json.loads(payload) if isinstance(payload, bytes) else payload
        if row.get("version") != 2 or not _LABEL.fullmatch(row["span"]) or not number(row["wall_ns"]):
            return False
        members = [row["request_id"]] if row.get("request_id") else row.get("request_ids", [])
        if not isinstance(members, list):
            return False
        args = {key: row[key] for key in _NUMBERS if number(row.get(key))}
        if row.get("phase") in ("prefill", "decode"):
            args["phase"] = row["phase"]
        if type(row.get("sampling_included")) is bool:
            args["sampling_included"] = row["sampling_included"]
        if not row.get("request_id"):
            args["batch_size"] = len(members)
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
        mono = None
        if number(row.get("start_ns")) and number(row.get("emit_mono_ns")):
            mono = row["start_ns"]
            offset = row["wall_ns"] - row["emit_mono_ns"]
            self.offset[source] = min(self.offset.get(source, offset), offset)
            start = self.offset[source] + mono
        elif "entry_unix_ns" in args:
            start = args["entry_unix_ns"]
        else:
            args["estimated_start"] = True
        if number(row.get("pid")) and row["pid"] != self.local_pid:
            self.worker_seen = True
        for rid in dict.fromkeys(m for m in members if isinstance(m, str) and _LABEL.fullmatch(m)):
            data = self.events.setdefault(rid, deque())
            self.events.move_to_end(rid)
            ordinal = row.get("request_steps", {}).get(rid)
            data.append((start, duration, row["span"], args, ordinal if number(ordinal) else None, mono))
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

    def placed(self, rows):
        """Re-anchor every span on the latest offset of its producing process."""
        result = []
        for start, duration, name, args, ordinal, mono in rows:
            offset = self.offset.get(args["source"])
            if mono is not None and offset is not None:
                start = offset + mono
            result.append((start, duration, name, args, ordinal, mono))
        return sorted(result, key=lambda row: row[0])

    def origin(self, request):
        offset = self.offset.get("local")
        if offset is not None:
            return offset + request.start
        return request.wall - request.end + request.start

    def stages(self, request, rows, index, events):
        model = trace_stages.timeline(
            request, rows, self.origin(request), worker_link=self.worker_link, worker_seen=self.worker_seen
        )
        origin = model["end"] - (request.end - request.start)
        states = model["states"]
        skipped = [f"{name} ({state['note']})" for name, state in states.items()
                   if state["state"] == trace_stages.NOT_RUN]
        items = [
            dict(piece, state="measured" if piece["kind"] == "local" else "shared", count=1,
                 ms=piece["end"] - piece["start"])
            for piece in model["pieces"] if piece["top"]
        ] + [
            dict(residual, state="residual", count=1, ms=residual["end"] - residual["start"])
            for residual in model["residuals"]
        ]
        lane = (0, "local", self.role, self.local_pid, None, "residual")
        for residual in model["residuals"]:
            events.append(
                dict(
                    name="residual",
                    cat="residual",
                    cname="grey",
                    ph="X",
                    pid=index,
                    tid=lane,
                    ts=residual["start"] / 1000,
                    dur=(residual["end"] - residual["start"]) / 1000,
                    args=dict(
                        after=residual["after"],
                        before=residual["before"],
                        phase=residual["phase"],
                        step_id=residual["step"],
                        uncollected=", ".join(residual["uncollected"]),
                        request_id=request.attempts[-1] if request.attempts else "",
                    ),
                )
            )
        forward_steps = {(row[3]["source"], row[3].get("step_id")) for row in rows if row[2] == "forward"}
        for start, duration, name, args, _, _ in rows:
            common = dict(start=start, end=start + duration, step=args.get("step_id"), pid=args.get("pid"),
                          phase=trace_stages.phase_at(start, model["ttft_end"], model["last_output"]),
                          count=1, ms=duration)
            if name in ("first_output", "output_interval"):
                items.append(dict(common, stage=name, kind="elapsed", state="elapsed"))
            source = trace_stages.SOURCES.get(name)
            if source is None or (name == "worker.forward" and (args["source"], args.get("step_id"))
                                  not in forward_steps):
                continue
            stage, parent, _ = source
            if parent is None:
                continue
            items.append(dict(common, stage=stage, kind="nested", state="nested", parent=parent, span=name,
                              note=states.get(stage, {}).get("note") or None))
        # Aggregate the repeating decode steps per stage; itemize the first-token phase.
        merged, single = OrderedDict(), []
        for item in items:
            if item["phase"] != "decode":
                single.append(item)
                continue
            row = merged.setdefault((item["stage"], item["state"], item.get("parent"), item.get("span")),
                                    dict(item, count=0, ms=0, uncollected=[]))
            row["count"] += 1
            row["ms"] += item["ms"]
            row["end"] = max(row["end"], item["end"])
            row["uncollected"] += item.get("uncollected", [])
        items = sorted(single + list(merged.values()), key=lambda item: (item["start"], item["state"] == "residual"))
        table, placed = [], set()
        for item in items:
            table.append(item)
            for name in item.get("uncollected", []):
                if name not in placed:
                    placed.add(name)
                    table.append(dict(item, stage=name, state="missing", ms=None, count=1, span=None, parent=None,
                                      note=states[name]["note"] or "not collected; its time is inside this residual"))
        # A stage without a span has no time of its own: nested ones follow their enclosing stage.
        for name in model["missing"]:
            if name in placed:
                continue
            placed.add(name)
            parent = trace_stages.PARENT.get(name)
            owners = [position for position, item in enumerate(table) if item["stage"] == parent]
            row = dict(stage=name, state="missing", start=origin, end=origin, ms=None, count=1, step=None,
                       phase="first token" if model["ttft_end"] else "no output", span=None, parent=None,
                       note=states[name]["note"] or "not collected")
            table.insert(owners[-1] + 1 if owners else len(table), row)
        for name in trace_stages.STAGES:
            if states[name]["state"] == trace_stages.NOT_RUN:
                table.append(dict(stage=name, state="not executed", start=model["end"], end=model["end"], ms=None,
                                  count=1, step=None, phase=None, span=None, parent=None,
                                  note=states[name]["note"]))
        table.append(dict(stage="pd_stages", state="not executed", start=model["end"], end=model["end"], ms=None,
                          count=1, step=None, phase=None, span=None, parent=None, note=trace_stages.PD_ONLY))
        summary = []
        for name in trace_stages.STAGES[1:]:
            ms = model["stage_ns"].get(name)
            state = states[name]["state"]
            summary.append(f"{name} {state}" if ms is None else f"{name} {ms / 1e6:.3f}" + ("*" if state == "shared" else ""))
        totals = {
            phase: trace_stages.compose(model["pieces"] + model["residuals"], limit)
            for phase, limit in (("ttft", model["ttft_end"]), ("e2e", model["end"])) if limit is not None
        }
        return model, dict(rows=table, origin=origin, summary="; ".join(summary)), skipped, totals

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
        skipped = []
        if self.role == "single":
            metrics["hash_blocks"] = request.hash_blocks
        intervals = []
        detail = []
        view = None
        for attempt, key in enumerate(ids, request.count - len(ids) + 1):
            rows = self.placed(self.events.get(key, ()))
            steps = {
                (a["source"], a["step_id"]): step
                for _, _, name, a, step, _ in rows
                if name == "schedule" and "step_id" in a
            }
            # Cross-host ordering is approximate. Preserve the producer duration.
            # Align a skewed node clock only when its receive precedes dispatch.
            dispatch = {
                a["source"]: start + duration
                for start, duration, name, a, _, _ in rows
                if name == "router" and "entry_unix_ns" in a
            }
            shifts = {
                a["source"]: max(0, dispatch[a["source"]] - start)
                for start, _, name, a, _, _ in rows
                if name == "req_resolve" and a["source"] in dispatch
            }
            if not rows:
                missing.append(f"attempt {attempt} spans")
            if key == rid and self.role == "single":
                model, view, skipped, totals = self.stages(request, rows, index, events)
                missing.extend(model["missing"])
                metrics["entry"] = request.entry
                for phase, limit in (("ttft", model["ttft_end"]), ("e2e", model["end"])):
                    if limit is None:
                        continue
                    for kind in ("local", "shared", "residual", "overlap"):
                        metrics[f"{phase}_{kind}_ms"] = totals[phase][kind] / 1e6
                    metrics[f"{phase}_total_ms"] = (limit - view["origin"]) / 1e6
                metrics["uncollected"] = ", ".join(model["missing"])
                metrics["stages"] = "; ".join(
                    f"{name}={state['state']}" for name, state in model["states"].items()
                )
                for stage, ns in model["stage_ns"].items():
                    metrics[f"{stage}_ms"] = ns / 1e6
            if key == rid and self.role == "router":
                for needed in ("pd_proxy_request", "prefill_ttft", "decode_ttft"):
                    if not any(row[2] == needed for row in rows):
                        missing.append(needed)
            for start, duration, name, args, _, _ in rows:
                ordinal = args.get("decode_step", steps.get((args["source"], args.get("step_id"))))
                fields = dict(args, request_id=key, attempt=attempt, request_step=ordinal)
                if name == "hash" and request.hash_blocks == 0:
                    name = "hash.check"
                scope = "request"
                if "batch_size" in args:
                    scope = f"batch ({args['batch_size']})"
                if name in ("schedule.hash", "schedule.lookup", "schedule.alloc"):
                    scope += " inside schedule"
                if name in ("first_output", "output_interval"):
                    scope = "elapsed (overlaps stages)"
                if name == "forward" and args.get("sampling_included"):
                    scope += " incl. sampling"
                fields["scope"] = scope
                if name != "router" and shifts.get(args["source"]):
                    fields["clock_adjustment_ns"] = shifts[args["source"]]
                    start += shifts[args["source"]]
                stage = trace_stages.SOURCES.get(name)
                if stage is not None:
                    fields["stage"] = stage[0]
                lane = (
                    attempt, args["source"], args["role"], args.get("pid"), args.get("tp_rank"),
                    name if stage is None or stage[0] == name else f"{stage[0]} [{name}]",
                )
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
                detail.append((attempt, args.get("phase", args["role"]), name, ordinal, scope, duration / 1e6))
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
        metrics["skipped"] = ", ".join(skipped)
        events.append(dict(ph="M", name="process_name", pid=index, tid=0, args=dict(name=rid)))
        events.append(
            dict(
                name="request",
                cat=self.role,
                ph="X",
                pid=index,
                tid=0,
                ts=self.origin(request) / 1000,
                dur=(request.end - request.start) / 1000,
                args=metrics,
            )
        )
        return metrics, detail, view

    def write(self, path, losses):
        path.mkdir(parents=True, exist_ok=True)
        events = []
        for index, request in enumerate(self.done, 1):
            self.project(request, index, events)
        lanes = {}
        for event in events:
            if isinstance(event["tid"], tuple):
                lanes.setdefault((event["pid"], event["tid"]), len(lanes) + 1)
        for (pid, lane), tid in lanes.items():
            events.append(dict(ph="M", name="thread_name", pid=pid, tid=tid, args=dict(name=_lane_name(lane))))
        for event in events:
            if isinstance(event["tid"], tuple):
                event["tid"] = lanes[(event["pid"], event["tid"])]
        lost = losses + self.dropped
        data = dict(traceEvents=events, displayTimeUnit="ms", dropped=lost, build=self.build)
        tmp = path / "trace.json.tmp"
        tmp.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf8")
        os.replace(tmp, path / "trace.json")
