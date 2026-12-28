# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text.
# -----------------------------------------------------------------------------------------------------------

"""Request stages of the single role. Stage ids and sums follow segments.json."""

from collections import defaultdict

# Top-level stages of one request in execution order, named as
# examples/pd/servingbench/segments.json. A residual names the uncollected
# stages whose position lies between the stages that bound it.
ORDER = (
    "req_resolve",
    "tokenizer",
    "add_request",
    "queue_time",
    "schedule",
    "dispatch",
    "forward",
    "sampling",
    "detokenizer",
)
POSITION = {name: index for index, name in enumerate(ORDER)}
# Span -> (stage, enclosing stage or None for top level, request-local or batch-shared).
# A stage sums every span that maps to it, so hash covers admission and schedule time.
SOURCES = {
    "chat_template": ("chat_template", "req_resolve", "local"),
    "req_resolve": ("req_resolve", None, "local"),
    "tokenizer": ("tokenizer", None, "local"),
    "add_request": ("add_request", None, "local"),
    "hash": ("hash", "add_request", "local"),
    "hash.check": ("hash", "add_request", "local"),
    "schedule.queue_time": ("queue_time", None, "local"),
    "schedule": ("schedule", None, "shared"),
    "schedule.hash": ("hash", "schedule", "shared"),
    "schedule.lookup": ("lookup", "schedule", "shared"),
    "schedule.alloc": ("alloc", "schedule", "shared"),
    "schedule.dispatch": ("dispatch", None, "shared"),
    "forward": ("forward", None, "shared"),
    "worker.forward": ("worker.forward", "forward", "shared"),
    "sampling": ("sampling", None, "local"),
    "detokenizer": ("detokenizer", None, "local"),
}
PARENT = {stage: parent for stage, parent, _ in SOURCES.values() if parent is not None}
STAGES = ("chat_template",) + ORDER[:4] + ("hash",) + ORDER[4:6] + ("lookup", "alloc") + ORDER[6:]
PD_ONLY = "router, pd_prepare_wait, prepare, wait_for_kv and kv_handoff_wait apply to PD roles only"
MISSING, NOT_RUN, NESTED = "missing", "not executed", "nested"


def phase_at(start, ttft_end, last_output):
    if ttft_end is None:
        return "no output"
    if start < ttft_end:
        return "first token"
    return "decode" if last_output is not None and start < last_output else "delivery"


def _between(after, before, position):
    first, last = POSITION.get(after, -1), POSITION.get(before, len(ORDER))
    if first <= last:
        return first < position < last
    step_first = POSITION["schedule"]
    return position > first or step_first <= position < last


def states(request, spans, *, worker_link, worker_seen):
    """Decide the state of every stage from the request path and the collected spans."""
    result = {}

    def put(name, state, note=""):
        result[name] = dict(state=state, note=note)

    bound = request.count > 0
    ok = request.status == "ok"
    admitted = request.admitted
    scheduled = bool(spans["schedule"]) or bool(request.tokens)
    before_engine = (f"request ended before the engine ({request.status})" if not ok
                     else "engine did not report this request")
    forwards = spans["forward"]
    cache_off = request.prefix_cache is False

    if spans["chat_template"]:
        put("chat_template", NESTED)
    elif request.entry == "http.chat":
        put("chat_template", MISSING if ok else NOT_RUN, "" if ok else f"request ended before it ({request.status})")
    else:
        put("chat_template", NOT_RUN, f"no chat template on this entry ({request.entry or 'unknown'})")

    for name in ("req_resolve", "tokenizer"):
        if spans[name]:
            put(name, "measured")
        else:
            put(name, MISSING if bound else NOT_RUN, "" if bound else before_engine)

    if spans["add_request"]:
        put("add_request", "measured")
    else:
        put("add_request", MISSING if bound else NOT_RUN, "engine core reported no admission" if bound else before_engine)

    hashed = spans["hash"] or spans["hash.check"] or spans["schedule.hash"]
    if hashed:
        put("hash", NESTED, "no full cacheable block" if request.hash_blocks == 0 else "")
    elif not bound:
        put("hash", NOT_RUN, before_engine)
    elif cache_off:
        put("hash", NOT_RUN, "prefix cache disabled")
    else:
        put("hash", MISSING, "" if admitted else "admission not observed")

    for name in ("queue_time", "schedule"):
        if spans["schedule" if name == "schedule" else "schedule.queue_time"]:
            put(name, "measured" if name == "queue_time" else "shared")
        else:
            put(name, MISSING if scheduled else NOT_RUN, "" if scheduled else "request was never scheduled")
    for name in ("lookup", "alloc"):
        if spans["schedule." + name]:
            put(name, NESTED)
        elif not scheduled:
            put(name, NOT_RUN, "request was never scheduled")
        elif name == "lookup" and cache_off:
            put(name, NOT_RUN, "prefix cache disabled")
        elif name == "lookup" and request.hash_blocks == 0:
            put(name, NOT_RUN, "no full cacheable block")
        else:
            put(name, MISSING, "schedule part not reported")
    lost = f"no worker diagnostic records received (worker link: {worker_link})"
    for name in ("schedule.dispatch", "forward"):
        put(SOURCES[name][0], "shared" if spans[name] else MISSING,
            "" if spans[name] or worker_seen else lost)
    if spans["sampling"]:
        put("sampling", "measured")
    elif forwards and all(row[2].get("sampling_included") for row in forwards):
        put("sampling", NOT_RUN, "device sampling fused into forward")
    elif forwards:
        put("sampling", MISSING, "host sampling not reported")
    else:
        put("sampling", MISSING, "undetermined because forward was not collected")
    put("detokenizer", "measured" if spans["detokenizer"] else
        MISSING if request.tokens else NOT_RUN, "" if request.tokens else "request produced no output")
    return result


def timeline(request, rows, origin, *, worker_link, worker_seen):
    """Cover one request with measured, shared and residual intervals that sum to its lifetime."""
    end = origin + (request.end - request.start)
    spans = defaultdict(list)
    stage_ns = defaultdict(int)
    for start, duration, name, args, _, _ in rows:
        spans[name].append((start, duration, args))
        if name in SOURCES:
            stage_ns[SOURCES[name][0]] += duration
    ttft_end = max((start + duration for start, duration, _ in spans["first_output"]), default=None)
    last_output = max(
        (start + duration for name in ("first_output", "output_interval") for start, duration, _ in spans[name]),
        default=None,
    )
    stage_states = states(request, spans, worker_link=worker_link, worker_seen=worker_seen)
    missing = [name for name in stage_states if stage_states[name]["state"] == MISSING]
    marks = sorted({t for t in (origin, ttft_end, last_output, end) if t is not None and origin <= t <= end})
    forward_steps = {(row[2]["source"], row[2].get("step_id")) for row in spans["forward"]}
    segments = []
    for name, items in spans.items():
        for start, duration, args in items:
            if name not in SOURCES:
                continue
            stage, parent, kind = SOURCES[name]
            top = parent is None or (name == "worker.forward" and (args["source"], args.get("step_id"))
                                     not in forward_steps)
            for low, high in zip(marks, marks[1:]):
                piece_start, piece_end = max(low, start), min(high, start + duration)
                if piece_start < piece_end:
                    segments.append(
                        dict(
                            stage=stage,
                            label=stage if top else parent,
                            kind=kind,
                            top=top,
                            phase=phase_at(piece_start, ttft_end, last_output),
                            start=piece_start,
                            end=piece_end,
                            step=args.get("step_id"),
                            pid=args.get("pid"),
                            source=args["source"],
                        )
                    )
    # Nested spans cover time without being counted again inside their parent.
    segments.sort(key=lambda item: (item["start"], not item["top"], item["end"]))
    pieces, residuals, overlap, cursor, label = [], [], 0, origin, "request start"
    for segment in segments:
        if cursor < segment["start"] and segment["top"]:
            residuals.append(
                dict(
                    stage="residual",
                    kind="residual",
                    phase=phase_at(cursor, ttft_end, last_output),
                    start=cursor,
                    end=segment["start"],
                    after=label,
                    before=segment["label"],
                    step=segment["step"],
                )
            )
        elif segment["start"] < cursor and segment["top"]:
            overlap += min(cursor, segment["end"]) - segment["start"]
        piece = dict(segment, start=max(cursor, segment["start"]))
        if piece["start"] < piece["end"]:
            pieces.append(piece)
        cursor = max(cursor, segment["end"])
        label = segment["label"]
    if cursor < end:
        residuals.append(
            dict(
                stage="residual",
                kind="residual",
                phase=phase_at(cursor, ttft_end, last_output),
                start=cursor,
                end=end,
                after=label,
                before="request end",
                step=None,
            )
        )
    for residual in residuals:
        residual["uncollected"] = [
            name for name in missing if name in POSITION
            and _between(residual["after"], residual["before"], POSITION[name])
        ]
    return dict(
        states=stage_states,
        missing=missing,
        stage_ns=stage_ns,
        pieces=pieces,
        residuals=residuals,
        overlap_ns=overlap,
        ttft_end=ttft_end,
        last_output=last_output,
        end=end,
    )


def compose(covered, limit):
    """Sum interval kinds below a limit. Overlap is reported apart so the parts still add up."""
    totals = dict(local=0, shared=0, overlap=0, residual=0)
    for item in covered:
        amount = max(0, min(item["end"], limit) - item["start"])
        totals[item["kind"]] += amount
    return totals
