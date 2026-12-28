# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Optional ServingBench sidecar. No network, parsing or file I/O on producers."""

import argparse
import asyncio
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import threading
import time
import uuid

_LOG = logging.getLogger(__name__)
_current = ContextVar("servingbench_request", default=None)
active = None

# Markers are matched verbatim against source text: keep them equal to the call sites.
_HOOKS = {
    "cli/main.py": ("servingbench_trace.session(", "@servingbench_trace.offline"),
    "serving/engine/async_engine.py": (
        "servingbench_trace.tokenize(", "servingbench_trace.admit(", "servingbench_trace.step_result(",
        "servingbench_trace.generated(", "pd_diag.record_schedule(", 'pd_diag.measure("detokenizer"',
    ),
    "serving/sched/scheduler.py": (
        'pd_diag.measure("hash"', 'interval("add_request"', "diag_queue_enter_ns",
    ),
    "serving/server/server.py": (
        "servingbench_trace.entry(", 'pd_diag.measure("chat_template"',
    ),
    "serving/server/serving_worker.py": (
        "servingbench_trace.worker_link(", "pd_diag.worker_step", "pd_diag.record_sample_ready",
        "decode_forward_ns",
    ),
    "observability/pd_diag.py": ('"schedule.queue_time"', "def schedule_part"),
}
_STAMPED = (
    "cli/main.py",
    "observability/pd_diag.py",
    "observability/pd_diag_transport.py",
    "observability/servingbench_trace.py",
    "observability/trace_report.py",
    "observability/trace_stages.py",
    "serving/engine/async_engine.py",
    "serving/sched/scheduler.py",
    "serving/server/server.py",
    "serving/server/serving_worker.py",
)


def build_identity(root=None):
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    modules, missing = {}, []
    for name in _STAMPED:
        try:
            source = (root / name).read_bytes()
        except OSError:
            modules[name] = None
            missing.append(f"{name}: source unreadable")
            continue
        modules[name] = hashlib.sha1(source.replace(b"\r\n", b"\n")).hexdigest()[:12]
        missing.extend(f"{name}: {hook}" for hook in _HOOKS.get(name, ()) if hook.encode() not in source)
    digest = hashlib.sha1(" ".join(str(value) for value in modules.values()).encode()).hexdigest()[:12]
    return dict(id=digest, package=str(root), modules=modules, missing=missing)


def check(argv=None):
    parser = argparse.ArgumentParser(prog="servingbench-trace-check")
    parser.add_argument("--check", nargs="?", const="", default="", required=True, metavar="PACKAGE_ROOT")
    result = build_identity(parser.parse_args(argv).check or None)
    print(json.dumps(dict(ok=not result["missing"], **result), indent=2))
    return int(bool(result["missing"]))


def add_argument(parser):
    def count(value):
        n = int(value)
        if n < 0:
            raise argparse.ArgumentTypeError("expected a nonnegative request count")
        return n

    parser.add_argument(
        "--servingbench-trace",
        type=count,
        default=0,
        metavar="N",
        help="Write offline Perfetto trace snapshots for the last N requests (0 disables)",
    )


@contextmanager
def session(n, role, peers=()):
    global active
    if not n:
        yield
        return

    from . import pd_diag

    recorder = Recorder(n, role, peers)
    previous = pd_diag.TRACE_ENABLED
    single = pd_diag.SINGLE_TRACE
    pd_diag.SINGLE_TRACE = role == "single"
    pd_diag.TRACE_ENABLED = True
    active = recorder
    try:
        recorder.start()
        yield
    finally:
        active = None
        pd_diag.SINGLE_TRACE = single
        pd_diag.TRACE_ENABLED = previous
        recorder.close()


def flush():
    if active is not None:
        active.close()


class Request:
    def __init__(self):
        self.attempts = deque(maxlen=16)
        self.count = 0
        self.start = time.perf_counter_ns()
        self.last = None
        self.prompt = self.tokens = None
        self.hash_blocks = None
        self.admitted = False
        self.prefix_cache = None
        self.admission_ns = None
        self.status = "ok"
        self.http = None
        self.entry = None


@contextmanager
def lifecycle():
    request = Request()
    token = _current.set(request)
    try:
        yield request
    except (asyncio.CancelledError, GeneratorExit):
        request.status = "cancelled"
        raise
    except BaseException as error:
        request.status = "cancelled" if type(error).__name__ == "ClientDisconnect" else "error"
        raise
    finally:
        _current.reset(token)
        request.end = time.perf_counter_ns()
        request.wall = time.time_ns()
        if active is not None:
            active.finished.append(request)


def entry(kind):
    """Name the path a request entered by, which decides which stages can run."""
    if active is not None and (request := _current.get()) is not None:
        request.entry = request.entry or kind


def worker_link(linked):
    """Record whether workers got the diagnostic queue that carries their spans."""
    if active is not None:
        active.worker_link = linked
        active.window.worker_link = linked


def bind(rid):
    if active is not None and (request := _current.get()) is not None:
        if not isinstance(rid, str) or not 0 < len(rid) <= 128:
            return
        request.attempts.append(rid)
        request.count += 1


def fail():
    if active is not None and (request := _current.get()) is not None:
        request.status = "error"


def tokenize(rid, encode, prompt):
    from . import pd_diag

    request = _current.get()
    start = pd_diag.now_ns()
    if request is not None:
        pd_diag.interval("req_resolve", request.start, end_ns=start, rid=rid)
    status = "ok"
    try:
        tokens = encode(prompt)
    except BaseException as error:
        status = "cancelled" if type(error).__name__ == "CancelledError" else "error"
        raise
    finally:
        end = time.perf_counter_ns()
        pd_diag.interval("tokenizer", start, end_ns=end, rid=rid, status=status)
    if request is not None:
        request.admission_ns = end
        request.prompt = len(tokens)
    return tokens


def admit(scheduler, request):
    from . import pd_diag

    state = _current.get()
    if state is None:
        scheduler.add_request(request)
        return None
    state.prefix_cache = scheduler.config.enable_prefix_cache
    # Admission timing must not depend on the tokenizer hook having recorded its end.
    admission = state.admission_ns if state.admission_ns is not None else time.perf_counter_ns()
    with pd_diag.request_scope(request.request_id, admission_ns=admission):
        scheduler.add_request(request)
    state.admitted = True
    if state.prefix_cache:
        state.hash_blocks = (sum(map(len, request.group_block_hashes.values()))
                             if scheduler.kv_cache_manager.has_groups else len(request.block_hashes))
    return state


def step_result(batch, result, contexts):
    from . import pd_diag

    decode = []
    for item in batch.scheduled_requests:
        rid = item.request.request_id
        context = contexts.get(rid)
        if context is not None and getattr(context, "trace_request", None) is not None:
            context.trace_step = result.step_id
        if not item.is_prefill:
            decode.append(rid)
    if not decode or result.decode_forward_ns is None:
        return
    start, end = result.decode_forward_ns
    pd_diag.interval("forward", start, end_ns=end, step_id=result.step_id, phase="decode",
                     request_ids=decode, sampling_included=result.decode_sampling_fused)
    for rid, (start, end) in result.decode_sampling_ns.items():
        pd_diag.interval("sampling", start, end_ns=end, step_id=result.step_id, phase="decode", rid=rid)


def generated(request, count, step_id=None):
    """Observe output before FINAL_ONLY delivery suppresses intermediate tokens."""
    from . import pd_diag

    if not count or (request.tokens is not None and count <= request.tokens):
        return
    now = time.perf_counter_ns()
    pd_diag.interval("output_interval" if request.last else "first_output", request.last or request.start,
                     end_ns=now, rid=request.attempts[-1], output_tokens=count, step_id=step_id)
    request.tokens = count
    request.last = now


def output(value):
    request = _current.get()
    if request is None or not request.attempts or active.role != "single":
        return
    reason = getattr(value, "finish_reason", None)
    if reason in ("FINISHED_ABORTED", "abort", "cancelled"):
        request.status = "cancelled"
        return
    if reason in ("error", "FINISHED_ERROR"):
        fail()
    if not request.admitted:
        # Third-party cores can bypass ReplicaEngineCore and only return final results.
        request.prompt = request.prompt or getattr(value, "prompt_tokens", None)
        generated(request, getattr(value, "completion_tokens", None))


def offline(function=None, *, kind="offline"):
    def decorate(function):
        @wraps(function)
        async def wrapped(*args, **kwargs):
            if active is None or _current.get() is not None:
                return await function(*args, **kwargs)
            with lifecycle() as request:
                request.entry = kind
                return await function(*args, **kwargs)

        return wrapped

    return decorate(function) if function is not None else decorate


class RequestMiddleware:
    """Cover validation errors, admission retries and the entire streamed body."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in ("/v1/completions", "/v1/chat/completions"):
            return await self.app(scope, receive, send)

        with lifecycle() as request:
            complete = False

            async def observe(message):
                nonlocal complete
                if message["type"] == "http.response.start":
                    request.http = message["status"]
                    if request.http >= 400:
                        request.status = "cancelled" if request.http == 499 else "error"
                await send(message)
                if message["type"] == "http.response.body" and not message.get("more_body"):
                    complete = True

            await self.app(scope, receive, observe)
            if not complete:
                request.status = "cancelled"


class Recorder:
    def __init__(self, n, role, peers):
        from .trace_report import Window

        self.role = role
        self.build = build_identity()
        self.worker_link = None
        self.window = Window(n, role, self.build)
        self.path = Path("servingbench-traces") / f"{role}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.peers = peers
        self.pending = deque(maxlen=512)
        # A burst larger than the retention limit supersedes older terminals.
        self.finished = deque(maxlen=min(n, 2**63 - 1))
        self.losses = 0
        self.stopping = threading.Event()
        self.writer = threading.Thread(target=self.run, daemon=True, name="servingbench-writer")

    def start(self):
        _LOG.info("ServingBench snapshots in %s (build %s)", self.path, self.build["id"])
        for site in self.build["missing"]:
            _LOG.warning("ServingBench build lacks hook site %s", site)
        self.writer.start()
        for peer in self.peers:
            threading.Thread(
                target=self.poll, args=(peer,), daemon=True, name=f"servingbench-{peer.name}"
            ).start()

    def offer(self, payload, source="local"):
        if len(self.pending) == self.pending.maxlen:
            self.losses += 1
        self.pending.append((source, payload))

    def poll(self, peer):
        import httpx

        run, after = "", 0
        with httpx.Client(trust_env=False, timeout=1) as client:
            while not self.stopping.is_set():
                try:
                    with client.stream(
                        "GET",
                        peer.base_url + "/pd_diag/v1/lines",
                        params=dict(run=run, after=after, max_bytes=262144),
                    ) as response:
                        page = bytearray()
                        for chunk in response.iter_bytes(65536):
                            page.extend(chunk)
                            if len(page) > 524288:
                                raise ValueError("oversized diagnostic page")
                    if response.status_code == 409:
                        run, after = "", 0
                        self.losses += 1
                        self.stopping.wait(0.05)
                        continue
                    response.raise_for_status()
                    headers = response.headers
                    run = headers["X-PD-Run"]
                    self.losses += max(0, int(headers["X-PD-First-Seq"]) - after - 1)
                    for line in bytes(page).splitlines():
                        seq, kind, payload = line.split(b"\t", 2)
                        if kind == b"pypto" and int(seq) > after:
                            self.offer(payload, peer.name + "/" + run)
                        after = int(seq)
                    if after < int(headers["X-PD-Head-Seq"]) and page:
                        continue
                except (httpx.HTTPError, KeyError, ValueError):
                    self.stopping.wait(1)
                self.stopping.wait(0.25)

    def close(self):
        self.stopping.set()
        if self.writer.ident is not None:
            self.writer.join(timeout=2)
            if self.writer.is_alive():
                _LOG.warning("ServingBench final snapshot timed out")

    def run(self):
        dirty = True
        while True:
            final = self.stopping.wait(0.5)
            for _ in range(len(self.pending)):
                source, payload = self.pending.popleft()
                try:
                    dirty |= self.window.add(source, payload)
                except (TypeError, ValueError, KeyError, AttributeError, RecursionError):
                    self.losses += 1
            for _ in range(len(self.finished)):
                self.window.finish(self.finished.popleft())
                dirty = True
            if dirty:
                try:
                    self.window.write(self.path, self.losses)
                    dirty = False
                except Exception:
                    _LOG.exception("ServingBench snapshot failed")
            if final:
                return


if __name__ == "__main__":
    raise SystemExit(check(sys.argv[1:]))
