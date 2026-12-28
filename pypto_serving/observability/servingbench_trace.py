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
import logging
import os
from pathlib import Path
import threading
import time
import uuid

_LOG = logging.getLogger(__name__)
_current = ContextVar("servingbench_request", default=None)
active = None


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
        help="Write offline HTML and Perfetto snapshots for the last N requests (0 disables)",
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
    pd_diag.TRACE_ENABLED = role != "single"
    active = recorder
    try:
        recorder.start()
        yield
    finally:
        active = None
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
        self.status = "ok"
        self.http = None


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


def bind(rid):
    if active is not None and (request := _current.get()) is not None:
        if not isinstance(rid, str) or not 0 < len(rid) <= 128:
            return
        request.attempts.append(rid)
        request.count += 1


def fail():
    if active is not None and (request := _current.get()) is not None:
        request.status = "error"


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
    now = time.perf_counter_ns()
    previous = request.tokens
    request.tokens = getattr(value, "completion_tokens", None)
    request.prompt = getattr(value, "prompt_tokens", None)
    if request.tokens == previous and request.tokens:
        return
    if not request.tokens and getattr(value, "token_id", None) is None:
        return
    start = request.last or request.start
    active.offer(
        dict(
            version=2,
            span="output_interval" if request.last else "first_output",
            request_id=request.attempts[-1],
            role="single",
            status="ok",
            start_ns=start,
            duration_ns=now - start,
            wall_ns=time.time_ns(),
            emit_mono_ns=now,
        )
    )
    request.last = now


def offline(function):
    @wraps(function)
    async def wrapped(*args, **kwargs):
        if active is None or _current.get() is not None:
            return await function(*args, **kwargs)
        with lifecycle():
            return await function(*args, **kwargs)

    return wrapped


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
        self.window = Window(n, role)
        self.path = Path("servingbench-traces") / f"{role}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.peers = peers
        self.pending = deque(maxlen=512)
        # A burst larger than the retention limit supersedes older terminals.
        self.finished = deque(maxlen=min(n, 2**63 - 1))
        self.losses = 0
        self.stopping = threading.Event()
        self.writer = threading.Thread(target=self.run, daemon=True, name="servingbench-writer")

    def start(self):
        _LOG.info("ServingBench snapshots in %s", self.path)
        self.writer.start()
        for peer in self.peers:
            threading.Thread(
                target=self.poll, args=(peer,), daemon=True, name=f"servingbench-{peer.name}"
            ).start()

    def offer(self, payload, source="local"):
        if len(self.pending) == self.pending.maxlen:
            self.losses += 1
        self.pending.append((source, payload))

    def schedule(self, start, batch, step):
        now = time.perf_counter_ns()
        members = [item.request.request_id for item in batch.scheduled_requests]
        self.offer(
            dict(
                version=2,
                span="schedule",
                role="single",
                request_ids=members,
                step_id=step,
                start_ns=start,
                duration_ns=now - start,
                status="ok",
                emit_mono_ns=now,
                wall_ns=time.time_ns(),
            )
        )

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
