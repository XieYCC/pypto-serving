# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""ServingBench compatibility tests. External v4.2 is optional."""

import asyncio
from collections import Counter
from contextlib import ExitStack, contextmanager
import itertools
import multiprocessing
import json
import os
from pathlib import Path
from queue import Queue
import shutil
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pypto_serving.observability import pd_diag, pd_diag_transport as transport, servingbench_trace as trace
from pypto_serving.pd import shutdown
from pypto_serving.serving.engine.async_engine import (
    AsyncLLMEngine,
    EngineConfig,
    ReplicaEngineCore,
    TokenOutput,
)
from pypto_serving.serving.server.ipc import (
    ReleaseResult,
    ShutdownCommand,
    StepResult,
    decode_command,
    encode_result,
)
from pypto_serving.config.parallel import ParallelConfig
from pypto_serving.config.types import GenerateConfig, RuntimeConfig
from tools import pd_diag_fetcher, pd_ingest

PROFILE = Path(__file__).resolve().parents[3] / "examples/pd/servingbench"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(transport, "_ring", transport.DiagnosticRing())
    monkeypatch.delenv("PYPTO_SERVING_PD_DIAG", raising=False)


def snapshot():
    (path,) = Path("servingbench-traces").iterdir()
    assert [entry.name for entry in path.iterdir()] == ["trace.json"]
    raw = (path / "trace.json").read_text(encoding="utf8")
    assert "private-body" not in raw
    return json.loads(raw)["traceEvents"]


def request_args(events):
    return [event["args"] for event in events if event["name"] == "request"]


def test_cli():
    from pypto_serving.cli import main
    from pypto_serving.router import app

    for parser, required in [(main.build_parser(), "--model"), (app.build_parser(), "--replicas")]:
        assert parser.parse_args([required, "x"]).servingbench_trace == 0
        for n in [0, 5]:
            assert parser.parse_args([required, "x", "--servingbench-trace", str(n)]).servingbench_trace == n
        with pytest.raises(SystemExit):
            parser.parse_args([required, "x", "--servingbench-trace", "-1"])


@pytest.mark.parametrize("n", [0, 1])
def test_original_read_and_retention(n, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    ring = transport._ring
    ring.capacity = 6
    with trace.session(n, "prefill"):
        app = FastAPI()
        transport.install_routes(app)
        for payload in [b"aaa", b"bbb", b"ccc"]:
            ring.append(payload)
        with TestClient(app) as client:
            url = "/pd_diag/v1/lines"
            assert client.get(url, params={"run": "old"}).status_code == 409
            assert client.get(url, params={"after": -1}).status_code == 422
            first = client.get(url, params={"max_bytes": 1})
            assert first.content == b"2\tpypto\tbbb\n"
            assert first.headers["X-PD-Run"] == ring.run
            for name, value in [("First-Seq", 2), ("Head-Seq", 3), ("Last-Seq", 2), ("Overwritten", 1)]:
                assert first.headers["X-PD-" + name] == str(value)
            assert client.get(url, params={"run": ring.run, "after": 2}).content == b"3\tpypto\tccc\n"
            assert client.get(url).content == first.content + b"3\tpypto\tccc\n"
    assert Path("servingbench-traces").exists() == bool(n)


def test_late_steps_retries_and_terminal_order():
    with trace.session(2, "router"):
        with trace.lifecycle():
            trace.bind("evicted")
        with trace.lifecycle():
            trace.bind("first")
            trace.bind("last")
        with pytest.raises(asyncio.CancelledError), trace.lifecycle():
            trace.bind("cancel")
            raise asyncio.CancelledError
        for name, extra in [
            ("forward", dict(request_id="first")),
            ("worker.forward", dict(request_ids=["last", "evicted"], step_id=7)),
            ("schedule", dict(request_ids=["last"], step_id=7, request_steps={"last": 3})),
            ("pd_proxy_request", dict(request_id="last", ttft_ms=3, e2e_ms=7)),
        ]:
            pd_diag._emit(dict(span=name, status="ok", duration_ns=2000, prompt="private-body", **extra))
    events = snapshot()
    a, b = request_args(events)
    assert (a["attempts"], a["ttft_ms"], a["e2e_ms"]) == (2, 3, 7)
    assert b["status"] == "cancelled" and "evicted" not in json.dumps(events)
    assert a["missing"] == "prefill_ttft, decode_ttft, tpot_ms"
    assert next(e for e in events if e["name"] == "worker.forward")["args"]["request_step"] == 3


@pytest.mark.parametrize("exit_code", [0, 1])
def test_pd_shutdown(monkeypatch, exit_code):
    monkeypatch.setattr(shutdown, "_kill_workers", Mock(side_effect=RuntimeError if exit_code else None))
    monkeypatch.setattr(shutdown, "os", SimpleNamespace(_exit=Mock()))
    with trace.session(1, "decode"):
        with trace.lifecycle():
            trace.bind("failed")
            trace.fail()
        shutdown._exit_node(
            SimpleNamespace(service=SimpleNamespace(), core=SimpleNamespace(_cache_tiering=None))
        )
        shutdown.os._exit.assert_called_once_with(exit_code)
        (request,) = request_args(snapshot())
        assert request["status"] == "error"


def test_single_request_lifecycle():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    with trace.session(1, "single"):
        app = FastAPI()
        transport.install_routes(app)

        @app.post("/v1/completions")
        async def complete():
            trace.bind("single")
            for i in (1, 2):
                trace.output(SimpleNamespace(text="private-body", completion_tokens=i, prompt_tokens=10))
            return {}

        with TestClient(app) as client:
            assert client.get("/pd_diag/v1/lines").status_code == 404
            assert client.post("/v1/completions").status_code == 200
    (req,) = request_args(snapshot())
    assert req["output_tokens"] == 2 and req["ttft_ms"] >= 0 and req["tpot_ms"] >= 0


def serve_peer(sock, role, stop):
    """A separate process with its own real ring, run, clock and HTTP route."""
    from fastapi import FastAPI
    import uvicorn

    app = FastAPI()
    transport.install_routes(app)
    for name in (role + "_ttft", "http_complete"):
        pd_diag._emit(dict(span=name, role=role, request_id="a", status="ok", duration_ns=5000000))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))

    def wait():
        stop.wait(30)
        server.should_exit = True

    threading.Thread(target=wait, daemon=True).start()
    server.run(sockets=[sock])


@contextmanager
def endpoint(role):
    from fastapi import FastAPI
    import uvicorn
    import httpx

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        if role == "router":
            app = FastAPI()
            transport.install_routes(app)
            server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
            worker = threading.Thread(target=server.run, kwargs=dict(sockets=[sock]), daemon=True)
        else:
            ctx = multiprocessing.get_context("spawn")
            stop = ctx.Event()
            worker = ctx.Process(target=serve_peer, args=(sock, role, stop), daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 10
            with httpx.Client(trust_env=False) as client:
                while True:
                    try:
                        client.get(url + "/pd_diag/v1/lines").raise_for_status()
                        break
                    except httpx.ConnectError:
                        if not worker.is_alive() or time.monotonic() > deadline:
                            raise
                        time.sleep(0.05)
            yield url
        finally:
            if role == "router":
                server.should_exit = True
            else:
                stop.set()
            worker.join(5)
            assert not worker.is_alive()


@pytest.mark.skipif(not os.getenv("SERVINGBENCH_ROOT"), reason="needs ServingBench v4.2")
@pytest.mark.parametrize("n", [0, 1])
def test_upstream_fetcher_http_to_ingest(n, monkeypatch, tmp_path):
    """Actual HTTP on both sides. Stub only Windows flock and the ClickHouse client."""
    root = Path(os.environ["SERVINGBENCH_ROOT"])
    monkeypatch.syspath_prepend(str(root / "panel2-v4/v4.2/pd-diag-fetcher"))
    if os.name == "nt":
        monkeypatch.setitem(sys.modules, "fcntl", SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=Mock()))
    import pd_fetcher

    monkeypatch.setenv("PYPTO_SERVING_PD_DIAG", "1")
    with ExitStack() as stack:
        config = json.loads((PROFILE / "fetcher.json").read_text())
        peers = []
        for instance, role in zip(config["instances"], ("prefill", "decode", "router")):
            instance["url"] = stack.enter_context(endpoint(role))
            if role != "router":
                peers.append(SimpleNamespace(name=instance["name"], base_url=instance["url"]))
        config["fetch_max_bytes"] = 1
        (tmp_path / "fetcher.json").write_text(json.dumps(config))
        shutil.copy(PROFILE / "segments.json", tmp_path)
        fetcher = pd_fetcher.Fetcher(str(tmp_path / "fetcher.json"))
        pd_diag_fetcher.adapt(fetcher.col)
        with trace.session(n, "router", peers):
            with trace.lifecycle():
                trace.bind("a")
                pd_diag._emit(
                    dict(
                        span="request_summary",
                        role="router",
                        request_id="a",
                        status="ok",
                        prompt_tokens=10,
                        output_tokens=5,
                    )
                )
                pd_diag._emit(
                    dict(
                        event="pd_proxy_request",
                        span="pd_proxy_request",
                        role="router",
                        request_id="a",
                        status="ok",
                        http_status=200,
                        ttft_ms=6,
                        e2e_ms=9,
                    )
                )
            for source in fetcher.sources.values():
                source.run = "previous"
                for _ in range(5):
                    if not fetcher.fetch_one(source):
                        break
                assert source.after == 2 and source.c["run_changes"] == 1
            assert fetcher.inbox.qsize() == 6
            now = time.monotonic()
            while not fetcher.inbox.empty():
                src, lines = fetcher.inbox.get()
                for seq, role, line in lines:
                    fetcher.col.feed(src.name, src.side, role, seq, line, now)
            fetcher.col.tick(now + 60)
            fetcher.spool.sync()
            assert len(transport._ring.records) == 2
            if n:
                deadline = time.monotonic() + 5
                while trace.active.window.size < 6 and time.monotonic() < deadline:
                    time.sleep(0.05)
        if n:
            (req,) = request_args(snapshot())
            assert req["prefill_ttft"] == req["decode_ttft"] == 5
            assert req["ttft_ms"] == 6 and req["e2e_ms"] == 9
        else:
            assert not Path("servingbench-traces").exists()
    with pd_fetcher.Server(("127.0.0.1", 0), pd_fetcher.Handler) as api:
        api.fetcher = fetcher
        thread = threading.Thread(target=api.serve_forever, daemon=True)
        thread.start()
        try:
            ingest = pd_ingest.Ingest.__new__(pd_ingest.Ingest)
            ingest.base = f"http://127.0.0.1:{api.server_port}"
            ingest.max_bytes = 4194304
            ingest.db, ingest.cluster = "pypto_pd", config["cluster"]
            ingest.ch = Mock()
            ingest.ch.scalar.return_value = "0"
            ingest.m, ingest.fail_logged, ingest.lock = Counter(), {}, threading.Lock()
            ingest.m["last_doc_ts"] = None
            ingest.round()
            call = ingest.ch.query.call_args
            assert "pypto_pd.request_doc" in call.args[0]
            doc = json.loads(call.kwargs["data"].splitlines()[-1])
            assert doc["request_id"] == "a" and doc["latency_ms"]["p_total"] == 5
            assert doc["latency_ms"]["ttft"] == 6 and doc["latency_ms"]["e2e"] == 9
            assert len(doc["pypto_spans"]) == 5
            assert doc["latency_ms"]["d_total"] == 5 and doc["tokens"]["prompt"] == 10
        finally:
            api.shutdown()
            thread.join(5)
            fetcher.lock_fh.close()
            if fetcher.summary.fh:
                fetcher.summary.fh.close()
            if fetcher.spool.fh:
                fetcher.spool.fh.close()


def test_real_router_retries_share_one_terminal():
    import httpx
    from tests.unit.pd.test_coordination import Peers, config, DECODE_RESERVATION

    async def run():
        cfg = config()
        cfg.pd_options["reservation_retry_position"] = 1
        peers = Peers(cfg)
        peers.errors = {
            name: httpx.Response(503, json={"code": "capacity_exhausted", "stage": DECODE_RESERVATION})
            for name in peers.nodes
        }
        router = peers.router(cfg)
        async with router.app.router.lifespan_context(router.app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=router.app), base_url="http://local"
            ) as client:
                task = asyncio.create_task(client.post("/v1/completions", json={"prompt": "private-body"}))
                queue = router.proxy.reservations
                while not queue.pending and not task.done():
                    await asyncio.sleep(0)
                peers.errors.clear()
                queue.released()
                assert (await task).status_code == 200
                assert len(peers.requests) == 4

    with trace.session(2, "router"):
        asyncio.run(asyncio.wait_for(run(), 5))
    events = snapshot()
    (req,) = [event["args"] for event in events if event["name"] == "request"]
    assert req["attempts"] == 2 and req["status"] == "ok"
    assert any(event["name"] == "pd_proxy_request" for event in events)


def test_single_offline_engine():
    from tests.unit.serving.engine.test_async_engine_replicas import _ResultCore, _Tokenizer
    from pypto_serving.serving.engine.async_engine import AsyncLLMEngine, EngineConfig
    from pypto_serving.config.parallel import ParallelConfig
    from pypto_serving.config.types import GenerateConfig

    with trace.session(1, "single"):
        engine = AsyncLLMEngine(
            EngineConfig(
                model_id="model", model_dir="/tmp/model", parallel_config=ParallelConfig(devices=(0,))
            ),
            tokenizer=_Tokenizer(),
            core_factory=_ResultCore,
        )
        results = asyncio.run(
            engine.generate_batch(["private-body", "second"], GenerateConfig(max_new_tokens=2, stream=False))
        )
        assert len(results) == 2
    events = snapshot()
    (req,) = request_args(events)
    assert req["output_tokens"] == 2 and req["status"] == "ok"
    assert req["entry"] == "offline.batch" and "tokenizer=measured" in req["stages"]
    assert "add_request=missing" in req["stages"] and "add_request" in req["uncollected"]


class TimingEndpoint:
    """In-process stand-in for the worker process and its IPC endpoint.

    With ``timing`` it reports the same fields and spans as the real worker.
    """

    pid = 4_000_000_000

    def __init__(self, delay, timing):
        self.alive = True
        self.timing = timing
        self.delay = delay
        self.responses = Queue()
        self.active = {}

    def put(self, payload):
        command = decode_command(payload)
        if isinstance(command, ShutdownCommand):
            self.alive = False
            return
        for request_id in command.finished_request_ids:
            self.active.pop(request_id, None)
        if command.finished_request_ids:
            self.responses.put(encode_result(ReleaseResult(command.finished_request_ids, command.step_id)))
        for request in command.new_requests:
            self.active[request.request_id] = None
        started = time.perf_counter_ns()
        if self.delay:
            time.sleep(self.delay)
        tokens = {}
        for prefill in command.prefill_requests:
            row = int(prefill.request_id.rsplit("-", 1)[-1])
            tokens[prefill.request_id] = [10 + row * 128]
        for decode in command.decode_requests:
            tokens[decode.request_id] = [decode.last_token + 1]
        ended = time.perf_counter_ns()
        for request_id, (token,) in tokens.items():
            self.active[request_id] = token
        timing = {}
        if self.timing:
            members = sorted(tokens)
            common = dict(status="ok", step_id=command.step_id, pid=self.pid)
            if command.prefill_requests:
                pd_diag._emit(dict(common, span="forward", request_ids=members, start_ns=started, end_ns=ended,
                                   duration_ns=ended - started, scope="executor_wall", sampling_included=False))
                for request_id in members:
                    pd_diag._emit(dict(common, span="sampling", request_id=request_id, start_ns=ended,
                                       end_ns=ended + 1000, duration_ns=1000))
            else:
                timing = dict(decode_forward_ns=(started, ended), decode_sampling_fused=False,
                              decode_sampling_ns={rid: (ended, ended + 1000) for rid in members})
            timing["worker_interval_ns"] = (started, ended)
        self.responses.put(encode_result(StepResult(tokens, step_id=command.step_id, **timing)))

    def join(self, timeout):
        assert not self.alive

    def is_alive(self):
        return self.alive


def offline_engine(*, prefix_cache=True, prompt_tokens=300, delay=0.0, worker_timing=True):
    endpoints = []

    def worker_factory(_):
        endpoint = TimingEndpoint(delay, worker_timing)
        endpoints.append(endpoint)
        return endpoint, endpoint, endpoint.responses, None, SimpleNamespace(wait=lambda timeout: True), [128]

    def core_factory(**kwargs):
        return ReplicaEngineCore(**kwargs, worker_factory=worker_factory)

    tokenizer = SimpleNamespace(
        eos_token_id=None,
        bos_token_id=None,
        encode=lambda text: list(range(1, prompt_tokens + 1)),
        decode=lambda ids, **_: " ".join(map(str, ids)),
    )
    engine = AsyncLLMEngine(
        config=EngineConfig(
            model_id="trace",
            model_dir="unused",
            parallel_config=ParallelConfig(devices=(0,)),
            executor_cls="PyptoQwen14BExecutor",
            runtime_config=RuntimeConfig(page_size=128, max_seq_len=2048),
            enable_prefix_cache=prefix_cache,
            async_scheduling=False,
        ),
        tokenizer=tokenizer,
        core_factory=core_factory,
    )
    return engine


def run_offline(prompts, tokens=4, **options):
    engine = offline_engine(**options)

    async def generate():
        await engine.start()
        try:
            results = await engine.generate_batch(
                prompts, GenerateConfig(max_new_tokens=tokens, stream=False)
            )
            return [len(result.token_ids) for result in results]
        finally:
            await engine.stop()

    return asyncio.run(asyncio.wait_for(generate(), 30))


def terminal(events):
    return {event["args"]["request_id"]: event["args"] for event in events if event["name"] == "request"}


def slices(events, name):
    return sorted((event for event in events if event.get("name") == name), key=lambda event: event["ts"])


def assert_parts_add_up(args, phase):
    total = args[phase + "_total_ms"]
    parts = sum(args[f"{phase}_{kind}_ms"] for kind in ("local", "shared", "residual"))
    assert abs(total - parts) < 1e-6, (phase, total, parts)


def test_offline_breakdown_covers_every_stage_through_the_real_core():
    with trace.session(8, "single"):
        assert run_offline(["private-body-1", "private-body-2", "private-body-3"]) == [4, 4, 4]
        trace.flush()
    events = snapshot()
    rows = terminal(events)
    assert len(rows) == 3
    for request_id, args in rows.items():
        assert args["missing"] == "" and args["uncollected"] == "", request_id
        assert "tokenizer=measured" in args["stages"]
        for shared in ("schedule", "dispatch", "forward"):
            assert f"{shared}=shared" in args["stages"]
        for measured in ("req_resolve", "add_request", "queue_time", "sampling", "detokenizer"):
            assert f"{measured}=measured" in args["stages"]
        for nested in ("hash", "lookup", "alloc"):
            assert f"{nested}=nested" in args["stages"]
        assert "chat_template=not executed" in args["stages"]
        assert_parts_add_up(args, "ttft")
        assert_parts_add_up(args, "e2e")
        assert args["hash_ms"] >= sum(
            event["dur"] for event in slices(events, "schedule.hash")
            if event["args"]["request_id"] == request_id
        ) / 1000
    queue = {
        request_id: sum(event["dur"] for event in slices(events, "schedule.queue_time")
                        if event["args"]["request_id"] == request_id)
        for request_id in rows
    }
    assert all(queue.values()) and queue["serving-req-1"] > queue["serving-req-3"]
    residuals = [event for event in slices(events, "residual") if event["args"]["uncollected"]]
    assert not residuals
    assert not {(e["args"]["after"], e["args"]["before"]) for e in slices(events, "residual")} & {
        ("add_request", "schedule")
    }
    assert {event["args"]["batch_size"] for event in slices(events, "forward")} == {3}
    assert {event["args"]["stage"] for event in slices(events, "schedule.queue_time")} == {"queue_time"}
    names = [event["args"]["name"] for event in events if event.get("name") == "thread_name"]
    assert any("tokenizer" in name for name in names) and any("residual" in name for name in names)
    assert any("queue_time [schedule.queue_time]" in name for name in names)
    for track in ("schedule", "forward", "dispatch [schedule.dispatch]", "hash [schedule.hash]",
                  "lookup [schedule.lookup]", "alloc [schedule.alloc]"):
        assert any(name.endswith(" " + track) for name in names), track
    assert not slices(events, "chat_template")


def test_uncollected_stages_are_named_and_never_zero_filled(monkeypatch):
    monkeypatch.setattr(trace, "tokenize", lambda rid, encode, prompt: encode(prompt))
    with trace.session(4, "single"):
        assert run_offline(["private-body"], worker_timing=False) == [4]
        trace.flush()
    events = snapshot()
    (args,) = terminal(events).values()
    assert "tokenizer=missing" in args["stages"]
    assert "forward=missing" in args["stages"] and "dispatch=missing" in args["stages"]
    assert args["uncollected"] == "req_resolve, tokenizer, dispatch, forward, sampling"
    assert not slices(events, "tokenizer") and not any(
        f"{stage}_ms" in args for stage in ("req_resolve", "tokenizer", "dispatch", "forward", "sampling")
    )
    marked = [event for event in slices(events, "residual") if "tokenizer" in event["args"]["uncollected"]]
    assert marked and marked[0]["args"]["before"] == "add_request"
    assert_parts_add_up(args, "ttft")


@pytest.mark.parametrize(
    ("prefix_cache", "prompt_tokens", "state", "span", "note", "lookup"),
    [
        (False, 300, "hash=not executed", None, "hash (prefix cache disabled)", "lookup=not executed"),
        (True, 2, "hash=nested", "hash.check", "no full cacheable block", "lookup=not executed"),
        (True, 300, "hash=nested", "hash", None, "lookup=nested"),
    ],
)
def test_hash_state_follows_the_request_path(prefix_cache, prompt_tokens, state, span, note, lookup):
    with trace.session(1, "single"):
        assert run_offline(["private-body"], prefix_cache=prefix_cache, prompt_tokens=prompt_tokens) == [4]
        trace.flush()
    events = snapshot()
    (args,) = terminal(events).values()
    assert state in args["stages"] and lookup in args["stages"] and args["uncollected"] == ""
    assert bool(slices(events, span)) is (span is not None)
    if note:
        assert note in args["skipped"]
    assert ("hash (" in args["skipped"]) is (prefix_cache is False)
    assert ("lookup (prefix cache disabled)" in args["skipped"]) is (prefix_cache is False)


def test_span_order_survives_wall_clock_jitter(monkeypatch):
    real = transport.time.time_ns
    ticks = itertools.count()

    def jittered():
        return real() + next(ticks) % 7 * 150_000

    monkeypatch.setattr(transport.time, "time_ns", jittered)
    with trace.session(1, "single"):
        with trace.lifecycle() as request:
            trace.bind("jitter")
            base = request.start
            for index, name in enumerate(("req_resolve", "tokenizer", "add_request", "schedule.queue_time")):
                pd_diag.interval(name, base + index * 200_000, end_ns=base + index * 200_000 + 100_000, rid="jitter")
            time.sleep(0.02)
    events = snapshot()
    (request,) = [event for event in events if event["name"] == "request"]
    ordered = sorted(
        (event for event in events if event.get("ph") == "X" and event is not request),
        key=lambda event: event["ts"],
    )
    spans = [event for event in ordered if event["name"] != "residual"][:4]
    assert [event["name"] for event in spans] == [
        "req_resolve", "tokenizer", "add_request", "schedule.queue_time"
    ]
    for index, event in enumerate(spans):
        assert abs(event["ts"] - request["ts"] - index * 200) < 1, (index, event["ts"] - request["ts"])
    gaps = [event for event in ordered if event["name"] == "residual" and event["dur"] < 1000]
    assert len(gaps) == 3 and all(abs(event["dur"] - 100) < 1 for event in gaps)


def test_build_identity_reports_absent_hook_sites(tmp_path, capsys):
    assert trace.check(["--check", str(tmp_path)]) == 1
    empty = json.loads(capsys.readouterr().out)
    assert not empty["ok"] and len(empty["missing"]) == len(empty["modules"])
    root = tmp_path / "package"
    for name in empty["modules"]:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(Path(trace.__file__).resolve().parents[1] / name, root / name)
    engine = root / "serving/engine/async_engine.py"
    engine.write_text(
        engine.read_text(encoding="utf8").replace("servingbench_trace.tokenize(", "tokenize("), encoding="utf8"
    )
    partial = trace.build_identity(root)
    assert partial["missing"] == ["serving/engine/async_engine.py: servingbench_trace.tokenize("]
    checkout = tmp_path / "checkout"
    for name in empty["modules"]:
        source = Path(trace.__file__).resolve().parents[1] / name
        (checkout / name).parent.mkdir(parents=True, exist_ok=True)
        (checkout / name).write_bytes(source.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert trace.build_identity(checkout)["id"] == trace.build_identity()["id"]
    with trace.session(1, "single"):
        with trace.lifecycle():
            trace.bind("identity")
    data = json.loads(next(Path("servingbench-traces").iterdir()).joinpath("trace.json").read_text(encoding="utf8"))
    assert data["build"]["missing"] == [] and data["build"]["id"] == trace.build_identity()["id"]
    cli = subprocess.run(
        [sys.executable, "-m", "pypto_serving.observability.servingbench_trace", "--check"],
        cwd=Path(trace.__file__).resolve().parents[2], capture_output=True, text=True,
    )
    assert cli.returncode == 0 and json.loads(cli.stdout)["id"] == data["build"]["id"]


class _TracingEngine:
    tokenizer = SimpleNamespace(
        encode=lambda text: [1],
        apply_chat_template=lambda messages, **kwargs: " ".join(message["content"] for message in messages),
    )

    async def add_request(self, request_id, prompt, config, **kwargs):
        trace.bind(request_id)
        for token in (1, 2):
            output = TokenOutput(token_id=token, text="private-body", prompt_tokens=1, completion_tokens=token)
            trace.output(output)
            yield output
        trace.output(TokenOutput(finished=True, finish_reason="FINISHED_LENGTH", prompt_tokens=1, completion_tokens=2))


@pytest.mark.parametrize(
    ("path", "payload", "entry", "state"),
    [
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "private-body"}]}, "http.chat", "nested"),
        ("/v1/completions", {"prompt": "private-body"}, "http.completions", "not executed"),
    ],
)
def test_http_entries_name_their_path_and_measure_the_chat_template(path, payload, entry, state):
    from fastapi.testclient import TestClient
    from pypto_serving.config.types import GenerateConfig
    from pypto_serving.serving.server.server import ServingServer

    with trace.session(4, "single"):
        server = ServingServer(async_engine=_TracingEngine(), model_id="model", generate_config=GenerateConfig())
        with TestClient(server.app) as client:
            assert client.post(path, json=dict(payload, max_tokens=2)).status_code == 200
    events = snapshot()
    (request_id, args), = terminal(events).items()
    assert args["entry"] == entry and f"chat_template={state}" in args["stages"]
    templates = slices(events, "chat_template")
    assert bool(templates) is (state == "nested")
    assert all(event["args"]["request_id"] == request_id for event in templates)


def test_writer_backpressure_does_not_consume_legacy_records(monkeypatch):
    from pypto_serving.observability.trace_report import Window

    entered, release = threading.Event(), threading.Event()
    original = Window.write

    def slow(self, *args):
        entered.set()
        release.wait(5)
        return original(self, *args)

    monkeypatch.setattr(Window, "write", slow)
    with trace.session(1, "prefill"):
        assert entered.wait(2)
        try:
            with trace.lifecycle():
                trace.bind("busy")
                for _ in range(600):
                    pd_diag._emit(dict(span="forward", request_id="busy", status="ok", duration_ns=1))
            assert len(trace.active.pending) == 512
            assert len(transport._ring.records) == 600
        finally:
            release.set()
    raw = next(Path("servingbench-traces").iterdir()).joinpath("trace.json").read_text(encoding="utf8")
    assert json.loads(raw)["dropped"] == 88


def emit_worker(queue):
    transport.set_worker_queue(queue)
    pd_diag.interval("worker.forward", pd_diag.now_ns(), request_ids=["late"], step_id=5)


def test_late_spawned_worker_updates_existing_snapshot():
    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue(maxsize=2)
    proc = ctx.Process(target=emit_worker, args=(queue,))
    with trace.session(1, "prefill"):
        with trace.lifecycle():
            trace.bind("late")
        deadline = time.monotonic() + 3
        path = trace.active.path / "trace.json"
        first = []
        while time.monotonic() < deadline:
            if path.exists():
                first = request_args(json.loads(path.read_text(encoding="utf8"))["traceEvents"])
                if any("attempt 1 spans" in request["missing"] for request in first):
                    break
            time.sleep(0.05)
        assert any("attempt 1 spans" in request["missing"] for request in first)
        proc.start()
        transport.receive_worker_records(queue, proc)
        proc.join(10)
        assert proc.exitcode == 0
        deadline = time.monotonic() + 3
        while not transport._ring.head and time.monotonic() < deadline:
            time.sleep(0.05)
        assert transport._ring.head == 1
    events = snapshot()
    (request,) = request_args(events)
    assert "attempt 1 spans" not in request["missing"]
    (span,) = [event for event in events if event["name"] == "worker.forward"]
    assert span["args"]["pid"] == proc.pid and span["args"]["step_id"] == 5
