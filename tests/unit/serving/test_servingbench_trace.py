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
import multiprocessing
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pypto_serving.observability import pd_diag, pd_diag_transport as transport, servingbench_trace as trace
from pypto_serving.pd import shutdown
from tools import pd_diag_fetcher, pd_ingest

PROFILE = Path(__file__).resolve().parents[3] / "examples/pd/servingbench"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(transport, "_ring", transport.DiagnosticRing())
    monkeypatch.delenv("PYPTO_SERVING_PD_DIAG", raising=False)


def snapshot():
    (path,) = Path("servingbench-traces").iterdir()
    assert not list(path.glob("*.tmp"))
    html = (path / "index.html").read_text(encoding="utf8")
    raw = (path / "trace.json").read_text(encoding="utf8")
    assert "private-body" not in raw + html
    return json.loads(raw)["traceEvents"], html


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
    events, html = snapshot()
    a, b = [e["args"] for e in events if e["name"] == "request"]
    assert (a["attempts"], a["ttft_ms"], a["e2e_ms"]) == (2, 3, 7)
    assert b["status"] == "cancelled" and "evicted" not in html and "decode_ttft" in html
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
        assert "error" in snapshot()[1]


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
    events, _ = snapshot()
    (req,) = [event["args"] for event in events if event["name"] == "request"]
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
            events, _ = snapshot()
            (req,) = [e["args"] for e in events if e["name"] == "request"]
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
    events, _ = snapshot()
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
    events, _ = snapshot()
    (req,) = [event["args"] for event in events if event["name"] == "request"]
    assert req["output_tokens"] == 2 and req["status"] == "ok"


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
    assert "88 dropped" in snapshot()[1]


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
        path = trace.active.path / "index.html"
        while not path.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert "attempt 1 spans" in path.read_text(encoding="utf8")
        proc.start()
        transport.receive_worker_records(queue, proc)
        proc.join(10)
        assert proc.exitcode == 0
        deadline = time.monotonic() + 3
        while not transport._ring.head and time.monotonic() < deadline:
            time.sleep(0.05)
        assert transport._ring.head == 1
    events, html = snapshot()
    assert "attempt 1 spans" not in html
    (span,) = [event for event in events if event["name"] == "worker.forward"]
    assert span["args"]["pid"] == proc.pid and span["args"]["step_id"] == 5
