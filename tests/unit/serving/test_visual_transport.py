# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from types import SimpleNamespace

import pytest
import torch

from pypto_serving.serving.server.ipc import NewRequestData, PrefillRequest, StepCommand, encode_command, decode_command
from pypto_serving.serving.server.serving_worker import WorkerProcess
from pypto_serving.serving.utils.visual import VisualSpan
from pypto_serving.serving.utils.visual_wire import VisualPayload, encode_visual_spans, decode_visual_spans


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_feature_payload_roundtrip_preserves_values(dtype):
    features = torch.tensor([[1., -2.], [3., 4.]], dtype=dtype)
    payloads = encode_visual_spans([VisualSpan(1, 99, features)])
    request = NewRequestData("r", [], 0., 1., None, num_prompt_tokens=4, visual_payloads=payloads)
    command = StepCommand([request], [], [], [], step_id=1)
    decoded = decode_command(encode_command(command))
    spans = decode_visual_spans(decoded.new_requests[0].visual_payloads)
    assert spans[0].start == 1
    assert spans[0].token_id == 99
    assert spans[0].features.dtype == dtype
    assert torch.equal(spans[0].features, features)


@pytest.mark.parametrize("rows,width,data", [(2, 2, b"a"), (0, 2, b""), (1, -1, b"")])
def test_invalid_wire_shape_fails_before_tensor_use(rows, width, data):
    with pytest.raises(ValueError):
        decode_visual_spans([VisualPayload(0, 99, rows, width, "float32", data)])


def test_worker_packs_image_chunk_from_received_payload():
    features = torch.tensor([[10., 11.], [20., 21.]])
    request = NewRequestData("r", [], 0., 1., None, num_prompt_tokens=4,
                             visual_payloads=encode_visual_spans([VisualSpan(1, 99, features)]))
    worker = WorkerProcess.__new__(WorkerProcess)
    command = StepCommand([request], [], [], [], step_id=1)
    worker._req_cache = {"r": decode_command(encode_command(command)).new_requests[0]}
    worker.executor = SimpleNamespace(
        supports_device_embedding=False, supports_visual_prefill=True,
        lookup_embeddings=lambda model, ids: ids.float().unsqueeze(1).repeat(1, 2),
    )
    batch = worker._make_prefill_batch(
        [PrefillRequest("r", [99, 2], 2, [0])], SimpleNamespace(runtime=SimpleNamespace(device="cpu")),
    )
    assert torch.equal(batch.input_embeddings, torch.tensor([[20., 21.], [2., 2.]]))
    assert batch.token_ids.tolist() == [99, 2]


def test_worker_rejects_executor_that_would_ignore_images():
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._req_cache = {"r": NewRequestData("r", [], 0., 1., None, num_prompt_tokens=1,
        visual_payloads=encode_visual_spans([VisualSpan(0, 99, torch.ones(1, 2))]))}
    worker.executor = SimpleNamespace(supports_device_embedding=True)
    with pytest.raises(ValueError, match="aligned visual prefill"):
        worker._make_prefill_batch([PrefillRequest("r", [99], 0, [0])],
                                  SimpleNamespace(runtime=SimpleNamespace(device="cpu")))


def test_a3_prefill_stages_external_embeddings_not_placeholder_lookup():
    from tests.unit.model.deepseek_v41_a3.test_a3_runner import _make_lightweight_prefill_runner, _replay_batch

    runner = _make_lightweight_prefill_runner(has_draft_cache=False)
    batch = _replay_batch([(0, 2, 2)])
    batch.input_embeddings = torch.full((2, 5120), 7., dtype=torch.bfloat16)
    runner.prepare_prefill(batch, buffer_slot=0)
    assert torch.equal(runner._prefill_host_slots[0]["embedding"][0, :2], batch.input_embeddings)
    assert runner._prefill_host_slots[0]["embedding_ids"][0, :2].tolist() == [0, 1]


def test_a3_visual_executor_selects_host_embeddings():
    from pypto_serving.model.deepseek_v41_a3.npu_executor import DeepSeekV41A3PyptoExecutor

    executor = DeepSeekV41A3PyptoExecutor(visual_prefill=True)
    assert not executor.supports_visual_prefill
    assert not executor.supports_device_embedding


def test_a3_visual_executor_rejects_speculation():
    from pypto_serving.model.deepseek_v41_a3.npu_executor import DeepSeekV41A3PyptoExecutor

    with pytest.raises(ValueError):
        DeepSeekV41A3PyptoExecutor(visual_prefill=True, num_speculative_tokens=5)


def test_visual_cache_admission_rejects_text_cache():
    from pypto_serving.serving.sched.scheduler import Scheduler, Request

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.config = SimpleNamespace(max_seq_len=32, enable_prefix_cache=True)
    request = Request("r", [99], 1, visual_payloads=encode_visual_spans([VisualSpan(0, 99, torch.ones(1, 2))]))
    with pytest.raises(ValueError, match="prefix caching"):
        scheduler.add_request(request)


def test_chat_image_blocks_require_opt_in_and_keep_validation():
    from pypto_serving.serving.server.server import ChatCompletionRequest, ServingServer

    request = ChatCompletionRequest(messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
    ]}])
    with pytest.raises(ValueError):
        ServingServer._validate_chat_request(request)
    ServingServer._validate_chat_request(request, allow_images=True)


def test_engine_preserves_processor_tokens_and_payload_without_retokenizing():
    import asyncio
    from pypto_serving.serving.engine.async_engine import AsyncLLMEngine
    from pypto_serving.serving.utils.visual_wire import PreparedVisualPrompt

    seen = {}

    class Core:
        async def add_request(self, request_id, prompt, config, **kwargs):
            seen.update(kwargs)
            kwargs["on_queued"]()
            yield SimpleNamespace(finished=True, finish_reason="stop", completion_tokens=1)

    engine = AsyncLLMEngine.__new__(AsyncLLMEngine)
    engine._select_replica = lambda: 0
    engine._route_extra_load = [0]
    engine._request_to_replica = {}
    engine._core_records_metrics = [True]
    engine._cores = [Core()]
    engine.metrics = SimpleNamespace(start_request=lambda *args, **kwargs: None)
    payloads = encode_visual_spans([VisualSpan(0, 99, torch.ones(1, 2))])

    async def run():
        return [output async for output in engine.add_request(
            "r", PreparedVisualPrompt((99, 2), payloads), SimpleNamespace(max_new_tokens=1),
        )]

    assert len(asyncio.run(run())) == 1
    assert seen["prompt_token_ids"] == [99, 2]
    assert seen["visual_payloads"] == payloads
    assert engine._request_to_replica == {}


def test_inline_image_decoder_preserves_rgb_pixels():
    import base64
    from io import BytesIO
    from PIL import Image
    from pypto_serving.serving.utils.image_input import decode_image_data_url

    stream = BytesIO()
    Image.new("RGB", (2, 3), (17, 23, 31)).save(stream, format="PNG")
    image = decode_image_data_url("data:image/png;base64," + base64.b64encode(stream.getvalue()).decode())
    assert image.size == (2, 3)
    assert image.getpixel((0, 0)) == (17, 23, 31)


@pytest.mark.parametrize("url", ["http://127.0.0.1/a.png", "file:///etc/passwd", "data:image/png;base64,!", "data:image/png;base64,AA=="])
def test_inline_image_decoder_rejects_unsafe_or_invalid_input(url):
    from pypto_serving.serving.utils.image_input import decode_image_data_url

    with pytest.raises(ValueError):
        decode_image_data_url(url)


@pytest.mark.parametrize("stream", [False, True])
def test_http_image_request_reaches_engine_with_prepared_features(stream):
    from fastapi.testclient import TestClient
    from pypto_serving.config.types import GenerateConfig
    from pypto_serving.serving.engine.async_engine import TokenOutput
    from pypto_serving.serving.server.server import ServingServer
    from pypto_serving.serving.utils.visual_wire import PreparedVisualPrompt

    seen = []
    payloads = encode_visual_spans([VisualSpan(0, 99, torch.ones(1, 2))])

    class Engine:
        tokenizer = SimpleNamespace(output_parser_id=None)

        async def add_request(self, request_id, prompt, config, **kwargs):
            seen.append(prompt)
            yield TokenOutput(text="ok", text_delta="ok", token_ids=(1,),
                              finished=True, finish_reason="stop", prompt_tokens=1, completion_tokens=1)

        async def abort_request(self, request_id):
            raise AssertionError("successful request must not abort")

    server = ServingServer(Engine(), "test", GenerateConfig(),
        visual_processor=lambda request: PreparedVisualPrompt((99,), payloads))
    with TestClient(server.app) as client:
        response = client.post("/v1/chat/completions", json={"stream": stream, "messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]},
        ]})
    assert response.status_code == 200
    assert len(seen) == 1
    assert seen[0].visual_payloads == payloads
    if stream:
        assert "[DONE]" in response.text
    else:
        assert response.json()["choices"][0]["message"]["content"] == "ok"


def test_processor_preserves_image_order_and_closes_decoded_images():
    import base64
    from io import BytesIO
    from PIL import Image
    from pypto_serving.serving.server.server import ChatCompletionRequest
    from pypto_serving.serving.utils.visual_processor import InlineVisualProcessor, EncodedVisualChat

    stream = BytesIO()
    Image.new("RGB", (1, 1), (13, 17, 19)).save(stream, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()
    seen = []

    class Adapter:
        def encode_chat(self, request, images):
            seen.extend(images)
            assert [(image.message_index, image.content_index) for image in images] == [(0, 1), (0, 2)]
            assert images[0].image.getpixel((0, 0)) == (13, 17, 19)
            return EncodedVisualChat((1, 99, 99), (
                VisualSpan(1, 99, torch.ones(1, 2)), VisualSpan(2, 99, torch.ones(1, 2) * 2),
            ))

    request = ChatCompletionRequest(messages=[{"role": "user", "content": [
        {"type": "text", "text": "compare"},
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "image_url", "image_url": {"url": url}},
    ]}])
    prepared = InlineVisualProcessor(Adapter())(request)
    assert prepared.token_ids == (1, 99, 99)
    assert len(prepared.visual_payloads) == 2
    with pytest.raises(ValueError):
        seen[0].image.getpixel((0, 0))


def test_worker_release_removes_visual_request_ownership():
    worker = WorkerProcess.__new__(WorkerProcess)
    worker._req_cache = {"r": NewRequestData("r", [], 0., 1., None,
        visual_payloads=encode_visual_spans([VisualSpan(0, 99, torch.ones(1, 2))]))}
    worker._last_tokens = {"r": 1}
    worker.executor = SimpleNamespace()
    released = worker._release_finished_request_state(["r"])
    assert released == ["r"]
    assert worker._req_cache == {}


def test_engine_registration_and_recompute_preserve_visual_payload():
    from pypto_serving.serving.engine.async_engine import ReplicaEngineCore
    from pypto_serving.serving.sched.scheduler import Request, ScheduledRequest, SchedulerOutput

    core = ReplicaEngineCore.__new__(ReplicaEngineCore)
    core._request_contexts = {}
    core._worker_known_req_ids = set()
    payloads = encode_visual_spans([VisualSpan(0, 99, torch.ones(1, 2))])
    request = Request("r", [99, 2], 2, visual_payloads=payloads)
    scheduled = SchedulerOutput(scheduled_requests=[ScheduledRequest(request, 2, True)])
    first = decode_command(encode_command(core._build_step_command(scheduled, finished_ids=[])))
    assert first.new_requests[0].visual_payloads == payloads
    repeat = decode_command(encode_command(core._build_step_command(scheduled, finished_ids=[])))
    assert repeat.new_requests == []
    replay = decode_command(encode_command(core._build_step_command(scheduled, finished_ids=["r"])))
    assert replay.new_requests[0].visual_payloads == payloads
