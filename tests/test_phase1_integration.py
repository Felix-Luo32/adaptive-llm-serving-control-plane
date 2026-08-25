import asyncio
import json

import httpx

from slo_kv_router.api import create_app
from slo_kv_router.config import HealthConfig, RouterConfig, WorkerConfig


def test_gateway_preserves_raw_openai_body_and_nonstream_response(tmp_path):
    async def scenario():
        captured = []

        class JsonStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'{"choices":[{"message":{"content":"ok"}}]}'

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, stream=JsonStream(), headers={"content-type": "application/json"})

        upstream = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        config = RouterConfig(
            policy="round_robin",
            workers=(WorkerConfig("worker_a", "http://worker-a"),),
            health=HealthConfig(healthy_after_successes=1),
            event_log=str(tmp_path / "events.jsonl"),
        )
        app = create_app(config, client=upstream)
        await app.state.registry.record_probe("worker_a", True)
        body = {
            "model": "qwen3-32b-fp8-slo-router",
            "messages": [{"role": "system", "content": "rules"}, {"role": "user", "content": "hello"}],
            "temperature": 0.25,
            "top_p": 0.8,
            "seed": 99,
            "max_tokens": 17,
            "stream": False,
            "extra_body_field": {"preserve": True},
        }
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            response = await client.post("/v1/chat/completions", json=body, headers={"x-request-id": "keep-me"})
        await upstream.aclose()
        assert response.status_code == 200
        assert response.headers["x-request-id"] == "keep-me"
        assert response.headers["x-router-worker"] == "worker_a"
        assert len(captured) == 1
        assert json.loads(captured[0].content) == body
        assert captured[0].headers["x-request-id"] == "keep-me"

    asyncio.run(scenario())


def test_gateway_preserves_streaming_sse_bytes(tmp_path):
    async def scenario():
        sse = b'data: {"choices":[{"delta":{"content":"x"}}]}\n\ndata: [DONE]\n\n'

        class OneChunkStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield sse

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=OneChunkStream(), headers={"content-type": "text/event-stream"})

        upstream = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        config = RouterConfig(
            policy="round_robin",
            workers=(WorkerConfig("worker_a", "http://worker-a"),),
            health=HealthConfig(healthy_after_successes=1),
            event_log=str(tmp_path / "events.jsonl"),
        )
        app = create_app(config, client=upstream)
        await app.state.registry.record_probe("worker_a", True)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"model": "m", "messages": [{"role": "user", "content": "x"}], "stream": True},
            )
        await upstream.aclose()
        assert response.status_code == 200
        assert response.content == sse
        assert response.headers["content-type"].startswith("text/event-stream")

    asyncio.run(scenario())
