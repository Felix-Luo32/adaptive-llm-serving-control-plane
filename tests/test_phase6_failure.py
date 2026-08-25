import asyncio

import httpx

from slo_kv_router.api import create_app
from slo_kv_router.config import HealthConfig, RetryConfig, RouterConfig, WorkerConfig
from slo_kv_router.worker_registry import WorkerRegistry


def test_health_state_transitions_and_rejoin():
    async def scenario():
        registry = WorkerRegistry(
            (WorkerConfig("a", "http://a"),),
            HealthConfig(unhealthy_after_failures=2, healthy_after_successes=2, circuit_open_s=5),
        )
        await registry.record_probe("a", True, now=0)
        assert not registry.get("a").healthy
        await registry.record_probe("a", True, now=1)
        assert registry.get("a").healthy
        await registry.record_probe("a", False, now=2)
        assert registry.get("a").healthy
        await registry.record_probe("a", False, now=3)
        assert not registry.get("a").healthy
        assert registry.get("a").circuit_open_until == 8
        await registry.record_probe("a", True, now=4)
        assert not registry.get("a").healthy
        await registry.record_probe("a", True, now=5)
        assert registry.get("a").healthy
    asyncio.run(scenario())


def test_retry_only_before_response_headers(tmp_path):
    async def scenario():
        seen = []

        class JsonStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'{"choices":[{"message":{"content":"ok"}}]}'

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.host)
            if request.url.host == "worker-a":
                raise httpx.ConnectError("down", request=request)
            return httpx.Response(200, stream=JsonStream(), headers={"content-type": "application/json"})

        upstream = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        config = RouterConfig(
            policy="round_robin",
            workers=(WorkerConfig("worker_a", "http://worker-a"), WorkerConfig("worker_b", "http://worker-b")),
            health=HealthConfig(healthy_after_successes=1, unhealthy_after_failures=1),
            retry=RetryConfig(max_attempts=2),
            event_log=str(tmp_path / "events.jsonl"),
        )
        app = create_app(config, client=upstream)
        await app.state.registry.record_probe("worker_a", True)
        await app.state.registry.record_probe("worker_b", True)
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway")
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "m", "messages": [{"role": "user", "content": "x"}], "stream": False},
            headers={"x-request-id": "retry-id"},
        )
        await client.aclose()
        await upstream.aclose()
        assert response.status_code == 200
        assert response.headers["x-router-worker"] == "worker_b"
        assert seen == ["worker-a", "worker-b"]
        lines = (tmp_path / "events.jsonl").read_text().splitlines()
        assert len(lines) == 2
    asyncio.run(scenario())
