import asyncio

from slo_kv_router.config import HealthConfig, WorkerConfig
from slo_kv_router.policies.base import RouteContext
from slo_kv_router.policies.round_robin import RoundRobinPolicy
from slo_kv_router.worker_registry import WorkerRegistry


def context() -> RouteContext:
    return RouteContext("r", None, 0, 8)


def test_round_robin_is_deterministic():
    registry = WorkerRegistry((WorkerConfig("b", "http://b"), WorkerConfig("a", "http://a")))
    workers = registry.all()
    policy = RoundRobinPolicy()
    assert [policy.choose(workers, context()).worker.worker_id for _ in range(5)] == ["a", "b", "a", "b", "a"]


def test_registry_health_gate_and_active_count():
    async def scenario():
        registry = WorkerRegistry(
            (WorkerConfig("a", "http://a"),),
            HealthConfig(unhealthy_after_failures=2, healthy_after_successes=1),
        )
        assert registry.healthy() == []
        await registry.record_probe("a", True, now=1.0)
        assert [worker.worker_id for worker in registry.healthy(now=1.0)] == ["a"]
        await registry.request_started("a")
        assert registry.get("a").active_requests == 1
        await registry.request_finished("a", True)
        assert registry.get("a").active_requests == 0

    asyncio.run(scenario())
