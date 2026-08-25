import asyncio

from slo_kv_router.config import WorkerConfig
from slo_kv_router.policies.base import RouteContext
from slo_kv_router.policies.least_load import LeastLoadPolicy
from slo_kv_router.telemetry import map_vllm_metrics
from slo_kv_router.worker_registry import WorkerRegistry


def test_maps_only_observed_vllm_metric_names():
    text = """
vllm:num_requests_running{engine="0"} 3
vllm:num_requests_waiting{engine="0"} 2
vllm:kv_cache_usage_perc{engine="0"} 0.42
"""
    snapshot = map_vllm_metrics(text)
    assert snapshot.values == {"running_requests": 3.0, "waiting_requests": 2.0, "estimated_kv_pressure": 0.42}
    assert snapshot.sources["running_requests"] == "vllm_metrics:vllm:num_requests_running"


def test_missing_metrics_are_unavailable_not_fabricated():
    snapshot = map_vllm_metrics("unrelated_metric 1\n")
    assert snapshot.values["waiting_requests"] is None
    assert snapshot.sources["waiting_requests"] == "unavailable"


def test_least_load_uses_real_worker_gauges():
    async def scenario():
        registry = WorkerRegistry((WorkerConfig("a", "http://a"), WorkerConfig("b", "http://b")))
        await registry.apply_telemetry("a", {"running_requests": 4.0, "waiting_requests": 1.0}, {"running_requests": "vllm_metrics:test"})
        await registry.apply_telemetry("b", {"running_requests": 1.0, "waiting_requests": 0.0}, {"running_requests": "vllm_metrics:test"})
        decision = LeastLoadPolicy().choose(registry.all(), RouteContext("r", None, 0, 8))
        assert decision.worker.worker_id == "b"
        assert decision.scores == {"a": 5.0, "b": 1.0}
        assert decision.reason.startswith("least_load:vllm_metrics")
    asyncio.run(scenario())
