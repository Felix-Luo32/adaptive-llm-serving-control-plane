import json

from slo_kv_router.config import WorkerConfig
from slo_kv_router.policies.base import RouteContext
from slo_kv_router.policies.hybrid_slo_kv import HybridPolicy
from slo_kv_router.predictor import LatencyPredictor, PredictorCoefficients
from slo_kv_router.prefix import AffinityTable
from slo_kv_router.worker_registry import WorkerRegistry


def coefficients():
    return PredictorCoefficients(100, 20, 0.1, 0.5, 10, 1, "test")


def test_predictor_is_explainable_and_affinity_reduces_prefill():
    predictor = LatencyPredictor(coefficients())
    miss = predictor.predict(1000, 10, load=2, affinity=0)
    hit = predictor.predict(1000, 10, load=2, affinity=1)
    assert miss.ttft_ms == 320
    assert hit.ttft_ms == 260
    assert miss.tpot_ms == 12
    assert miss.calibrated


def test_hybrid_trades_affinity_for_queue_delay():
    registry = WorkerRegistry((WorkerConfig("a", "http://a"), WorkerConfig("b", "http://b")))
    a, b = registry.all()
    a.running_requests = 5
    b.running_requests = 0
    table = AffinityTable(100)
    table.record("prefix", "a", now=1)
    policy = HybridPolicy(table, LatencyPredictor(coefficients()), {
        "queue": 1, "prefill": 1, "decode": 1, "affinity": 1, "error": 1000
    })
    decision = policy.choose([a, b], RouteContext("r", "prefix", 1000, 10))
    assert decision.worker.worker_id == "b"
    assert decision.predictions["a"].ttft_ms > decision.predictions["b"].ttft_ms


def test_coefficients_round_trip(tmp_path):
    path = tmp_path / "predictor.json"
    coefficients().save(path)
    assert PredictorCoefficients.load(path) == coefficients()
