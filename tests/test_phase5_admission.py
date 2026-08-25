from slo_kv_router.admission import decide_admission
from slo_kv_router.config import SLOConfig
from slo_kv_router.predictor import Prediction


def test_slo_disabled_always_admits():
    decision = decide_admission([], SLOConfig(enabled=False))
    assert decision.admitted
    assert decision.reason == "slo_disabled"


def test_uncalibrated_predictor_never_sheds():
    prediction = Prediction(9999, 9999, 9999, calibrated=False)
    decision = decide_admission([prediction], SLOConfig(enabled=True, ttft_ms=100, tpot_ms=10))
    assert decision.admitted
    assert decision.reason == "predictor_uncalibrated_no_shedding"


def test_any_feasible_worker_admits():
    predictions = [Prediction(600, 20, 1000, True), Prediction(400, 20, 800, True)]
    decision = decide_admission(predictions, SLOConfig(enabled=True, ttft_ms=523, tpot_ms=32))
    assert decision.admitted
    assert decision.reason == "predicted_slo_feasible"


def test_all_workers_violate_rejects():
    predictions = [Prediction(600, 20, 1000, True), Prediction(550, 20, 900, True)]
    decision = decide_admission(predictions, SLOConfig(enabled=True, ttft_ms=523, tpot_ms=32))
    assert not decision.admitted
    assert decision.reason == "all_workers_predicted_slo_violation"

