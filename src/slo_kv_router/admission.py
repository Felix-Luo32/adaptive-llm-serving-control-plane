from __future__ import annotations

from dataclasses import dataclass

from .config import SLOConfig
from .predictor import Prediction


@dataclass(frozen=True)
class AdmissionDecision:
    admitted: bool
    reason: str


def decide_admission(predictions: list[Prediction], slo: SLOConfig) -> AdmissionDecision:
    if not slo.enabled:
        return AdmissionDecision(True, "slo_disabled")
    if not predictions:
        return AdmissionDecision(False, "no_healthy_workers")
    if not all(p.calibrated for p in predictions):
        return AdmissionDecision(True, "predictor_uncalibrated_no_shedding")
    def passes(p: Prediction) -> bool:
        return (slo.ttft_ms is None or p.ttft_ms <= slo.ttft_ms) and (slo.tpot_ms is None or p.tpot_ms <= slo.tpot_ms)
    if any(passes(p) for p in predictions):
        return AdmissionDecision(True, "predicted_slo_feasible")
    return AdmissionDecision(False, "all_workers_predicted_slo_violation")

