from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class PredictorCoefficients:
    queue_delay_per_request_ms: float
    prefill_intercept_ms: float
    prefill_ms_per_token: float
    affinity_prefill_discount: float
    tpot_base_ms: float
    tpot_load_slope_ms: float
    provenance: str = "uncalibrated"

    @classmethod
    def load(cls, path: str | Path) -> "PredictorCoefficients":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(self), indent=2, sort_keys=True) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class Prediction:
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    calibrated: bool


class LatencyPredictor:
    def __init__(self, coefficients: PredictorCoefficients):
        self.coefficients = coefficients

    @property
    def calibrated(self) -> bool:
        return self.coefficients.provenance != "uncalibrated"

    def predict(self, input_tokens: int, output_tokens: int, load: float, affinity: float) -> Prediction:
        c = self.coefficients
        queue = max(0.0, load) * c.queue_delay_per_request_ms
        prefill = c.prefill_intercept_ms + max(0, input_tokens) * c.prefill_ms_per_token
        prefill *= 1.0 - min(1.0, max(0.0, affinity)) * c.affinity_prefill_discount
        ttft = max(0.0, queue + prefill)
        tpot = max(0.0, c.tpot_base_ms + max(0.0, load) * c.tpot_load_slope_ms)
        return Prediction(ttft, tpot, ttft + max(0, output_tokens) * tpot, self.calibrated)

