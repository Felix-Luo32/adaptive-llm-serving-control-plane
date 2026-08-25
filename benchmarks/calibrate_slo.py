from __future__ import annotations

import json
import math
from pathlib import Path


def percentile(values: list[float], quantile: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * quantile
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    events = [json.loads(line) for line in (root / "artifacts/phase4/events_hybrid.jsonl").read_text(encoding="utf-8").splitlines() if line]
    rows = [json.loads(line) for line in (root / "artifacts/phase4/calibration_rows.jsonl").read_text(encoding="utf-8").splitlines() if line]
    ttft = [row["actual_ttft_ms"] for row in events if row["request_id"].startswith("phase4-val-")]
    tpot = [row["tpot_ms"] for row in rows if row.get("tpot_ms") is not None and row["label"].startswith("sequential")]
    margin = 1.25
    data = {
        "status": "VALID",
        "method": "1.25x held-out baseline p95",
        "margin": margin,
        "source_ttft_samples": len(ttft),
        "source_tpot_samples": len(tpot),
        "baseline_ttft_p95_ms": percentile(ttft, 0.95),
        "baseline_tpot_p95_ms": percentile(tpot, 0.95),
    }
    data["ttft_slo_ms"] = math.ceil(data["baseline_ttft_p95_ms"] * margin)
    data["tpot_slo_ms"] = math.ceil(data["baseline_tpot_p95_ms"] * margin)
    target = root / "results/phase5/slo_thresholds.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(data, sort_keys=True))


if __name__ == "__main__":
    main()

