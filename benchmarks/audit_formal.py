from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_REQUESTS = {"A": 24, "B": 32, "C": 8, "D": 120}
POLICIES = {"round_robin", "least_load", "prefix_affinity", "hybrid"}
RUN_NAME = re.compile(r"^([ABCD])_(round_robin|least_load|prefix_affinity|hybrid)_run([123])$")


def main() -> None:
    errors: list[str] = []
    cells: list[dict] = []
    groups: Counter[tuple[str, str]] = Counter()
    totals = Counter()
    for path in sorted((ROOT / "results/phase7/cells").glob("*_summary.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        match = RUN_NAME.match(row.get("run", ""))
        if not match:
            errors.append(f"unexpected run name: {path.name}")
            continue
        workload, policy, run_number = match.groups()
        if row.get("status") != "VALID":
            errors.append(f"non-VALID summary: {path.name}")
        if row.get("workload") != workload or row.get("policy") != policy:
            errors.append(f"identity mismatch: {path.name}")
        expected = EXPECTED_REQUESTS[workload]
        raw_path = path.with_name(path.name.replace("_summary.json", "_raw.jsonl"))
        raw_count = len([line for line in raw_path.read_text(encoding="utf-8").splitlines() if line]) if raw_path.exists() else -1
        if row.get("requests") != expected or raw_count != expected:
            errors.append(f"request/raw count mismatch: {path.name} summary={row.get('requests')} raw={raw_count} expected={expected}")
        if row.get("successes", 0) + row.get("failures", 0) != expected:
            errors.append(f"denominator mismatch: {path.name}")
        if row.get("rejections", 0) > row.get("failures", 0):
            errors.append(f"rejections exceed failures: {path.name}")
        if workload == "D":
            if not row.get("worker_rejoined") or row.get("failure_detection_latency_s") is None or row.get("restart_to_rejoin_latency_s") is None:
                errors.append(f"missing failure/rejoin evidence: {path.name}")
        groups[(workload, policy)] += 1
        totals["requests"] += row["requests"]
        totals["successes"] += row["successes"]
        totals["failures"] += row["failures"]
        totals["rejections"] += row["rejections"]
        cells.append(row)

    expected_groups = {(w, p) for w in EXPECTED_REQUESTS for p in POLICIES}
    if set(groups) != expected_groups:
        errors.append("policy/workload group set is incomplete")
    for key in sorted(expected_groups):
        if groups[key] != 3:
            errors.append(f"{key} has {groups[key]} runs, expected 3")
    if len(cells) != 48:
        errors.append(f"found {len(cells)} cells, expected 48")

    formal_hybrid = []
    for event_path in (ROOT / "artifacts/phase7").glob("events_hybrid.jsonl"):
        for line in event_path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if not re.match(r"^[ABCD]_hybrid_run[123]-req-\d{4}$", event.get("request_id", "")):
                continue
            predicted = event.get("predicted_ttft_ms")
            actual = event.get("actual_ttft_ms")
            if event.get("status") == "success" and predicted is not None and actual is not None:
                formal_hybrid.append((float(predicted), float(actual)))
    absolute_errors = [abs(actual - predicted) for predicted, actual in formal_hybrid]
    signed_errors = [actual - predicted for predicted, actual in formal_hybrid]
    formal_predictor = {
        "successful_samples": len(formal_hybrid),
        "ttft_mae_ms": statistics.mean(absolute_errors) if absolute_errors else None,
        "ttft_rmse_ms": math.sqrt(statistics.mean(value * value for value in signed_errors)) if signed_errors else None,
        "ttft_bias_actual_minus_predicted_ms": statistics.mean(signed_errors) if signed_errors else None,
    }

    report = {
        "status": "VALID" if not errors else "INVALID",
        "cells": len(cells),
        "matrix_groups": len(groups),
        "runs_per_group": {f"{w}/{p}": groups[(w, p)] for w, p in sorted(groups)},
        "totals": dict(totals),
        "formal_hybrid_predictor_audit": formal_predictor,
        "pre_experiment_invalid_attempt_logs": len(list((ROOT / "artifacts/phase7/errors").glob("static_validation_*.json"))),
        "errors": errors,
    }
    target = ROOT / "results/phase7/summary.json"
    target.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    raise SystemExit(0 if not errors else 1)


if __name__ == "__main__":
    main()
