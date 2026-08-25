from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def mean(rows, path):
    values = []
    for row in rows:
        value = row
        for key in path.split("."):
            value = value.get(key) if isinstance(value, dict) else None
        if value is not None:
            values.append(float(value))
    return statistics.mean(values) if values else None


def main():
    cells = []
    for path in sorted((ROOT / "results/phase7/cells").glob("*_summary.json")):
        row = json.loads(path.read_text(encoding="utf-8")); row["source"] = str(path.relative_to(ROOT)); cells.append(row)
    groups = defaultdict(list)
    for cell in cells:
        groups[(cell["workload"], cell["policy"])].append(cell)
    matrix = []
    for (workload, policy), rows in sorted(groups.items()):
        matrix.append({
            "workload": workload, "policy": policy, "measured_runs": len(rows),
            "requests": sum(row["requests"] for row in rows), "successes": sum(row["successes"] for row in rows),
            "failures": sum(row["failures"] for row in rows), "rejections": sum(row["rejections"] for row in rows),
            "request_throughput_rps_mean": mean(rows, "request_throughput_rps"),
            "output_token_throughput_mean": mean(rows, "output_token_throughput"),
            "ttft_p50_ms_mean": mean(rows, "ttft_ms.p50"), "ttft_p95_ms_mean": mean(rows, "ttft_ms.p95"), "ttft_p99_ms_mean": mean(rows, "ttft_ms.p99"),
            "tpot_p50_ms_mean": mean(rows, "tpot_ms.p50"), "tpot_p95_ms_mean": mean(rows, "tpot_ms.p95"), "tpot_p99_ms_mean": mean(rows, "tpot_ms.p99"),
            "e2e_p95_ms_mean": mean(rows, "e2e_ms.p95"), "goodput_rps_mean": mean(rows, "goodput_rps"),
            "slo_attainment_mean": mean(rows, "slo_attainment"), "worker_load_cv_mean": mean(rows, "worker_load_cv"),
            "prefix_group_consistency_mean": mean(rows, "prefix_group_consistency"), "prefix_cache_hit_ratio_mean": mean(rows, "prefix_cache_hit_ratio"),
            "failure_detection_latency_s_mean": mean(rows, "failure_detection_latency_s"), "restart_to_rejoin_latency_s_mean": mean(rows, "restart_to_rejoin_latency_s"),
        })
    output = ROOT / "results/final_policy_matrix.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix[0]) if matrix else ["workload", "policy"])
        writer.writeheader(); writer.writerows(matrix)
    (ROOT / "results/phase7/aggregate.json").write_text(json.dumps({"cells": cells, "matrix": matrix}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"cells": len(cells), "matrix_rows": len(matrix), "output": str(output)}, sort_keys=True))


if __name__ == "__main__": main()

