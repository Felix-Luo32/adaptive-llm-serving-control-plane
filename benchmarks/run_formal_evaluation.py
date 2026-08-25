from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "python"
POLICIES = {
    "round_robin": ROOT / "configs/eval_rr.yaml",
    "least_load": ROOT / "configs/eval_least_load.yaml",
    "prefix_affinity": ROOT / "configs/eval_prefix_affinity.yaml",
    "hybrid": ROOT / "configs/eval_hybrid.yaml",
}
WORKLOADS = {
    "A": ROOT / "workloads/formal_A_low_reuse.jsonl",
    "B": ROOT / "workloads/formal_B_high_reuse.jsonl",
    "C": ROOT / "workloads/formal_C_bursty_mixed.jsonl",
    "D": ROOT / "workloads/formal_D_failure.jsonl",
}


def run(command, timeout=900):
    print("RUN", " ".join(map(str, command)), flush=True)
    result = subprocess.run(list(map(str, command)), cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(result.stdout, flush=True)
    if result.returncode:
        raise RuntimeError(f"command failed {result.returncode}: {result.stdout[-2000:]}")
    return result.stdout


def prepare(policy):
    run([ROOT / "scripts/stop_gateway.sh"], 30)
    run([ROOT / "scripts/restart_workers.sh"], 180)
    run([ROOT / "scripts/launch_gateway.sh", POLICIES[policy]], 30)
    time.sleep(4)
    run(["curl", "-fsS", "--max-time", "3", "http://127.0.0.1:30500/health"], 10)


def warmup(policy, workload, run_number):
    target = ROOT / f"artifacts/phase7/warmups/{workload}_{policy}_run{run_number}.jsonl"
    run([PYTHON, ROOT / "benchmarks/loadgen.py", "--requests", "4", "--concurrency", "2", "--stream-every", "2", "--output", target], 180)


def write_error(name, exc):
    target = ROOT / f"artifacts/phase7/errors/{name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"status": "INVALID", "error": type(exc).__name__ + ":" + str(exc)}, indent=2) + "\n", encoding="utf-8")


def main():
    (ROOT / "results/phase7/cells").mkdir(parents=True, exist_ok=True)
    state_path = ROOT / "artifacts/phase7/run_state.json"
    completed = []
    for workload in ("A", "B", "C", "D"):
        for policy in POLICIES:
            for run_number in (1, 2, 3):
                name = f"{workload}_{policy}_run{run_number}"
                summary = ROOT / f"results/phase7/cells/{name}_summary.json"
                raw = ROOT / f"results/phase7/cells/{name}_raw.jsonl"
                if summary.exists():
                    completed.append(name); continue
                try:
                    prepare(policy)
                    warmup(policy, workload, run_number)
                    if workload == "D":
                        run([PYTHON, ROOT / "benchmarks/formal_failure_cell.py", "--policy", policy, "--run-id", name,
                             "--workload", WORKLOADS[workload], "--raw-output", raw, "--summary-output", summary], 300)
                    else:
                        run([PYTHON, ROOT / "benchmarks/formal_loadgen.py", "--policy", policy, "--workload-name", workload,
                             "--workload", WORKLOADS[workload], "--run-id", name, "--raw-output", raw, "--summary-output", summary], 900)
                    completed.append(name)
                except Exception as exc:
                    print("CELL_ERROR", name, repr(exc), flush=True); write_error(name, exc)
                state_path.write_text(json.dumps({"completed": completed, "last_cell": name, "updated_unix": time.time()}, indent=2) + "\n", encoding="utf-8")
    run([PYTHON, ROOT / "benchmarks/aggregate_formal.py"], 60)
    print("FORMAL_EVALUATION_COMPLETE", len(completed), flush=True)


if __name__ == "__main__": main()

