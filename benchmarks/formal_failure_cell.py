from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx


async def state(client, gateway, worker_id):
    rows = (await client.get(gateway + "/router/workers")).json()["workers"]
    return next(row for row in rows if row["worker_id"] == worker_id)


async def wait_state(client, gateway, worker_id, healthy, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        row = await state(client, gateway, worker_id)
        if bool(row["healthy"]) is healthy:
            return time.time()
        await asyncio.sleep(.05)
    raise TimeoutError(f"worker state healthy={healthy} timeout")


async def main_async(args):
    root = Path(__file__).resolve().parents[1]
    loadgen = await asyncio.create_subprocess_exec(
        "python",
        str(root / "benchmarks/formal_loadgen.py"),
        "--policy", args.policy, "--workload-name", "D", "--workload", args.workload,
        "--run-id", args.run_id, "--raw-output", args.raw_output, "--summary-output", args.summary_output,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    await asyncio.sleep(args.fault_at_s)
    fault_command_ts = time.time()
    fault = await asyncio.create_subprocess_exec(
        str(root / "scripts/fault_injection.sh"), "worker_a",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
    )
    fault_output, _ = await fault.communicate()
    if fault.returncode:
        loadgen.terminate()
        raise RuntimeError(fault_output.decode())
    async with httpx.AsyncClient(timeout=10) as client:
        detected_ts = await wait_state(client, args.gateway, "worker_a", False, 10)
        restart_started = time.time()
        restart = await asyncio.create_subprocess_exec(
            str(root / "scripts/restart_single_worker.sh"), "worker_a",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        rejoined_ts = await wait_state(client, args.gateway, "worker_a", True, 180)
        restart_output, _ = await restart.communicate()
        if restart.returncode:
            loadgen.terminate()
            raise RuntimeError(restart_output.decode())
    output, _ = await loadgen.communicate()
    if loadgen.returncode:
        raise RuntimeError(output.decode())
    target = Path(args.summary_output)
    summary = json.loads(target.read_text(encoding="utf-8"))
    summary.update({
        "fault_target": "worker_a", "fault_command_ts": fault_command_ts,
        "failure_detection_latency_s": detected_ts - fault_command_ts,
        "restart_to_rejoin_latency_s": rejoined_ts - restart_started,
        "worker_rejoined": True,
    })
    target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(output.decode().strip())
    print(json.dumps({"fault": fault_output.decode().strip(), "restart": restart_output.decode().strip()}))
    print(json.dumps(summary, sort_keys=True))
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True); parser.add_argument("--run-id", required=True)
    parser.add_argument("--workload", required=True); parser.add_argument("--raw-output", required=True); parser.add_argument("--summary-output", required=True)
    parser.add_argument("--gateway", default="http://127.0.0.1:30500"); parser.add_argument("--fault-at-s", type=float, default=5.0)
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__": main()
