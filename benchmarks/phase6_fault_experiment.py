from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

import httpx


async def worker_state(client: httpx.AsyncClient, gateway: str, worker_id: str) -> dict:
    rows = (await client.get(gateway + "/router/workers")).json()["workers"]
    return next(row for row in rows if row["worker_id"] == worker_id)


async def wait_health_state(client, gateway, worker_id, healthy, timeout_s):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        state = await worker_state(client, gateway, worker_id)
        if bool(state["healthy"]) is healthy:
            return time.time(), state
        await asyncio.sleep(0.05)
    raise TimeoutError(f"{worker_id} did not reach healthy={healthy}")


async def send_one(client: httpx.AsyncClient, gateway: str, index: int) -> dict:
    started_wall = time.time()
    started = time.monotonic()
    ttft = None
    status = 0
    worker = None
    error = None
    try:
        async with client.stream(
            "POST",
            gateway + "/v1/chat/completions",
            json={
                "model": "qwen3-32b-fp8-slo-router",
                "messages": [{"role": "user", "content": f"Fault trace request {index}: reply briefly."}],
                "temperature": 0,
                "max_tokens": 16,
                "stream": True,
            },
            headers={"x-request-id": f"phase6-{index:04d}"},
        ) as response:
            status = response.status_code
            worker = response.headers.get("x-router-worker")
            async for chunk in response.aiter_bytes():
                if chunk and ttft is None:
                    ttft = (time.monotonic() - started) * 1000
    except Exception as exc:
        error = type(exc).__name__ + ":" + str(exc)
    return {
        "index": index,
        "started_unix_s": started_wall,
        "finished_unix_s": time.time(),
        "status": status,
        "worker": worker,
        "ttft_ms": ttft,
        "e2e_ms": (time.monotonic() - started) * 1000,
        "error": error,
    }


async def main_async(args) -> int:
    rows = []
    stop_traffic = asyncio.Event()
    limits = httpx.Limits(max_connections=64)
    async with httpx.AsyncClient(timeout=180, limits=limits) as client:
        initial = await worker_state(client, args.gateway, args.target)
        if not initial["healthy"]:
            raise RuntimeError("target worker is not healthy before fault")

        async def traffic():
            index = 0
            while not stop_traffic.is_set():
                rows.append(await send_one(client, args.gateway, index))
                index += 1
                await asyncio.sleep(args.interval_s)

        traffic_task = asyncio.create_task(traffic())
        await asyncio.sleep(1.0)
        fault_command_ts = time.time()
        fault = await asyncio.create_subprocess_exec(
            args.fault_script, args.target,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        fault_output, _ = await fault.communicate()
        if fault.returncode != 0:
            raise RuntimeError(f"fault script failed: {fault_output.decode()}")
        detected_ts, detected_state = await wait_health_state(client, args.gateway, args.target, False, 10)

        restart_started_ts = time.time()
        restart = await asyncio.create_subprocess_exec(
            args.restart_script, args.target,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
        rejoined_ts, rejoined_state = await wait_health_state(client, args.gateway, args.target, True, 180)
        restart_output, _ = await restart.communicate()
        if restart.returncode != 0:
            raise RuntimeError(f"restart script failed: {restart_output.decode()}")
        await asyncio.sleep(1.0)
        stop_traffic.set()
        await traffic_task

    outage_rows = [row for row in rows if fault_command_ts <= row["started_unix_s"] <= rejoined_ts]
    survivor_rows = [row for row in rows if detected_ts <= row["started_unix_s"] < rejoined_ts]
    successful_outage = [row for row in outage_rows if row["status"] == 200 and row["error"] is None]
    slo_rows = [row for row in successful_outage if row["ttft_ms"] is not None]
    summary = {
        "status": "VALID",
        "target": args.target,
        "fault_command_ts": fault_command_ts,
        "failure_detected_ts": detected_ts,
        "failure_detection_latency_s": detected_ts - fault_command_ts,
        "restart_started_ts": restart_started_ts,
        "rejoined_ts": rejoined_ts,
        "rejoin_latency_s": rejoined_ts - restart_started_ts,
        "total_requests": len(rows),
        "outage_requests": len(outage_rows),
        "outage_successes": len(successful_outage),
        "outage_failures": len(outage_rows) - len(successful_outage),
        "outage_worker_distribution": dict(Counter(row["worker"] for row in successful_outage)),
        "post_detection_survivor_only": all(row["worker"] == "worker_b" for row in survivor_rows if row["status"] == 200),
        "outage_ttft_slo_attainment": sum(row["ttft_ms"] <= args.ttft_slo_ms for row in slo_rows) / len(slo_rows) if slo_rows else None,
        "fault_script_output": fault_output.decode().strip(),
        "restart_script_output": restart_output.decode().strip(),
        "detected_state": detected_state,
        "rejoined_state": rejoined_state,
    }
    if not summary["post_detection_survivor_only"] or not rejoined_state["healthy"]:
        summary["status"] = "INVALID"
    raw = Path(args.raw_output)
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    target = Path(args.summary_output)
    target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["status"] == "VALID" else 1


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--gateway", default="http://127.0.0.1:30500")
    parser.add_argument("--target", default="worker_a")
    parser.add_argument("--interval-s", type=float, default=0.1)
    parser.add_argument("--ttft-slo-ms", type=float, default=523)
    parser.add_argument("--fault-script", default=str(root / "scripts/fault_injection.sh"))
    parser.add_argument("--restart-script", default=str(root / "scripts/restart_single_worker.sh"))
    parser.add_argument("--raw-output", default="results/phase6/fault_requests.jsonl")
    parser.add_argument("--summary-output", default="results/phase6/fault_summary.json")
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__":
    main()

