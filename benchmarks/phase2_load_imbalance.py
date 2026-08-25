from __future__ import annotations

import argparse
import asyncio
import json
import re
from collections import Counter
from pathlib import Path

import httpx


RUNNING = re.compile(r'^vllm:num_requests_running\{[^}]*\}\s+([0-9.eE+-]+)$', re.MULTILINE)


def body(prompt: str, max_tokens: int) -> dict:
    return {
        "model": "qwen3-32b-fp8-slo-router",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }


async def wait_for_pressure(client: httpx.AsyncClient, metrics_url: str) -> float:
    for _ in range(80):
        text = (await client.get(metrics_url)).text
        match = RUNNING.search(text)
        running = float(match.group(1)) if match else 0.0
        if running >= 2:
            return running
        await asyncio.sleep(0.1)
    return 0.0


async def wait_for_gateway_snapshot(client: httpx.AsyncClient, gateway: str) -> float:
    for _ in range(80):
        response = await client.get(gateway + "/router/workers")
        response.raise_for_status()
        workers = {item["worker_id"]: item for item in response.json()["workers"]}
        running = float(workers["worker_a"].get("running_requests") or 0.0)
        if running >= 2:
            return running
        await asyncio.sleep(0.1)
    return 0.0


async def main_async(args) -> int:
    async with httpx.AsyncClient(timeout=180) as client:
        pressure_tasks = [
            asyncio.create_task(client.post(args.worker_a + "/v1/chat/completions", json=body(f"Write a detailed numbered analysis of queueing systems, variant {i}.", args.pressure_tokens)))
            for i in range(args.pressure_requests)
        ]
        running = await wait_for_pressure(client, args.worker_a + "/metrics")
        gateway_running = await wait_for_gateway_snapshot(client, args.gateway)

        async def routed(i: int) -> dict:
            response = await client.post(
                args.gateway + "/v1/chat/completions",
                json=body(f"Reply with {i}.", 8),
                headers={"x-request-id": f"phase2-{args.policy}-{i:03d}"},
            )
            return {"status": response.status_code, "worker": response.headers.get("x-router-worker")}

        rows = await asyncio.gather(*(routed(i) for i in range(args.routed_requests)))
        pressure_responses = await asyncio.gather(*pressure_tasks, return_exceptions=True)
    distribution = Counter(row["worker"] for row in rows if row["status"] == 200)
    summary = {
        "policy": args.policy,
        "pressure_worker": "worker_a",
        "observed_worker_a_running": running,
        "gateway_observed_worker_a_running": gateway_running,
        "routed_requests": len(rows),
        "successes": sum(row["status"] == 200 for row in rows),
        "worker_distribution": dict(distribution),
        "pressure_requests_completed": sum(isinstance(item, httpx.Response) and item.is_success for item in pressure_responses),
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["successes"] == len(rows) and running >= 2 and gateway_running >= 2 else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--gateway", default="http://127.0.0.1:30500")
    parser.add_argument("--worker-a", default="http://127.0.0.1:30501")
    parser.add_argument("--pressure-requests", type=int, default=4)
    parser.add_argument("--pressure-tokens", type=int, default=512)
    parser.add_argument("--routed-requests", type=int, default=12)
    parser.add_argument("--output", required=True)
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__":
    main()
