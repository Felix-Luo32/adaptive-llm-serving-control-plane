from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx
from transformers import AutoTokenizer


def build_context(tokenizer, target: int, marker: str) -> str:
    text = f"Admission-control probe marker {marker}. "
    sentence = "This synthetic text creates a calibrated medium-long prefill request. "
    while len(tokenizer.apply_chat_template([{"role": "system", "content": text}], tokenize=True, add_generation_prompt=False)) < target:
        text += sentence
    return text


def probe_body(context: str, suffix: str) -> dict:
    return {
        "model": "qwen3-32b-fp8-slo-router",
        "messages": [{"role": "system", "content": context}, {"role": "user", "content": suffix}],
        "temperature": 0,
        "max_tokens": 16,
        "stream": False,
    }


def pressure_body(worker: str, index: int) -> dict:
    return {
        "model": "qwen3-32b-fp8-slo-router",
        "messages": [{"role": "user", "content": f"Pressure {worker}-{index}: produce a detailed synthetic analysis."}],
        "temperature": 0,
        "max_tokens": 256,
        "stream": False,
    }


async def worker_loads(client: httpx.AsyncClient, gateway: str) -> dict[str, float]:
    rows = (await client.get(gateway + "/router/workers")).json()["workers"]
    return {row["worker_id"]: float(row.get("load_proxy") or 0.0) for row in rows}


async def wait_load(client: httpx.AsyncClient, gateway: str, minimum: float) -> dict[str, float]:
    for _ in range(120):
        loads = await worker_loads(client, gateway)
        if all(value >= minimum for value in loads.values()):
            return loads
        await asyncio.sleep(0.1)
    return loads


async def wait_idle(client: httpx.AsyncClient, gateway: str) -> dict[str, float]:
    for _ in range(120):
        loads = await worker_loads(client, gateway)
        if all(value == 0 for value in loads.values()):
            return loads
        await asyncio.sleep(0.1)
    return loads


async def main_async(args) -> int:
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    idle_context = build_context(tokenizer, 2048, "idle-unique")
    overload_context = build_context(tokenizer, 2048, "overload-unique")
    recovered_context = build_context(tokenizer, 2048, "recovered-unique")
    limits = httpx.Limits(max_connections=256, max_keepalive_connections=64)
    async with httpx.AsyncClient(timeout=180, limits=limits) as client:
        idle = await client.post(
            args.gateway + "/v1/chat/completions",
            json=probe_body(idle_context, "Idle admission probe."),
            headers={"x-request-id": "phase5-idle"},
        )
        pressure_tasks = []
        for worker_id, url in (("worker_a", args.worker_a), ("worker_b", args.worker_b)):
            for index in range(args.pressure_per_worker):
                pressure_tasks.append(asyncio.create_task(
                    client.post(url + "/v1/chat/completions", json=pressure_body(worker_id, index))
                ))
        loads = await wait_load(client, args.gateway, args.minimum_load)
        overloaded = await client.post(
            args.gateway + "/v1/chat/completions",
            json=probe_body(overload_context, "Overload admission probe."),
            headers={"x-request-id": "phase5-overloaded"},
        )
        pressure_results = await asyncio.gather(*pressure_tasks, return_exceptions=True)
        recovered_loads = await wait_idle(client, args.gateway)
        recovered = await client.post(
            args.gateway + "/v1/chat/completions",
            json=probe_body(recovered_context, "Recovered admission probe."),
            headers={"x-request-id": "phase5-recovered"},
        )
    summary = {
        "status": "VALID" if idle.status_code == 200 and overloaded.status_code == 503 and recovered.status_code == 200 else "INVALID",
        "idle_status": idle.status_code,
        "observed_overload": loads,
        "overloaded_status": overloaded.status_code,
        "overloaded_reason": overloaded.headers.get("x-router-rejection"),
        "pressure_requests": len(pressure_results),
        "pressure_successes": sum(isinstance(item, httpx.Response) and item.is_success for item in pressure_results),
        "recovered_loads": recovered_loads,
        "recovered_status": recovered.status_code,
    }
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["status"] == "VALID" else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="${MODEL_PATH}")
    parser.add_argument("--gateway", default="http://127.0.0.1:30500")
    parser.add_argument("--worker-a", default="http://127.0.0.1:30501")
    parser.add_argument("--worker-b", default="http://127.0.0.1:30502")
    parser.add_argument("--pressure-per-worker", type=int, default=80)
    parser.add_argument("--minimum-load", type=float, default=72)
    parser.add_argument("--output", default="results/phase5/admission_experiment.json")
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__":
    main()
