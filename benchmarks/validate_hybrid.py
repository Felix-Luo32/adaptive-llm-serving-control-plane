from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from pathlib import Path

import httpx
from transformers import AutoTokenizer


def build_context(tokenizer, target: int, marker: str) -> str:
    text = f"Held-out validation marker {marker}. "
    sentence = "Synthetic validation content is separate from calibration and final evaluation traces. "
    while len(tokenizer.apply_chat_template([{"role": "system", "content": text}], tokenize=True, add_generation_prompt=False)) < target:
        text += sentence
    return text


def body(system: str, user: str, output: int, stream: bool = True) -> dict:
    return {
        "model": "qwen3-32b-fp8-slo-router",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
        "max_tokens": output,
        "stream": stream,
    }


async def send_stream(client: httpx.AsyncClient, gateway: str, payload: dict, request_id: str) -> dict:
    started = time.monotonic()
    ttft = None
    async with client.stream(
        "POST", gateway + "/v1/chat/completions", json=payload, headers={"x-request-id": request_id}
    ) as response:
        worker = response.headers.get("x-router-worker")
        async for chunk in response.aiter_bytes():
            if chunk and ttft is None:
                ttft = (time.monotonic() - started) * 1000
    return {"request_id": request_id, "status": response.status_code, "worker": worker, "client_ttft_ms": ttft}


async def wait_gateway_load(client: httpx.AsyncClient, gateway: str, worker_id: str, target: float) -> float:
    for _ in range(100):
        data = (await client.get(gateway + "/router/workers")).json()["workers"]
        worker = next(item for item in data if item["worker_id"] == worker_id)
        load = float(worker.get("load_proxy") or 0.0)
        if load >= target:
            return load
        await asyncio.sleep(0.1)
    return 0.0


def accuracy(events: list[dict]) -> dict:
    pairs = [(row["predicted_ttft_ms"], row["actual_ttft_ms"]) for row in events if row.get("actual_ttft_ms") is not None]
    errors = [actual - predicted for predicted, actual in pairs]
    absolute = [abs(value) for value in errors]
    percentage = [abs(actual - predicted) / actual for predicted, actual in pairs if actual > 0]
    return {
        "samples": len(pairs),
        "mae_ms": statistics.mean(absolute),
        "rmse_ms": math.sqrt(statistics.mean(value * value for value in errors)),
        "mape": statistics.mean(percentage),
        "bias_ms": statistics.mean(errors),
    }


async def main_async(args) -> int:
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    event_path = Path(args.events)
    async with httpx.AsyncClient(timeout=180, limits=httpx.Limits(max_connections=128)) as client:
        validation = []
        for index, target in enumerate((384, 768, 1536, 3072) * 4):
            payload = body(build_context(tokenizer, target, f"unique-{index}"), "Give a concise answer.", 32)
            validation.append(await send_stream(client, args.gateway, payload, f"phase4-val-{index:03d}"))

        shared = build_context(tokenizer, 2048, "shared-affinity")
        warm = []
        for index in range(4):
            warm.append(await send_stream(client, args.gateway, body(shared, f"Warm suffix {index}.", 16), f"phase4-warm-{index}"))
        preferred = warm[-1]["worker"]
        worker_url = args.worker_a if preferred == "worker_a" else args.worker_b

        pressure_bodies = [
            body(build_context(tokenizer, 256, f"pressure-{index}"), "Produce a detailed analysis.", 128, False)
            for index in range(64)
        ]
        pressure_tasks = [asyncio.create_task(client.post(worker_url + "/v1/chat/completions", json=payload)) for payload in pressure_bodies]
        observed_load = await wait_gateway_load(client, args.gateway, preferred, 48)
        probe = await send_stream(client, args.gateway, body(shared, "Probe suffix under load.", 16), "phase4-loaded-probe")
        pressure_results = await asyncio.gather(*pressure_tasks, return_exceptions=True)

    events = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines() if line]
    validation_events = [row for row in events if row["request_id"].startswith("phase4-val-")]
    probe_event = next(row for row in events if row["request_id"] == "phase4-loaded-probe")
    summary = {
        "status": "VALID" if all(row["status"] == 200 for row in validation + warm + [probe]) else "INVALID",
        "held_out_prediction_accuracy": accuracy(validation_events),
        "affinity_preferred_worker": preferred,
        "gateway_observed_preferred_worker_load": observed_load,
        "loaded_probe_selected_worker": probe["worker"],
        "chose_cache_miss_worker": probe["worker"] != preferred,
        "loaded_probe_candidate_scores": probe_event["candidate_scores"],
        "loaded_probe_candidate_predictions": probe_event["candidate_predictions"],
        "pressure_requests": len(pressure_results),
        "pressure_successes": sum(isinstance(item, httpx.Response) and item.is_success for item in pressure_results),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["status"] == "VALID" and observed_load >= 48 else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="${MODEL_PATH}")
    parser.add_argument("--gateway", default="http://127.0.0.1:30500")
    parser.add_argument("--worker-a", default="http://127.0.0.1:30501")
    parser.add_argument("--worker-b", default="http://127.0.0.1:30502")
    parser.add_argument("--events", default="artifacts/phase4/events_hybrid.jsonl")
    parser.add_argument("--output", default="results/phase4/hybrid_validation.json")
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__":
    main()

