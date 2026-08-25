from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import time
from pathlib import Path

import httpx
from transformers import AutoTokenizer


RUNNING = re.compile(r'^vllm:num_requests_running\{[^}]*\}\s+([0-9.eE+-]+)$', re.MULTILINE)


def context_for_tokens(tokenizer, target: int, marker: str) -> str:
    content = f"Calibration marker {marker}. "
    sentence = "This is synthetic independent calibration context for an LLM serving latency model. "
    while len(tokenizer.apply_chat_template([{"role": "system", "content": content}], tokenize=True, add_generation_prompt=False)) < target:
        content += sentence
    return content


async def measure(client: httpx.AsyncClient, url: str, body: dict, label: str) -> dict:
    started = time.monotonic()
    ttft = None
    usage = {}
    status = 0
    async with client.stream("POST", url + "/v1/chat/completions", json=body) as response:
        status = response.status_code
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                continue
            if ttft is None:
                ttft = (time.monotonic() - started) * 1000
            try:
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
            except json.JSONDecodeError:
                pass
    e2e = (time.monotonic() - started) * 1000
    completion = int(usage.get("completion_tokens") or body["max_tokens"])
    return {
        "label": label,
        "status": status,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": completion,
        "ttft_ms": ttft,
        "e2e_ms": e2e,
        "tpot_ms": (e2e - ttft) / max(1, completion - 1) if ttft is not None else None,
    }


def request_body(system: str, user: str, output: int = 32) -> dict:
    return {
        "model": "qwen3-32b-fp8-slo-router",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0,
        "max_tokens": output,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


async def wait_running(client: httpx.AsyncClient, base: str, target: int) -> float:
    for _ in range(100):
        text = (await client.get(base + "/metrics")).text
        match = RUNNING.search(text)
        running = float(match.group(1)) if match else 0.0
        if running >= target:
            return running
        await asyncio.sleep(0.1)
    return 0.0


def linear_fit(rows: list[dict]) -> tuple[float, float]:
    xs = [row["prompt_tokens"] for row in rows]
    ys = [row["ttft_ms"] for row in rows]
    x_mean, y_mean = statistics.mean(xs), statistics.mean(ys)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator
    return max(0.0, y_mean - slope * x_mean), max(0.0, slope)


async def main_async(args) -> int:
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    rows = []
    async with httpx.AsyncClient(timeout=180) as client:
        for target in (256, 512, 1024, 2048, 4096):
            for repeat in range(3):
                system = context_for_tokens(tokenizer, target, f"sequential-{target}-{repeat}")
                rows.append(await measure(client, args.worker, request_body(system, "Give one short answer."), f"sequential-{target}-{repeat}"))

        affinity_pairs = []
        for group in range(3):
            system = context_for_tokens(tokenizer, 2048, f"affinity-{group}")
            miss = await measure(client, args.worker, request_body(system, "First suffix."), f"affinity-{group}-miss")
            hit = await measure(client, args.worker, request_body(system, "Second suffix."), f"affinity-{group}-hit")
            rows.extend((miss, hit))
            affinity_pairs.append((miss, hit))

        loaded_rows = []
        for load in (2, 4):
            background_bodies = []
            for i in range(load):
                background_body = request_body(
                    context_for_tokens(tokenizer, 512, f"background-{load}-{i}"), "Analyze at length.", 512
                )
                background_body["stream"] = False
                background_body.pop("stream_options", None)
                background_bodies.append(background_body)
            background = [
                asyncio.create_task(client.post(
                    args.worker + "/v1/chat/completions",
                    json=background_body,
                )) for background_body in background_bodies
            ]
            observed = await wait_running(client, args.worker, load)
            probe = await measure(
                client,
                args.worker,
                request_body(context_for_tokens(tokenizer, 512, f"loaded-probe-{load}"), "Short answer."),
                f"loaded-{load}",
            )
            probe["observed_load"] = observed
            rows.append(probe)
            loaded_rows.append(probe)
            await asyncio.gather(*background)

    sequential = [row for row in rows if row["label"].startswith("sequential")]
    intercept, token_slope = linear_fit(sequential)
    base_512_ttft = statistics.median(row["ttft_ms"] for row in sequential if "sequential-512-" in row["label"])
    base_tpot = statistics.median(row["tpot_ms"] for row in sequential)
    queue_slopes = [max(0.0, row["ttft_ms"] - base_512_ttft) / row["observed_load"] for row in loaded_rows]
    tpot_slopes = [max(0.0, row["tpot_ms"] - base_tpot) / row["observed_load"] for row in loaded_rows]
    discounts = [max(0.0, min(0.9, 1.0 - hit["ttft_ms"] / miss["ttft_ms"])) for miss, hit in affinity_pairs]
    coefficients = {
        "queue_delay_per_request_ms": statistics.median(queue_slopes),
        "prefill_intercept_ms": intercept,
        "prefill_ms_per_token": token_slope,
        "affinity_prefill_discount": statistics.median(discounts),
        "tpot_base_ms": base_tpot,
        "tpot_load_slope_ms": statistics.median(tpot_slopes),
        "provenance": "phase4_separate_calibration_trace_2026-08-19",
    }
    Path(args.rows_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.rows_output).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    Path(args.coefficients_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.coefficients_output).write_text(json.dumps(coefficients, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {"status": "VALID", "rows": len(rows), "coefficients": coefficients}
    Path(args.summary_output).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0 if all(row["status"] == 200 for row in rows) else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="${MODEL_PATH}")
    parser.add_argument("--worker", default="http://127.0.0.1:30501")
    parser.add_argument("--rows-output", default="artifacts/phase4/calibration_rows.jsonl")
    parser.add_argument("--coefficients-output", default="results/phase4/predictor_coefficients.json")
    parser.add_argument("--summary-output", default="artifacts/phase4/calibration_summary.json")
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__":
    main()
