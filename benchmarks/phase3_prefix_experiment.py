from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx


def metric_value(text: str, name: str) -> float:
    pattern = re.compile(rf"^{re.escape(name)}\{{[^}}]*\}}\s+([-+0-9.eE]+)$", re.MULTILINE)
    return sum(float(match) for match in pattern.findall(text))


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


async def worker_counters(client: httpx.AsyncClient, base_url: str) -> dict[str, float]:
    text = (await client.get(base_url + "/metrics")).text
    return {
        "queries": metric_value(text, "vllm:prefix_cache_queries_total"),
        "hits": metric_value(text, "vllm:prefix_cache_hits_total"),
    }


async def main_async(args) -> int:
    rows = [json.loads(line) for line in Path(args.workload).read_text(encoding="utf-8").splitlines() if line]
    start = time.monotonic()
    semaphore = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=180) as client:
        before = {
            "worker_a": await worker_counters(client, args.worker_a),
            "worker_b": await worker_counters(client, args.worker_b),
        }

        async def issue(row: dict) -> dict:
            await asyncio.sleep(max(0.0, start + row["arrival_s"] - time.monotonic()))
            async with semaphore:
                began = time.monotonic()
                ttft = None
                status = 0
                worker = None
                error = None
                try:
                    async with client.stream(
                        "POST",
                        args.gateway + "/v1/chat/completions",
                        json=row["body"],
                        headers={"x-request-id": row["request_id"]},
                    ) as response:
                        status = response.status_code
                        worker = response.headers.get("x-router-worker")
                        async for chunk in response.aiter_bytes():
                            if chunk and ttft is None:
                                ttft = (time.monotonic() - began) * 1000
                except Exception as exc:
                    error = type(exc).__name__ + ":" + str(exc)
                return {
                    "request_id": row["request_id"],
                    "prefix_group": row["prefix_group"],
                    "worker": worker,
                    "status": status,
                    "ttft_ms": None if ttft is None else round(ttft, 3),
                    "e2e_ms": round((time.monotonic() - began) * 1000, 3),
                    "error": error,
                }

        results = await asyncio.gather(*(issue(row) for row in rows))
        after = {
            "worker_a": await worker_counters(client, args.worker_a),
            "worker_b": await worker_counters(client, args.worker_b),
        }

    raw_target = Path(args.raw_output)
    raw_target.parent.mkdir(parents=True, exist_ok=True)
    raw_target.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in results), encoding="utf-8")
    successful = [row for row in results if row["status"] == 200 and row["error"] is None]
    distribution = Counter(row["worker"] for row in successful)
    by_group = defaultdict(Counter)
    for row in successful:
        by_group[row["prefix_group"]][row["worker"]] += 1
    affinity_consistent = sum(max(counts.values()) for counts in by_group.values()) / len(successful) if successful else 0
    query_delta = sum(after[w]["queries"] - before[w]["queries"] for w in before)
    hit_delta = sum(after[w]["hits"] - before[w]["hits"] for w in before)
    ttfts = [row["ttft_ms"] for row in successful if row["ttft_ms"] is not None]
    summary = {
        "status": "VALID" if len(successful) == len(results) else "INVALID",
        "policy": args.policy,
        "requests": len(results),
        "successes": len(successful),
        "worker_distribution": dict(distribution),
        "group_affinity_consistency": affinity_consistent,
        "prefix_cache_query_tokens_delta": query_delta,
        "prefix_cache_hit_tokens_delta": hit_delta,
        "prefix_cache_hit_ratio": hit_delta / query_delta if query_delta else None,
        "ttft_ms": {"p50": percentile(ttfts, 0.5), "p95": percentile(ttfts, 0.95), "p99": percentile(ttfts, 0.99)},
        "elapsed_s": time.monotonic() - start,
    }
    target = Path(args.summary_output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["status"] == "VALID" else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True)
    parser.add_argument("--workload", default="workloads/high_reuse_phase3.jsonl")
    parser.add_argument("--gateway", default="http://127.0.0.1:30500")
    parser.add_argument("--worker-a", default="http://127.0.0.1:30501")
    parser.add_argument("--worker-b", default="http://127.0.0.1:30502")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--raw-output", required=True)
    parser.add_argument("--summary-output", required=True)
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__":
    main()

