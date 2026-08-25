from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import httpx


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] if lo == hi else values[lo] + (values[hi] - values[lo]) * (pos - lo)


def metric(text, name):
    pattern = re.compile(r"^" + re.escape(name) + r"(?:\{[^}]*\})?\s+([-+0-9.eE]+)$", re.MULTILINE)
    return sum(float(value) for value in pattern.findall(text))


async def snapshot(client, url):
    text = (await client.get(url + "/metrics")).text
    return {
        "queries": metric(text, "vllm:prefix_cache_queries_total"),
        "hits": metric(text, "vllm:prefix_cache_hits_total"),
    }


async def issue(client, gateway, row, run_start, semaphore, run_id):
    await asyncio.sleep(max(0, run_start + row["arrival_s"] - time.monotonic()))
    async with semaphore:
        started = time.monotonic()
        ttft = None
        usage = {}
        status = 0
        worker = None
        rejection = None
        error = None
        try:
            async with client.stream(
                "POST", gateway + "/v1/chat/completions", json=row["body"],
                headers={"x-request-id": f"{run_id}-{row['request_id']}"},
            ) as response:
                status = response.status_code
                worker = response.headers.get("x-router-worker")
                rejection = response.headers.get("x-router-rejection")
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
        except Exception as exc:
            error = type(exc).__name__ + ":" + str(exc)
        e2e = (time.monotonic() - started) * 1000
        completion = int(usage.get("completion_tokens") or 0)
        tpot = (e2e - ttft) / max(1, completion - 1) if ttft is not None and completion > 1 else None
        return {
            "request_id": row["request_id"], "prefix_group": row.get("prefix_group"),
            "status": status, "worker": worker, "rejection": rejection, "error": error,
            "prompt_tokens": int(usage.get("prompt_tokens") or 0), "completion_tokens": completion,
            "ttft_ms": ttft, "tpot_ms": tpot, "e2e_ms": e2e,
        }


async def run(args):
    rows = [json.loads(line) for line in Path(args.workload).read_text(encoding="utf-8").splitlines() if line]
    semaphore = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=128)) as client:
        before = {"a": await snapshot(client, args.worker_a), "b": await snapshot(client, args.worker_b)}
        gateway_before = (await client.get(args.gateway + "/metrics")).text
        began = time.monotonic()
        results = await asyncio.gather(*(issue(client, args.gateway, row, began, semaphore, args.run_id) for row in rows))
        elapsed = time.monotonic() - began
        after = {"a": await snapshot(client, args.worker_a), "b": await snapshot(client, args.worker_b)}
        gateway_after = (await client.get(args.gateway + "/metrics")).text
    successful = [row for row in results if row["status"] == 200 and row["error"] is None]
    good = [row for row in successful if row["ttft_ms"] is not None and row["tpot_ms"] is not None and row["ttft_ms"] <= args.ttft_slo_ms and row["tpot_ms"] <= args.tpot_slo_ms]
    dist = Counter(row["worker"] for row in successful)
    loads = [dist.get("worker_a", 0), dist.get("worker_b", 0)]
    mean_load = statistics.mean(loads)
    groups = defaultdict(Counter)
    for row in successful:
        groups[str(row["prefix_group"])][row["worker"]] += 1
    consistency = sum(max(group.values()) for group in groups.values()) / len(successful) if successful else 0
    query_delta = sum(after[w]["queries"] - before[w]["queries"] for w in before)
    hit_delta = sum(after[w]["hits"] - before[w]["hits"] for w in before)
    def q(field):
        values = [row[field] for row in successful if row[field] is not None]
        return {"p50": percentile(values, .5), "p95": percentile(values, .95), "p99": percentile(values, .99)}
    summary = {
        "status": "VALID" if len(results) == len(rows) else "INVALID",
        "policy": args.policy, "workload": args.workload_name, "run": args.run_id,
        "requests": len(results), "successes": len(successful), "failures": len(results) - len(successful),
        "rejections": sum(row["status"] in (429, 503) for row in results),
        "retry_delta": metric(gateway_after, "router_retries_total") - metric(gateway_before, "router_retries_total"),
        "elapsed_s": elapsed, "request_throughput_rps": len(results) / elapsed,
        "output_token_throughput": sum(row["completion_tokens"] for row in successful) / elapsed,
        "ttft_ms": q("ttft_ms"), "tpot_ms": q("tpot_ms"), "e2e_ms": q("e2e_ms"),
        "goodput_rps": len(good) / elapsed, "slo_attainment": len(good) / len(results),
        "worker_distribution": dict(dist), "worker_load_max_minus_min": max(loads) - min(loads),
        "worker_load_cv": statistics.pstdev(loads) / mean_load if mean_load else None,
        "prefix_group_consistency": consistency,
        "prefix_cache_query_tokens_delta": query_delta, "prefix_cache_hit_tokens_delta": hit_delta,
        "prefix_cache_hit_ratio": hit_delta / query_delta if query_delta else None,
    }
    Path(args.raw_output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.raw_output).write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in results), encoding="utf-8")
    Path(args.summary_output).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", required=True); parser.add_argument("--workload-name", required=True)
    parser.add_argument("--workload", required=True); parser.add_argument("--run-id", required=True)
    parser.add_argument("--raw-output", required=True); parser.add_argument("--summary-output", required=True)
    parser.add_argument("--gateway", default="http://127.0.0.1:30500")
    parser.add_argument("--worker-a", default="http://127.0.0.1:30501"); parser.add_argument("--worker-b", default="http://127.0.0.1:30502")
    parser.add_argument("--concurrency", type=int, default=64); parser.add_argument("--ttft-slo-ms", type=float, default=523); parser.add_argument("--tpot-slo-ms", type=float, default=32)
    raise SystemExit(asyncio.run(run(parser.parse_args())))


if __name__ == "__main__": main()
