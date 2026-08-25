from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

import httpx


async def run_one(client: httpx.AsyncClient, url: str, index: int, stream: bool) -> dict:
    body = {
        "model": "qwen3-32b-fp8-slo-router",
        "messages": [{"role": "user", "content": f"Return the integer {index}."}],
        "temperature": 0,
        "max_tokens": 8,
        "stream": stream,
    }
    started = time.monotonic()
    if stream:
        chunks = []
        async with client.stream("POST", url, json=body, headers={"x-request-id": f"phase1-{index:03d}"}) as response:
            async for chunk in response.aiter_bytes():
                chunks.append(chunk)
            payload_ok = b"[DONE]" in b"".join(chunks)
    else:
        response = await client.post(url, json=body, headers={"x-request-id": f"phase1-{index:03d}"})
        payload_ok = bool(response.json().get("choices")) if response.is_success else False
    return {
        "index": index,
        "status_code": response.status_code,
        "worker": response.headers.get("x-router-worker"),
        "request_id": response.headers.get("x-request-id"),
        "stream": stream,
        "payload_ok": payload_ok,
        "latency_ms": round((time.monotonic() - started) * 1000, 3),
    }


async def main_async(args) -> int:
    semaphore = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=180) as client:
        async def guarded(index: int):
            async with semaphore:
                return await run_one(client, args.url, index, args.stream_every > 0 and index % args.stream_every == 0)
        rows = await asyncio.gather(*(guarded(i) for i in range(args.requests)))
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    successes = [row for row in rows if row["status_code"] == 200 and row["payload_ok"]]
    distribution = Counter(row["worker"] for row in successes)
    summary = {"requests": len(rows), "successes": len(successes), "worker_distribution": dict(distribution)}
    print(json.dumps(summary, sort_keys=True))
    return 0 if len(successes) == len(rows) else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:30500/v1/chat/completions")
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--stream-every", type=int, default=4)
    parser.add_argument("--output", default="results/phase1/gateway_smoke.jsonl")
    raise SystemExit(asyncio.run(main_async(parser.parse_args())))


if __name__ == "__main__":
    main()

