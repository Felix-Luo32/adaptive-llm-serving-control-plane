from __future__ import annotations

import json
import time
import uuid
from collections import Counter, deque
from dataclasses import asdict
from typing import AsyncIterator

import httpx
from fastapi import HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from .config import RouterConfig, SLOConfig
from .admission import decide_admission
from .eventlog import JsonlEventLogger
from .metrics import RouterMetrics
from .prefix import AffinityTable, PrefixFingerprinter
from .predictor import LatencyPredictor
from .policies.hybrid_slo_kv import HybridPolicy
from .policies.base import RouteContext
from .policies.least_load import LeastLoadPolicy
from .policies.prefix_affinity import PrefixAffinityPolicy
from .policies.round_robin import RoundRobinPolicy
from .worker_registry import WorkerRegistry


HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
}


def filtered_headers(headers: httpx.Headers, *, response: bool = False) -> dict[str, str]:
    blocked = HOP_BY_HOP - ({"content-length"} if response else set())
    return {key: value for key, value in headers.items() if key.lower() not in blocked}


class GatewayService:
    def __init__(
        self,
        config: RouterConfig,
        registry: WorkerRegistry,
        client: httpx.AsyncClient,
        events: JsonlEventLogger,
        metrics: RouterMetrics,
        fingerprinter: PrefixFingerprinter,
        affinity: AffinityTable,
        predictor: LatencyPredictor,
    ):
        self.config = config
        self.registry = registry
        self.client = client
        self.events = events
        self.metrics = metrics
        self.fingerprinter = fingerprinter
        self.affinity = affinity
        self.predictor = predictor
        self._arrival_timestamps: deque[float] = deque()
        self._recent_prefixes: deque[str | None] = deque(maxlen=32)
        self._recent_ttft_ms: deque[float] = deque(maxlen=32)
        self.policies = {
            "round_robin": RoundRobinPolicy(),
            "least_load": LeastLoadPolicy(),
            "prefix_affinity": PrefixAffinityPolicy(affinity),
            "hybrid": HybridPolicy(affinity, predictor, config.hybrid_weights),
        }
        if config.policy not in self.policies:
            raise ValueError(f"unsupported policy {config.policy!r}")
        self.policy = self.policies[config.policy]
        self.learned_controller = None
        if config.learned.get("enabled"):
            from .learned_controller import LearnedPolicyController
            self.learned_controller = LearnedPolicyController(config.learned)

    async def initial_probe(self) -> None:
        for worker in self.registry.all():
            ok = False
            try:
                response = await self.client.get(worker.base_url + "/health", timeout=self.config.health.timeout_s)
                ok = response.is_success
            except httpx.HTTPError:
                pass
            await self.registry.record_probe(worker.worker_id, ok)
            self.metrics.worker_healthy.labels(worker.worker_id).set(1 if self.registry.get(worker.worker_id).healthy else 0)

    async def handle_chat(self, request: Request):
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        body = await request.body()
        try:
            envelope = json.loads(body)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="invalid JSON body") from exc
        if not isinstance(envelope, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")
        stream = envelope.get("stream") is True
        messages = envelope.get("messages") if isinstance(envelope.get("messages"), list) else []
        prefix_hash, stable_prefix_tokens = self.fingerprinter.fingerprint(messages)
        input_tokens = self.fingerprinter.count_tokens(messages)
        decision_monotonic = time.monotonic()
        while self._arrival_timestamps and self._arrival_timestamps[0] < decision_monotonic - 1.0:
            self._arrival_timestamps.popleft()
        arrival_rate_1s = float(len(self._arrival_timestamps))
        prefix_counts = Counter(value for value in self._recent_prefixes if value)
        prefix_reuse_ratio_32 = sum(count - 1 for count in prefix_counts.values() if count > 1) / max(1, len(self._recent_prefixes))
        prefix_popularity_32 = prefix_counts.get(prefix_hash, 0) / max(1, len(self._recent_prefixes)) if prefix_hash else 0.0
        self._arrival_timestamps.append(decision_monotonic)
        self._recent_prefixes.append(prefix_hash)
        recent_ttft_p95_ms = 0.0
        if self._recent_ttft_ms:
            ordered_ttft = sorted(self._recent_ttft_ms)
            recent_ttft_p95_ms = ordered_ttft[min(len(ordered_ttft) - 1, max(0, int(0.95 * len(ordered_ttft))))]
        context = RouteContext(
            request_id=request_id,
            prefix_hash=prefix_hash,
            input_tokens=input_tokens,
            output_tokens=int(envelope.get("max_tokens") or 0),
        )
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_BY_HOP}
        headers["x-request-id"] = request_id
        attempted_workers: set[str] = set()
        last_error: httpx.HTTPError | None = None
        for attempt in range(max(1, self.config.retry.max_attempts)):
            candidates = [worker for worker in self.registry.healthy() if worker.worker_id not in attempted_workers]
            executed_policy = self.policy
            learned_meta = None
            if self.learned_controller is not None and candidates:
                from src.features import decision_features, meta_vectorize
                learned_features = decision_features(
                    input_tokens=input_tokens,
                    max_output_tokens=context.output_tokens,
                    stable_prefix_tokens=stable_prefix_tokens,
                    affinities=[self.affinity.score(prefix_hash, candidate.worker_id) for candidate in candidates],
                    arrival_rate_1s=arrival_rate_1s,
                    prefix_reuse_ratio_32=prefix_reuse_ratio_32,
                    prefix_popularity_32=prefix_popularity_32,
                    worker_rows=[candidate.public_dict() for candidate in candidates],
                    recent_ttft_p95_ms=recent_ttft_p95_ms,
                )
                learned_features = self.learned_controller.augment(learned_features)
                learned_meta = self.learned_controller.choose(
                    request_id, meta_vectorize(learned_features), len(candidates)
                )
                learned_meta["context"] = learned_features
                executed_policy = self.policies[learned_meta["action"]]
            try:
                decision = executed_policy.choose(candidates, context)
            except LookupError as exc:
                if last_error is not None:
                    raise HTTPException(status_code=502, detail="all retry candidates failed before response headers") from last_error
                raise HTTPException(status_code=503, detail="no healthy workers") from exc
            worker = decision.worker
            self.metrics.decisions.labels(decision.reason).inc()
            if decision.reason == "estimated_prefix_affinity":
                self.metrics.prefix_affinity.labels(worker.worker_id).inc()
            route_meta = {
                "attempt": attempt + 1,
                "executed_policy": executed_policy.name,
                "base_policy": self.policy.name,
                "learned": learned_meta,
                "prefix_hash": prefix_hash,
                "stable_prefix_tokens": stable_prefix_tokens,
                "input_tokens": input_tokens,
                "max_output_tokens": context.output_tokens,
                "decision_timestamp_unix_s": time.time(),
                "arrival_rate_1s": arrival_rate_1s,
                "prefix_reuse_ratio_32": prefix_reuse_ratio_32,
                "prefix_popularity_32": prefix_popularity_32,
                "recent_ttft_p95_ms": recent_ttft_p95_ms,
                "candidate_runtime": {
                    candidate.worker_id: {
                        "healthy": candidate.healthy,
                        "active_requests": candidate.active_requests,
                        "running_requests": candidate.running_requests,
                        "waiting_requests": candidate.waiting_requests,
                        "estimated_kv_pressure": candidate.estimated_kv_pressure,
                        "error_rate": candidate.error_rate,
                        "load_proxy": candidate.load_proxy,
                        "last_metrics_ts": candidate.last_metrics_ts,
                    }
                    for candidate in candidates
                },
                "affinity_score": decision.affinity_scores.get(worker.worker_id, 0.0),
                "affinity_scores": decision.affinity_scores,
                "candidate_predictions": {
                    worker_id: asdict(prediction) for worker_id, prediction in decision.predictions.items()
                },
                "predicted_ttft_ms": (
                    decision.predictions[worker.worker_id].ttft_ms
                    if worker.worker_id in decision.predictions else None
                ),
                "predicted_tpot_ms": (
                    decision.predictions[worker.worker_id].tpot_ms
                    if worker.worker_id in decision.predictions else None
                ),
            }
            admission_config = self.config.slo if executed_policy.name == "hybrid" else SLOConfig(enabled=False)
            admission = decide_admission(list(decision.predictions.values()), admission_config)
            if not admission.admitted:
                self.metrics.rejections.inc()
                await self.events.write({
                    "request_id": request_id,
                    "policy": executed_policy.name,
                    "worker": worker.worker_id,
                    "routing_reason": decision.reason,
                    "candidate_scores": decision.scores,
                    "admission_reason": admission.reason,
                    "status": "rejected",
                    "timestamp_unix_s": time.time(),
                    **route_meta,
                })
                raise HTTPException(
                    status_code=self.config.slo.reject_status,
                    detail={"reason": admission.reason, "request_id": request_id},
                    headers={"x-request-id": request_id, "x-router-rejection": admission.reason},
                )
            await self.registry.request_started(worker.worker_id)
            self.metrics.active.labels(worker.worker_id).inc()
            started = time.monotonic()
            upstream_request = self.client.build_request(
                "POST", worker.base_url + "/v1/chat/completions", content=body, headers=headers
            )
            try:
                # Always stop at response headers. Only failures before this point
                # are eligible for retry; body/SSE failures may follow generation.
                upstream = await self.client.send(upstream_request, stream=True)
            except httpx.HTTPError as exc:
                last_error = exc
                attempted_workers.add(worker.worker_id)
                await self._finish(
                    worker.worker_id, request_id, started, "transport_error_before_headers", None,
                    False, decision.reason, decision.scores, route_meta
                )
                _, after = await self.registry.record_probe(worker.worker_id, False)
                self.metrics.worker_healthy.labels(worker.worker_id).set(1 if after else 0)
                if attempt + 1 < max(1, self.config.retry.max_attempts):
                    self.metrics.retries.inc()
                    continue
                raise HTTPException(status_code=502, detail="selected worker transport failure before response headers") from exc

            response_headers = filtered_headers(upstream.headers, response=True)
            response_headers["x-request-id"] = request_id
            response_headers["x-router-worker"] = worker.worker_id
            response_headers["x-router-policy"] = executed_policy.name
            if stream:
                return StreamingResponse(
                    self._stream(upstream, worker.worker_id, request_id, started, decision.reason, decision.scores, route_meta),
                    status_code=upstream.status_code,
                    headers=response_headers,
                    media_type=upstream.headers.get("content-type", "text/event-stream"),
                )
            try:
                payload = await upstream.aread()
            except httpx.HTTPError as exc:
                await upstream.aclose()
                await self._finish(
                    worker.worker_id, request_id, started, "body_transport_error_after_headers", None,
                    False, decision.reason, decision.scores, route_meta
                )
                raise HTTPException(status_code=502, detail="worker response body failed after headers; not retried") from exc
            await upstream.aclose()
            success = upstream.is_success
            await self._finish(
                worker.worker_id, request_id, started, str(upstream.status_code), None,
                success, decision.reason, decision.scores, route_meta
            )
            return Response(content=payload, status_code=upstream.status_code, headers=response_headers)
        raise HTTPException(status_code=502, detail="retry attempts exhausted")

    async def _stream(
        self,
        upstream: httpx.Response,
        worker_id: str,
        request_id: str,
        started: float,
        routing_reason: str,
        scores: dict[str, float],
        route_meta: dict,
    ) -> AsyncIterator[bytes]:
        ttft_s: float | None = None
        success = False
        status = str(upstream.status_code)
        try:
            async for chunk in upstream.aiter_raw():
                if chunk and ttft_s is None:
                    ttft_s = time.monotonic() - started
                    self.metrics.ttft.observe(ttft_s)
                yield chunk
            success = upstream.is_success
        except httpx.HTTPError:
            status = "stream_transport_error"
            raise
        finally:
            await upstream.aclose()
            await self._finish(worker_id, request_id, started, status, ttft_s, success, routing_reason, scores, route_meta)

    async def _finish(
        self,
        worker_id: str,
        request_id: str,
        started: float,
        status: str,
        ttft_s: float | None,
        success: bool,
        routing_reason: str,
        scores: dict[str, float],
        route_meta: dict,
    ) -> None:
        elapsed = time.monotonic() - started
        await self.registry.request_finished(worker_id, success)
        self.metrics.active.labels(worker_id).dec()
        self.metrics.latency.observe(elapsed)
        self.metrics.requests.labels(route_meta.get("executed_policy", self.policy.name), worker_id, status).inc()
        if success:
            self.affinity.record(route_meta.get("prefix_hash"), worker_id)
        if ttft_s is not None:
            self._recent_ttft_ms.append(ttft_s * 1000.0)
        event = {
            "request_id": request_id,
            "policy": route_meta.get("executed_policy", self.policy.name),
            "worker": worker_id,
            "routing_reason": routing_reason,
            "candidate_scores": scores,
            "selected_load_proxy": self.registry.get(worker_id).load_proxy,
            "actual_ttft_ms": None if ttft_s is None else round(ttft_s * 1000, 3),
            "actual_e2e_ms": round(elapsed * 1000, 3),
            "status": "success" if success else status,
            "admission_reason": "admitted",
            "timestamp_unix_s": time.time(),
        }
        event.update(route_meta)
        await self.events.write(event)
