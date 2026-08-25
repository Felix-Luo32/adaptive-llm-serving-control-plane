from __future__ import annotations

from .base import RouteContext, RouteDecision, require_workers
from ..worker_registry import WorkerState


class LeastLoadPolicy:
    name = "least_load"

    def choose(self, workers: list[WorkerState], context: RouteContext) -> RouteDecision:
        require_workers(workers)
        worker = min(workers, key=lambda w: (w.load_proxy, w.error_rate, w.worker_id))
        scores = {w.worker_id: w.load_proxy for w in workers}
        source = worker.telemetry_sources.get("running_requests", "gateway_active_requests")
        return RouteDecision(worker, f"least_load:{source}", scores)

