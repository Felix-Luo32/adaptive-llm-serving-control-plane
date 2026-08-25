from __future__ import annotations

import itertools

from .base import RouteContext, RouteDecision, require_workers
from ..worker_registry import WorkerState


class RoundRobinPolicy:
    name = "round_robin"

    def __init__(self):
        self._counter = itertools.count()

    def choose(self, workers: list[WorkerState], context: RouteContext) -> RouteDecision:
        require_workers(workers)
        ordered = sorted(workers, key=lambda w: w.worker_id)
        worker = ordered[next(self._counter) % len(ordered)]
        return RouteDecision(worker, "round_robin")

