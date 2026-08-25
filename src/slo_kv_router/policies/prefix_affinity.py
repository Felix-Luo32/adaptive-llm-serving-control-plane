from __future__ import annotations

from .base import RouteContext, RouteDecision, require_workers
from ..prefix import AffinityTable, rendezvous_order
from ..worker_registry import WorkerState


class PrefixAffinityPolicy:
    name = "prefix_affinity"

    def __init__(self, affinity: AffinityTable):
        self.affinity = affinity

    def choose(self, workers: list[WorkerState], context: RouteContext) -> RouteDecision:
        require_workers(workers)
        if not context.prefix_hash:
            worker = min(workers, key=lambda w: (w.load_proxy, w.worker_id))
            return RouteDecision(worker, "short_prefix_fallback_least_load")
        by_id = {w.worker_id: w for w in workers}
        ordered = rendezvous_order(context.prefix_hash, list(by_id))
        affinity_scores = {wid: self.affinity.score(context.prefix_hash, wid) for wid in by_id}
        resident = max(affinity_scores, key=affinity_scores.get)
        chosen_id = resident if affinity_scores[resident] > 0 else ordered[0]
        return RouteDecision(by_id[chosen_id], "estimated_prefix_affinity", affinity_scores=affinity_scores)

