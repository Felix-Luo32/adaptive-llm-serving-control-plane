from __future__ import annotations

from .base import RouteContext, RouteDecision, require_workers
from ..prefix import AffinityTable
from ..predictor import LatencyPredictor
from ..worker_registry import WorkerState


class HybridPolicy:
    name = "hybrid"

    def __init__(self, affinity: AffinityTable, predictor: LatencyPredictor, weights: dict[str, float]):
        self.affinity = affinity
        self.predictor = predictor
        self.weights = weights

    def choose(self, workers: list[WorkerState], context: RouteContext) -> RouteDecision:
        require_workers(workers)
        scores: dict[str, float] = {}
        predictions = {}
        affinities = {}
        for worker in workers:
            affinity = self.affinity.score(context.prefix_hash, worker.worker_id)
            prediction = self.predictor.predict(context.input_tokens, context.output_tokens, worker.load_proxy, affinity)
            coefficients = self.predictor.coefficients
            queue_cost = max(0.0, worker.load_proxy) * coefficients.queue_delay_per_request_ms
            prefill_cost = coefficients.prefill_intercept_ms + max(0, context.input_tokens) * coefficients.prefill_ms_per_token
            decode_cost = prediction.tpot_ms * context.output_tokens
            affinity_benefit = prefill_cost * coefficients.affinity_prefill_discount * affinity
            error_cost = worker.error_rate
            score = (
                self.weights["queue"] * queue_cost
                + self.weights["prefill"] * prefill_cost
                + self.weights["decode"] * decode_cost
                - self.weights["affinity"] * affinity_benefit
                + self.weights["error"] * error_cost
            )
            scores[worker.worker_id] = score
            predictions[worker.worker_id] = prediction
            affinities[worker.worker_id] = affinity
        worker = min(workers, key=lambda w: (scores[w.worker_id], w.worker_id))
        return RouteDecision(worker, "minimum_hybrid_slo_kv_score", scores, predictions, affinities)
