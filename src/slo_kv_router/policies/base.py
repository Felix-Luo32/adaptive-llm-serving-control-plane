from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from ..worker_registry import WorkerState


@dataclass(frozen=True)
class RouteContext:
    request_id: str
    prefix_hash: str | None
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class RouteDecision:
    worker: WorkerState
    reason: str
    scores: dict[str, float] = field(default_factory=dict)
    predictions: dict[str, object] = field(default_factory=dict)
    affinity_scores: dict[str, float] = field(default_factory=dict)


class Policy(Protocol):
    name: str
    def choose(self, workers: list[WorkerState], context: RouteContext) -> RouteDecision: ...


def require_workers(workers: list[WorkerState]) -> None:
    if not workers:
        raise LookupError("no healthy workers")

