from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class WorkerConfig:
    worker_id: str
    base_url: str
    health_path: str = "/health"
    metrics_path: str = "/metrics"


@dataclass(frozen=True)
class HealthConfig:
    poll_interval_s: float = 2.0
    timeout_s: float = 1.0
    unhealthy_after_failures: int = 2
    healthy_after_successes: int = 2
    circuit_open_s: float = 5.0


@dataclass(frozen=True)
class PrefixConfig:
    min_prefix_tokens: int = 64
    fingerprint_tokens: int = 2048
    affinity_ttl_s: float = 300.0
    tokenizer_path: str | None = None


@dataclass(frozen=True)
class PredictorConfig:
    artifact_path: str | None = None
    queue_delay_per_request_ms: float = 0.0
    prefill_intercept_ms: float = 0.0
    prefill_ms_per_token: float = 0.0
    affinity_prefill_discount: float = 0.0
    tpot_base_ms: float = 0.0
    tpot_load_slope_ms: float = 0.0


@dataclass(frozen=True)
class SLOConfig:
    enabled: bool = False
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    reject_status: int = 503


@dataclass(frozen=True)
class RetryConfig:
    max_attempts: int = 1
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 600.0


@dataclass(frozen=True)
class RouterConfig:
    policy: str
    workers: tuple[WorkerConfig, ...]
    health: HealthConfig = field(default_factory=HealthConfig)
    prefix: PrefixConfig = field(default_factory=PrefixConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    slo: SLOConfig = field(default_factory=SLOConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)
    event_log: str = "artifacts/runtime/events.jsonl"
    hybrid_weights: dict[str, float] = field(default_factory=lambda: {
        "queue": 1.0,
        "prefill": 1.0,
        "decode": 1.0,
        "affinity": 1.0,
        "error": 1.0,
    })
    learned: dict[str, Any] = field(default_factory=dict)


def _make(cls: type, data: dict[str, Any] | None):
    return cls(**(data or {}))


def load_config(path: str | Path) -> RouterConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    workers = tuple(WorkerConfig(**item) for item in raw.get("workers", []))
    if not workers:
        raise ValueError("configuration must define at least one worker")
    return RouterConfig(
        policy=raw.get("policy", "round_robin"),
        workers=workers,
        health=_make(HealthConfig, raw.get("health")),
        prefix=_make(PrefixConfig, raw.get("prefix")),
        predictor=_make(PredictorConfig, raw.get("predictor")),
        slo=_make(SLOConfig, raw.get("slo")),
        retry=_make(RetryConfig, raw.get("retry")),
        event_log=raw.get("event_log", "artifacts/runtime/events.jsonl"),
        hybrid_weights=raw.get("hybrid_weights") or RouterConfig.__dataclass_fields__["hybrid_weights"].default_factory(),
        learned=raw.get("learned") or {},
    )
