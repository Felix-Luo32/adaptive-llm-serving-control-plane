from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass, field

from .config import HealthConfig, WorkerConfig


@dataclass
class WorkerState:
    worker_id: str
    base_url: str
    healthy: bool = False
    last_health_ts: float | None = None
    active_requests: int = 0
    waiting_requests: float | None = None
    running_requests: float | None = None
    recent_ttft_ms: float | None = None
    recent_tpot_ms: float | None = None
    request_rate: float | None = None
    error_rate: float = 0.0
    estimated_kv_pressure: float | None = None
    last_metrics_ts: float | None = None
    consecutive_successes: int = 0
    consecutive_failures: int = 0
    circuit_open_until: float = 0.0
    telemetry_sources: dict[str, str] = field(default_factory=dict)

    @property
    def load_proxy(self) -> float:
        if self.running_requests is not None or self.waiting_requests is not None:
            return float(self.running_requests or 0.0) + float(self.waiting_requests or 0.0)
        return float(self.active_requests)

    def public_dict(self) -> dict:
        value = asdict(self)
        value["load_proxy"] = self.load_proxy
        return value


class WorkerRegistry:
    def __init__(self, workers: tuple[WorkerConfig, ...], health: HealthConfig | None = None):
        self.health_config = health or HealthConfig()
        self._workers = {w.worker_id: WorkerState(w.worker_id, w.base_url) for w in workers}
        self._lock = asyncio.Lock()

    def get(self, worker_id: str) -> WorkerState:
        return self._workers[worker_id]

    def all(self) -> list[WorkerState]:
        return list(self._workers.values())

    def healthy(self, now: float | None = None) -> list[WorkerState]:
        now = time.monotonic() if now is None else now
        return [w for w in self._workers.values() if w.healthy and w.circuit_open_until <= now]

    async def request_started(self, worker_id: str) -> None:
        async with self._lock:
            self.get(worker_id).active_requests += 1

    async def request_finished(self, worker_id: str, success: bool) -> None:
        async with self._lock:
            worker = self.get(worker_id)
            worker.active_requests = max(0, worker.active_requests - 1)
            sample = 0.0 if success else 1.0
            worker.error_rate = 0.9 * worker.error_rate + 0.1 * sample

    async def record_probe(self, worker_id: str, success: bool, now: float | None = None) -> tuple[bool, bool]:
        now = time.monotonic() if now is None else now
        async with self._lock:
            worker = self.get(worker_id)
            before = worker.healthy
            worker.last_health_ts = now
            if success:
                worker.consecutive_successes += 1
                worker.consecutive_failures = 0
                if worker.consecutive_successes >= self.health_config.healthy_after_successes:
                    worker.healthy = True
                    worker.circuit_open_until = 0.0
            else:
                worker.consecutive_failures += 1
                worker.consecutive_successes = 0
                if worker.consecutive_failures >= self.health_config.unhealthy_after_failures:
                    worker.healthy = False
                    worker.circuit_open_until = now + self.health_config.circuit_open_s
            return before, worker.healthy

    async def apply_telemetry(self, worker_id: str, values: dict[str, float | None], sources: dict[str, str]) -> None:
        async with self._lock:
            worker = self.get(worker_id)
            for key, value in values.items():
                if hasattr(worker, key):
                    setattr(worker, key, value)
            worker.telemetry_sources.update(sources)
            worker.last_metrics_ts = time.monotonic()

