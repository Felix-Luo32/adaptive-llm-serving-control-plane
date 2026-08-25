from __future__ import annotations

import asyncio
import contextlib

import httpx

from .config import HealthConfig
from .metrics import RouterMetrics
from .telemetry import map_vllm_metrics
from .worker_registry import WorkerRegistry, WorkerState


class HealthMonitor:
    def __init__(
        self,
        registry: WorkerRegistry,
        client: httpx.AsyncClient,
        config: HealthConfig,
        metrics: RouterMetrics,
    ):
        self.registry = registry
        self.client = client
        self.config = config
        self.metrics = metrics
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        await self.poll_once()
        self._task = asyncio.create_task(self._run(), name="worker-health-monitor")

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self.config.poll_interval_s)
            await self.poll_once()

    async def poll_once(self) -> None:
        await asyncio.gather(*(self._poll_worker(worker) for worker in self.registry.all()))

    async def _poll_worker(self, worker: WorkerState) -> None:
        success = False
        try:
            response = await self.client.get(worker.base_url + "/health", timeout=self.config.timeout_s)
            success = response.is_success
        except httpx.HTTPError:
            pass
        before, after = await self.registry.record_probe(worker.worker_id, success)
        self.metrics.worker_healthy.labels(worker.worker_id).set(1 if after else 0)
        if before and not after:
            self.metrics.worker_failures.labels(worker.worker_id).inc()
        if not success:
            return
        try:
            response = await self.client.get(worker.base_url + "/metrics", timeout=self.config.timeout_s)
            response.raise_for_status()
            snapshot = map_vllm_metrics(response.text)
            await self.registry.apply_telemetry(worker.worker_id, snapshot.values, snapshot.sources)
        except httpx.HTTPError:
            # Health and telemetry availability are distinct. Do not mark a healthy
            # worker down merely because /metrics could not be collected.
            return

