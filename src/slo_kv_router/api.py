from __future__ import annotations

import argparse
import os
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from .config import RouterConfig, load_config
from .eventlog import JsonlEventLogger
from .gateway import GatewayService
from .health import HealthMonitor
from .metrics import RouterMetrics
from .prefix import AffinityTable, PrefixFingerprinter, load_chat_template_encoder
from .predictor import LatencyPredictor, PredictorCoefficients
from .worker_registry import WorkerRegistry


def create_app(config: RouterConfig, client: httpx.AsyncClient | None = None) -> FastAPI:
    timeout = httpx.Timeout(
        connect=config.retry.connect_timeout_s,
        read=config.retry.read_timeout_s,
        write=config.retry.read_timeout_s,
        pool=config.retry.connect_timeout_s,
    )
    client = client or httpx.AsyncClient(timeout=timeout)
    registry = WorkerRegistry(config.workers, config.health)
    metrics = RouterMetrics()
    events = JsonlEventLogger(config.event_log)
    encoder = load_chat_template_encoder(config.prefix.tokenizer_path) if config.prefix.tokenizer_path else None
    fingerprinter = PrefixFingerprinter(
        config.prefix.min_prefix_tokens, config.prefix.fingerprint_tokens, encoder
    )
    affinity = AffinityTable(config.prefix.affinity_ttl_s)
    if config.predictor.artifact_path:
        coefficients = PredictorCoefficients.load(config.predictor.artifact_path)
    else:
        coefficients = PredictorCoefficients(
            queue_delay_per_request_ms=config.predictor.queue_delay_per_request_ms,
            prefill_intercept_ms=config.predictor.prefill_intercept_ms,
            prefill_ms_per_token=config.predictor.prefill_ms_per_token,
            affinity_prefill_discount=config.predictor.affinity_prefill_discount,
            tpot_base_ms=config.predictor.tpot_base_ms,
            tpot_load_slope_ms=config.predictor.tpot_load_slope_ms,
        )
    predictor = LatencyPredictor(coefficients)
    service = GatewayService(config, registry, client, events, metrics, fingerprinter, affinity, predictor)
    monitor = HealthMonitor(registry, client, config.health, metrics)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await monitor.start()
        yield
        await monitor.stop()
        await client.aclose()

    app = FastAPI(title="SLO + KV-Aware Router", version="0.1.0", lifespan=lifespan)
    app.state.service = service
    app.state.registry = registry
    app.state.metrics = metrics
    app.state.monitor = monitor
    app.state.fingerprinter = fingerprinter
    app.state.affinity = affinity
    app.state.predictor = predictor

    @app.get("/health")
    async def health():
        workers = registry.healthy()
        return JSONResponse({"status": "ok" if workers else "degraded", "healthy_workers": len(workers)}, status_code=200 if workers else 503)

    @app.get("/router/workers")
    async def workers():
        return {"workers": [worker.public_dict() for worker in registry.all()]}

    @app.get("/metrics")
    async def prometheus_metrics():
        return Response(metrics.render(), media_type="text/plain; version=0.0.4; charset=utf-8")

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        return await service.handle_chat(request)

    return app


def _config_from_env() -> RouterConfig:
    path = os.environ.get("SLO_ROUTER_CONFIG", "configs/router_rr.yaml")
    return load_config(path)


app = create_app(_config_from_env())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/router_rr.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30500)
    args = parser.parse_args()
    os.environ["SLO_ROUTER_CONFIG"] = args.config
    uvicorn.run(create_app(load_config(args.config)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
