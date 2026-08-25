from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


class RouterMetrics:
    def __init__(self, registry: CollectorRegistry | None = None):
        self.registry = registry or CollectorRegistry()
        self.requests = Counter(
            "router_requests_total", "Gateway requests", ["policy", "worker", "status"], registry=self.registry
        )
        self.latency = Histogram(
            "router_request_latency_seconds", "End-to-end gateway request latency", registry=self.registry
        )
        self.ttft = Histogram(
            "router_ttft_seconds", "Streaming time to first non-empty upstream body bytes", registry=self.registry
        )
        self.tpot = Histogram(
            "router_tpot_seconds", "Per-request time per output token when reliably observable", registry=self.registry
        )
        self.active = Gauge(
            "router_active_requests", "Gateway-local active request count", ["worker"], registry=self.registry
        )
        self.worker_healthy = Gauge(
            "router_worker_healthy", "Worker health gate state", ["worker"], registry=self.registry
        )
        self.decisions = Counter(
            "router_route_decisions_total", "Routing decisions", ["reason"], registry=self.registry
        )
        self.prefix_affinity = Counter(
            "router_prefix_affinity_total", "Requests selected using estimated prefix affinity", ["worker"], registry=self.registry
        )
        self.retries = Counter("router_retries_total", "Gateway retry attempts", registry=self.registry)
        self.rejections = Counter("router_rejections_total", "Admission rejections", registry=self.registry)
        self.worker_failures = Counter(
            "router_worker_failures_total", "Worker health transitions to unhealthy", ["worker"], registry=self.registry
        )

    def render(self) -> bytes:
        return generate_latest(self.registry)

