from __future__ import annotations

import re
from dataclasses import dataclass


SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+0-9.eE]+)(?:\s+\d+)?$")

# These names are candidates, not assumptions. A value is used only when the
# exact series exists in the observed endpoint output.
FIELD_CANDIDATES = {
    "running_requests": ("vllm:num_requests_running", "vllm_num_requests_running"),
    "waiting_requests": ("vllm:num_requests_waiting", "vllm_num_requests_waiting"),
    "estimated_kv_pressure": ("vllm:kv_cache_usage_perc", "vllm_kv_cache_usage_perc"),
}


@dataclass(frozen=True)
class TelemetrySnapshot:
    values: dict[str, float | None]
    sources: dict[str, str]
    observed_names: tuple[str, ...]


def parse_prometheus(text: str) -> dict[str, list[float]]:
    series: dict[str, list[float]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = SAMPLE.match(line)
        if not match:
            continue
        try:
            series.setdefault(match.group(1), []).append(float(match.group(2)))
        except ValueError:
            continue
    return series


def map_vllm_metrics(text: str) -> TelemetrySnapshot:
    series = parse_prometheus(text)
    values: dict[str, float | None] = {}
    sources: dict[str, str] = {}
    for field, candidates in FIELD_CANDIDATES.items():
        matched = next((name for name in candidates if name in series), None)
        if matched is None:
            values[field] = None
            sources[field] = "unavailable"
        else:
            values[field] = sum(series[matched])
            sources[field] = f"vllm_metrics:{matched}"
    return TelemetrySnapshot(values, sources, tuple(sorted(series)))
