# Adaptive LLM Serving Control Plane

An OpenAI-compatible multi-backend gateway implementing load-aware, prefix-affinity, and SLO/KV-aware routing with admission, health checks, failure isolation, and safe rollout controls.

## Why

Serving replicas expose different queue pressure and reuse opportunities. This project makes those decisions explicit and testable instead of hiding them inside a single proxy heuristic.

## Architecture

```mermaid
flowchart TD
  C[Client] --> G[OpenAI-compatible Gateway]
  G --> A[Admission + TTFT prediction]
  A --> R[RR / least-load / prefix-affinity / hybrid]
  R --> WA[Worker A]
  R --> WB[Worker B]
  WA --> T[Telemetry + health]
  WB --> T
  T --> R
```

## Key Features

- Round Robin, Least Load, estimated Prefix Affinity, and hybrid SLO/KV-aware policies.
- Queue/KV telemetry, TTFT prediction, admission, health checks, failure isolation, and recovery.
- Offline replay, shadow evaluation, canary gates, and rollback.
- Real source and unit/integration tests extracted from the validated project.

## Reproduce

CPU quick start (does not launch a model):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pytest -q
```

Python 3.10 was used for the original validation. Live serving additionally requires OpenAI-compatible worker endpoints supplied by the user; no model path is embedded here.

## Results

On the high-reuse workload, observed vLLM prefix-cache counters gave a hit-token ratio of **55.56% for RR** and **74.08% for Prefix Affinity**. TTFT p95 changed from **1356.7 ms to 824.9 ms (-39.2%)**. The low-reuse control recorded zero prefix-cache hits.

Prefix Affinity uses an estimated affinity signal. Backend APC counters are not exact physical KV-residency measurements.

## What Did Not Work

The learned selector passed offline calibration and shadow checks, but **did not beat Round Robin**. A 5% canary showed SLO regression; rollout stopped and the gateway rolled back to RR. It was not promoted to 10%, 25%, or active traffic.

## Limitations

Results are workload- and deployment-specific. See [LIMITATIONS.md](LIMITATIONS.md) and [RESULTS.md](RESULTS.md).

## Repository Structure

- `src/slo_kv_router/`: gateway, policies, telemetry, admission, health, and rollout logic.
- `tests/`: CPU-friendly unit and integration tests.
- `results/representative/`: curated evidence, not a raw-log dump.
