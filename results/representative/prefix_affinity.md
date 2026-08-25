# Phase 1 — Prefix Affinity / Real APC Telemetry

Status: `VALID_EVIDENCE_ONLY`

## Scope and rerun decision

This phase packages and revalidates the frozen SLO-KV Router Phase 7 evidence. It intentionally does not launch a replacement router matrix. The source experiment already contains the requested warmup/measured structure (three measured runs for each policy/workload cell), frozen formal traces, and raw vLLM worker `/metrics` captures.

The source evidence is preserved under `projects/slo_kv_router/`; this phase writes only the evidence index and interpretation under `projects/resume_gap_closure/`.

## Gates and provenance

- Gate A: read-only source inventory and git status; no GPU process was started or signalled. GPU0/GPU4 were not touched.
- Gate B: exact workload, metric mapping, and worker metric captures were hash-checked; the hashes are recorded in `artifacts/phase1/SHA256SUMS`.
- Gate C: source formal summaries are marked `VALID`, and each referenced cell has three measured runs plus a separate warmup directory.
- Cleanup: no process was started by this phase; therefore no process was stopped. No NCU or profiler was invoked.

## Direct backend telemetry

The source mapping records the exact vLLM 0.19.0 series observed at both workers:

| Signal | Exact series | Interpretation |
|---|---|---|
| Prefix queries | `vllm:prefix_cache_queries_total` | cumulative queried prefix tokens |
| Prefix hits | `vllm:prefix_cache_hits_total` | cumulative cached prefix tokens |
| Running/waiting | `vllm:num_requests_running`, `vllm:num_requests_waiting` | worker queue/load gauges |
| KV pressure | `vllm:kv_cache_usage_perc` | worker-wide pressure, not per-prefix residency |
| Request latency | `vllm:time_to_first_token_seconds`, `vllm:request_time_per_output_token_seconds` | cumulative histograms; gateway timestamps remain separate |

These are real backend counters, not router estimates. Aggregate hit-token ratio is an observed APC metric and must not be described as exact physical KV residency.

## Frozen high-reuse comparison

On the frozen high-reuse trace (`formal_B_high_reuse.jsonl`), the three measured RR summaries report an observed APC hit-token ratio of 55.56% (37,152 / 66,870 queried tokens). The three Prefix Affinity summaries report 74.08% (49,536 / 66,870). The corresponding gateway TTFT-p95 values are approximately 1,356.7 ms (RR) and 824.9 ms (Prefix Affinity), a 39.2% reduction. The direction of the APC and TTFT changes agrees.

Worker distribution is also retained in each raw summary. Prefix Affinity high-reuse runs show a stable 20/12 split in the recorded cells, while RR shows 16/16; this is an observed routing outcome, not proof of physical residency.

## Low-reuse guardrail

The low-reuse trace (`formal_A_low_reuse.jsonl`) remains included in the source denominator. It does not produce a favorable prefix-cache result: the recorded low-reuse RR and Prefix Affinity rows have zero observed APC hits. The workload was not redesigned to favor Prefix Affinity.

## Resume-safe claim

Implemented a KV-aware prefix-affinity control plane and, on a frozen two-H100 high-reuse trace with vLLM 0.19.0 backend counters, observed APC hit-token ratio increase from 55.56% to 74.08% alongside a 39.2% TTFT-p95 reduction; aggregate counters do not prove exact per-prefix KV residency, and low-reuse behavior remains included.

## Source paths

- `projects/slo_kv_router/docs/phase0_metrics_mapping.md`
- `projects/slo_kv_router/artifacts/phase0/runtime/worker_a_metrics.txt`
- `projects/slo_kv_router/artifacts/phase0/runtime/worker_b_metrics.txt`
- `projects/slo_kv_router/workloads/formal_A_low_reuse.jsonl`
- `projects/slo_kv_router/workloads/formal_B_high_reuse.jsonl`
- `projects/slo_kv_router/results/phase7/cells/*_summary.json`
- `projects/slo_kv_router/artifacts/phase7/warmups/`