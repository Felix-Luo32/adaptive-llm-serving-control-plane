# Limitations

- Prefix affinity is estimated from request prefixes and worker history.
- vLLM APC counters measure backend cache queries/hits, not physical block residency.
- Results use two workers and fixed replay workloads; they are not universal.
- The learned selector did not outperform RR and was rolled back.
- Live tests require user-managed model endpoints and GPUs; the quick start is CPU-only.
