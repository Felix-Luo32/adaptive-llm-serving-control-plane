# Results

| Workload | Policy | Hit-token ratio | TTFT p95 |
|---|---|---:|---:|
| High reuse | Round Robin | 55.56% | 1356.7 ms |
| High reuse | Prefix Affinity | 74.08% | 824.9 ms |
| Low reuse | evaluated policies | 0 observed hits | not used for a reuse claim |

The TTFT p95 delta for the high-reuse comparison was -39.2%. These are observed backend-counter and end-to-end measurements. They do not prove exact physical KV residency.

Learned routing: offline/shadow valid; 5% canary invalid due to SLO regression; higher rollout stages blocked; final policy RR.
