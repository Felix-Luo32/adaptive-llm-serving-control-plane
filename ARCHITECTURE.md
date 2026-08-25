# Architecture

Requests enter the OpenAI-compatible gateway, pass admission, and are assigned by a selected policy. The worker registry combines active-request pressure, KV pressure, health, and prefix signals. Health failures remove a worker from selection; bounded recovery re-admits it. Learned-policy changes use offline replay, shadow, canary, stop, and rollback states rather than direct activation.

The routing signal is intentionally separated from backend execution: workers may be vLLM-compatible endpoints, while the control plane owns policy and safety state.
