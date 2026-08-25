from benchmarks.formal_loadgen import metric, percentile


def test_prometheus_metric_delta_parser_accepts_vllm_colon_and_labels():
    sample = """
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{model_name="a"} 12
vllm:prefix_cache_hits_total{model_name="b"} 3.5
different_metric 99
"""
    assert metric(sample, "vllm:prefix_cache_hits_total") == 15.5


def test_formal_percentile_interpolates_and_handles_empty_input():
    assert percentile([], 0.95) is None
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
