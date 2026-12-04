# E1 results summary

## batch 1, seq 128

- PyTorch eager: 3.836 ms
- Default TRT (b1_s128_mbs5_fast_none): 0.597 ms, 6.42x vs eager
- Best tested (b1_s128_mbs10_fast_none): 0.581 ms, 6.61x vs eager, 1.03x vs default
- Spearman correlation, boundaries vs latency: 0.93

| config_id | median_ms | p95_ms | speedup_vs_eager | n_trt_regions | n_torch_regions | n_boundaries | n_torch_ops | compile_s | peak_mem_mb | cosine_sim |
|---|---|---|---|---|---|---|---|---|---|---|
| b1_s128_mbs10_fast_none | 0.581 | 0.605 | 6.608 | 1 | 0 | 0 | 0 | 6.593 | 137.873 | 1.000 |
| b1_s128_mbs1_fast_none | 0.585 | 0.613 | 6.557 | 1 | 0 | 0 | 0 | 7.478 | 137.873 | 1.000 |
| b1_s128_mbs20_fast_none | 0.589 | 0.612 | 6.516 | 1 | 0 | 0 | 0 | 6.753 | 137.873 | 1.000 |
| b1_s128_mbs3_fast_none | 0.596 | 0.618 | 6.436 | 1 | 0 | 0 | 0 | 6.852 | 137.873 | 1.000 |
| b1_s128_mbs5_fast_none | 0.597 | 0.618 | 6.421 | 1 | 0 | 0 | 0 | 6.640 | 137.873 | 1.000 |
| b1_s128_mbs20_global_none | 0.648 | 0.675 | 5.920 | 1 | 0 | 0 | 0 | 6.761 | 137.873 | 1.000 |
| b1_s128_mbs10_global_none | 0.650 | 0.678 | 5.902 | 1 | 0 | 0 | 0 | 6.757 | 137.873 | 1.000 |
| b1_s128_mbs3_global_none | 0.652 | 0.677 | 5.883 | 1 | 0 | 0 | 0 | 6.745 | 137.873 | 1.000 |
| b1_s128_mbs1_global_none | 0.652 | 0.681 | 5.879 | 1 | 0 | 0 | 0 | 6.779 | 137.873 | 1.000 |
| b1_s128_mbs5_global_none | 0.665 | 0.697 | 5.767 | 1 | 0 | 0 | 0 | 6.700 | 137.873 | 1.000 |
| b1_s128_mbs5_global_gelu | 1.832 | 1.868 | 2.093 | 6 | 6 | 11 | 9 | 23.902 | 139.576 | 1.000 |
| b1_s128_mbs5_fast_gelu | 1.848 | 1.891 | 2.075 | 6 | 6 | 11 | 9 | 23.187 | 139.576 | 1.000 |
| b1_s128_mbs1_global_gelu | 1.860 | 1.918 | 2.063 | 7 | 6 | 12 | 6 | 27.368 | 139.576 | 1.000 |
| b1_s128_mbs1_fast_gelu | 1.868 | 1.909 | 2.053 | 7 | 6 | 12 | 6 | 35.922 | 139.576 | 1.000 |
| b1_s128_mbs5_fast_attention | 2.455 | 2.497 | 1.562 | 7 | 6 | 12 | 6 | 26.421 | 139.014 | 1.000 |
| b1_s128_mbs5_global_attention | 2.469 | 2.521 | 1.553 | 7 | 6 | 12 | 6 | 27.285 | 139.014 | 1.000 |
| b1_s128_mbs1_fast_attention | 2.483 | 2.550 | 1.545 | 7 | 6 | 12 | 6 | 29.921 | 139.014 | 1.000 |
| b1_s128_mbs1_global_attention | 2.574 | 2.622 | 1.490 | 7 | 6 | 12 | 6 | 27.399 | 139.014 | 1.000 |
| b1_s128_mbs1_fast_layernorm | 2.868 | 2.946 | 1.338 | 13 | 13 | 25 | 13 | 58.240 | 138.077 | 1.000 |
| b1_s128_mbs5_fast_layernorm | 3.049 | 3.122 | 1.258 | 7 | 7 | 13 | 37 | 24.040 | 139.576 | 1.000 |
| b1_s128_mbs1_global_layernorm | 3.210 | 3.268 | 1.195 | 13 | 13 | 25 | 13 | 47.063 | 138.080 | 1.000 |

Failed configs:

- b1_s128_mbs5_global_layernorm: error: AttributeError: 'GraphModule' object has no attribute '_frozen_param0'
