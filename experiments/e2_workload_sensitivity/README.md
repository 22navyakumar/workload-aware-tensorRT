# E2 — Workload sensitivity (Fahad)

**Plan:** Compare shared configurations for batch sizes 1, 4, 8, 16 and sequence lengths 128–1024 (as GPU memory permits), holding weights and precision constant.

**Deliverable:** Heatmap of best settings by batch and sequence length.

Use the shared harness (`harness/`) and `configs/workloads.yaml`. Write outputs to `results/e2_workload_sensitivity/`.

## Run

```bash
# NVIDIA + torch_tensorrt: sweeps min_block_size from configs/workloads.yaml, plus eager
python experiments/e2_workload_sensitivity/sweep.py --family trt --repeats 5
python experiments/e2_workload_sensitivity/analyze.py results/e2_workload_sensitivity/sweep_trt.csv
python experiments/e2_workload_sensitivity/report.py results/e2_workload_sensitivity/sweep_trt_summary.json

# No TensorRT (e.g. ROCm): graph-capture stand-in, same pipeline
python experiments/e2_workload_sensitivity/sweep.py --family proxy --repeats 5

python -m pytest tests/      # winner / tie / regret logic
```

| file | role |
|---|---|
| `sweep.py` | config × (batch, seq_len) sweep → one CSV row per repeat; failures are rows, not crashes |
| `backends.py` | named configs: `eager`, `trt_mbs{N}`, and the `graph_*` stand-in |
| `analyze.py` | per-cell winner with a noise-aware tie rule, fixed-config regret, PNG heatmaps, `*_summary.json` |
| `report.py` | self-contained HTML report from the summary |

**Tie rule:** a config ties the fastest one in a cell when its median is within
max(either config's repeat spread, 1% of the best median). The headline
`best_setting_varies` is true only when some cell is won *beyond noise* by a
config other than the best fixed one.

**The stand-in** captures DistilBERT as 1, 2, 4 or 7 CUDA/HIP graph regions
(and a variant with every other layer left eager). It varies boundary count at
identical arithmetic; it does not fuse kernels or choose tactics, so its
speedups are not TensorRT speedups.

**Known limits:** `distilbert-base-uncased` has 512 positions, so seq_len 1024
is recorded as `exceeds_model_max`. TRT engines are built per shape (static).
