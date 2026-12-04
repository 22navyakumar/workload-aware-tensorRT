# E2 — Workload sensitivity (Fahad)

**Plan:** Compare shared configurations for batch sizes 1, 4, 8, 16 and sequence lengths 128–1024 (as GPU memory permits), holding weights and precision constant.

**Deliverable:** Heatmap of best settings by batch and sequence length.

Use the shared harness (`harness/`) and `configs/workloads.yaml`. Write outputs to `results/e2_workload_sensitivity/`.

## Data

E2 reads the shared Torch-TensorRT sweep (`harness/sweep.py`, configs in
`configs/workloads.yaml`), the same data E4 uses:

| run | where | file |
|---|---|---|
| `hpc_a100` | NYU HPC A100-SXM4-40GB, job 29729 | `results/sweep/sweep.csv` |
| `colab_a100` | Colab A100-SXM4-40GB, 2026-12-04, replication (same software stack) | `results/e2_workload_sensitivity/sweep_colab_a100.csv`, made by `e2_colab.ipynb` |

## Run

```bash
# analyze one shared-sweep CSV (grid shapes; one analysis per scenario, two views each)
python experiments/e2_workload_sensitivity/analyze.py --shared results/sweep/sweep.csv \
    --label hpc_a100 --env results/e2_workload_sensitivity/env_hpc_a100.json
# report: first summary is the primary run, an optional second one is the replication
python experiments/e2_workload_sensitivity/report.py results/e2_workload_sensitivity/hpc_a100_summary.json \
    [results/e2_workload_sensitivity/colab_a100_summary.json] --tests "8 passed"
python -m pytest tests/
```

**Colab:** upload `e2_colab.ipynb`, pick an A100 runtime, *Run all*. It carries the code
it needs, so nothing has to be pushed first. After changing any bundled file, rebuild it with
`python experiments/e2_workload_sensitivity/make_colab.py`.

| file | role |
|---|---|
| `analyze.py` | per-cell winner with a noise-aware tie rule, fixed-config regret, PNG heatmaps, `*_summary.json` |
| `report.py` | E2 report (HTML) from one or two shared-sweep summaries |
| `make_colab.py` → `e2_colab.ipynb` | Colab replication notebook with the code bundled in |
| `sweep.py`, `backends.py`, `report_proxy.py` | the ROCm graph-capture stand-in used before NVIDIA data existed; pipeline validation only |

**Scenarios and views.** Configs are compared only within a scenario (`natural`,
`break_gelu`, `break_layernorm`; `eager` joins all three, the rebuild control none).
Each scenario is read twice: *all configs*, and *partition settings only* (CUDA Graphs
variants dropped, since they win almost everywhere and hide which `min_block_size` is
best underneath).

**Tie rule:** a config ties the fastest one in a cell when its median is within
max(either config's interquartile range over repeats, 1% of the best median).
`best_setting_varies` is true only when some cell is won *beyond noise* by a config other
than the best fixed one.

**Known limits:** `distilbert-base-uncased` has 512 positions, so seq_len 1024 is not run.
