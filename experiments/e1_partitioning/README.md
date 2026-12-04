# E1 — Graph partitioning (Navya)

**Plan:** Vary minimum compiled region size and partitioning strategies. Record TensorRT regions, fallback locations, and end-to-end latency.

**Deliverable:** Partition maps and latency vs. compiler settings.

**Results and findings:** [`results/e1_partitioning/README.md`](../../results/e1_partitioning/README.md).

Uses the shared harness (`harness/`) and `configs/workloads.yaml`; E1-only settings are in
[`e1_config.yaml`](e1_config.yaml). All outputs go to `results/e1_partitioning/`.

Same protocol as E2-E4 (`harness/sweep.py`): compiles with `harness.trt.compile_config` (FP16 from the
model weights), keeps the GPU busy for `settle_s` before timing, then takes the median of `repeats` runs of
`warmup_iters` + `timed_iters`. Software stack as in `configs/environment.md` / `requirements.txt`.

## Phases

| Phase | What | Script | Output |
|---|---|---|---|
| 0 | Environment on NYU HPC, version check | `hpc/setup_env.sh`, `hpc/check_env.py` | `environment.md` |
| 1 | Baselines: eager vs default Torch-TensorRT | `run_baseline.py` | `baseline.csv` |
| 2 | Partition maps (TRT / PyTorch regions, fallback ops and locations) | `partition_map.py` | `maps/*.json`, `maps/*.txt` |
| 3 | Sweep `min_block_size` × partitioner (fast / global) × forced fallbacks | `sweep.py` | `sweep.csv`, `maps/` |
| 4 | Figures and summary | `analyze.py` | `figures/*.png`, `summary.md` |

How the partition map works: Torch-TensorRT (dynamo IR) returns an fx `GraphModule` whose submodules
are `_run_on_acc_N` (TensorRT) and `_run_on_gpu_N` (PyTorch). With `dryrun=True` no engines are
built, so the ops inside every region (and their source modules) are visible. The real compile is
then checked to have the same region structure.

## Running on NYU HPC Cloud Bursting

Open a terminal from a Jupyter session at https://ood.burst.hpc.nyu.edu/ (NYU VPN off campus).

```bash
# Phase 0, once: build the Conda overlay (on a CPU compute node, not the login node)
srun --account=csci_ga_3033-2026fa --partition=interactive --cpus-per-task=2 --mem=10GB --time=02:00:00 --pty /bin/bash
bash hpc/setup_env.sh
exit

mkdir -p logs
PHASE=env sbatch hpc/e1.sbatch        # GPU check, writes results/e1_partitioning/environment.md
PHASE=baseline sbatch hpc/e1.sbatch   # Phase 1
PHASE=map sbatch hpc/e1.sbatch        # Phase 2, default setting
PHASE=sweep sbatch hpc/e1.sbatch      # Phase 3, reference workload (resubmit to resume)
PHASE=sweep SWEEP_ARGS=--extra sbatch hpc/e1.sbatch   # Phase 3 + larger shapes
PHASE=analyze sbatch hpc/e1.sbatch    # Phase 4 (or run analyze.py anywhere with pandas/matplotlib)
squeue -u $USER; tail -f logs/e1-partitioning-<jobid>.out
```

Paths (overlay, container image, HF cache) are in `hpc/paths.sh`; override with environment variables
if they differ on the burst cluster (`ls /share/apps/images`, `ls /share/apps/overlay-fs-ext3`).

For debugging, run interactively on a GPU instead:
```bash
srun --account=csci_ga_3033-2026fa --partition=c12m85-a100-1 --gres=gpu:1 --time=01:00:00 --pty /bin/bash
hpc/run.sh python experiments/e1_partitioning/partition_map.py --all --verify
```

## Notes
- Forced-fallback op names (`aten.gelu.default`, ...) must match the lowered graph. After the first
  `partition_map.py` run, check the op names in `maps/*.txt` and edit `e1_config.yaml` if needed.
- The sweep skips configs already marked `ok` in `sweep.csv`, so a timed-out job can just be resubmitted.
  Failed configs (OOM, unsupported op) are recorded with their error and retried on resubmit.
- After Phase 0 works, pin the printed torch / torch-tensorrt / tensorrt / transformers versions in
  `requirements.txt` so the whole team uses the same stack.
