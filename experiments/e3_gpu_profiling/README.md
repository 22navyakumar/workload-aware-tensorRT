# E3 — GPU bottleneck analysis (Demetri)

E3 asks what happens on the GPU when parts of DistilBERT run in PyTorch between TensorRT engines. The first comparison sends the same 128-token request through two builds. The default build lets TensorRT choose what to compile. The second makes PyTorch run GELU, an activation used in every transformer layer. Everything else in the compiler configuration stays fixed.

The first NYU run measured **0.583 ms** for default TensorRT and **1.808 ms** with GELU in PyTorch. The [results and GPU timeline](../../results/e3_gpu_profiling/README.md) explain where the longer run spends its time. See the [experiment plan](PLAN.md) and [run log](LOG.md).

## Run on the class A100

Open a CPU JupyterLab session through [NYU Burst Open OnDemand](https://ood.burst.hpc.nyu.edu/), start a terminal, and change to the root of this branch in scratch. All commands below run there. Tanish’s [environment notes](../../configs/environment.md) describe the class account and image.

For a fresh account, install Nsight and submit the CPU job that builds the shared Python environment. The four package constraints match Tanish’s measured environment.

```bash
bash slurm/setup_e3_nsys.sh
setup=$(SINGULARITYENV_PIP_CONSTRAINT="$PWD/experiments/e3_gpu_profiling/constraints.txt" sbatch --parsable slurm/setup_env.sbatch)
sbatch --dependency="afterok:$setup" slurm/e3_profile.sbatch
```

With the environment and profiler already installed, submit just the comparison.

```bash
sbatch slurm/e3_profile.sbatch
```

The default is batch 1, sequence length 128, with `trt_default` and `gelu_mbs5`. To repeat the comparison at the larger project workload, use `sbatch slurm/e3_profile.sbatch 16 512`. Optional configuration IDs follow the two dimensions.

## Read the output

Each submission creates its own directory in `results/e3_gpu_profiling/` and prints the path in the Slurm log.

| File | What it tells you |
| --- | --- |
| `summary.csv` | Ordinary latency, actual TensorRT/PyTorch block counts, and median kernel activity for each build |
| `iterations.csv` | Timing and kernel counts for each labeled request in Nsight |
| `<config>/torch.json`, `<config>/nsys.json` | Actual partition, agreement with eager PyTorch, inputs, versions, and run identifiers |
| `<config>/inference.nsys-rep` | Open in Nsight Systems and align the CPU launch calls with kernels on the GPU streams |
| `<config>/inference.pt.trace.json` | PyTorch operator and CUDA timeline; search for `e3/inference/` |
| `<config>/cuda-stats.txt` | CUDA API and kernel totals over the profiling window |

With both raw captures and the SQLite exports present, the summary can also be regenerated on a laptop using Python’s standard library.

```bash
python3 -m experiments.e3_gpu_profiling.summarize "$run" trt_default gelu_mbs5
```

Set `run` to the result directory printed by Slurm. Git tracks the compact tables and metadata. The raw traces and SQLite databases stay in the run directory.

To reproduce the per-request CPU launch analysis and the GPU timeline from those same files, run the following from the repo root. The figure uses Matplotlib.

```bash
for cfg in trt_default gelu_mbs5; do
    sqlite3 -header -csv "$run/$cfg/inference.sqlite" < experiments/e3_gpu_profiling/dispatch.sql > "$run/$cfg/dispatch.csv"
done
python3 -m experiments.e3_gpu_profiling.timeline "$run" "$run/timeline.png"
```
