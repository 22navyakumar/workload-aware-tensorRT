#!/bin/bash
#SBATCH --job-name=trt-e3-profile
#SBATCH --account=csci_ga_3033-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48GB
#SBATCH --time=00:20:00
#SBATCH --output=slurm-%x-%j.out

# From the repo root: sbatch slurm/e3_profile.sbatch [batch seq_len [config ...]]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the repo root}"
source slurm/env.sh
export REPO="$PWD"
batch=1
seq_len=128
if (($#)); then
    if (($# < 2)) || ! [[ $1 =~ ^[1-9][0-9]*$ && $2 =~ ^[1-9][0-9]*$ ]]; then
        echo 'Expected: [batch seq_len [config ...]]' >&2
        exit 2
    fi
    batch=$1
    seq_len=$2
    shift 2
fi
configs=("$@")
if ((${#configs[@]} == 0)); then configs=(trt_default gelu_mbs5); fi

# The container shell expands REPO and forwards the argument array.
# shellcheck disable=SC2016
container=(singularity exec --nv --overlay "$OVERLAY:ro" "$IMAGE" /bin/bash -c
    'source /ext3/env.sh && cd "$REPO" && exec "$@"' e3)
nsys_bin=${NSYS_BIN:-nsys}
installed="$WORK/e3-nsight/opt/nvidia/nsight-systems-cli/2026.6.1/bin/nsys"
if [[ -z ${NSYS_BIN:-} && -x $installed ]]; then nsys_bin=$installed; fi
if "${container[@]}" "$nsys_bin" --version; then
    nsight=("${container[@]}" "$nsys_bin")
    target=(python)
elif command -v "$nsys_bin" >/dev/null; then
    nsight=("$nsys_bin")
    target=("${container[@]}" python)
else
    echo 'Nsight Systems CLI is missing. Run bash slurm/setup_e3_nsys.sh on a CPU node.' >&2
    exit 1
fi

root="$REPO/results/e3_gpu_profiling"
run=$(mktemp -d "$root/job-${SLURM_JOB_ID}-b${batch}-s${seq_len}-XXXXXX")
echo "E3 results: $run"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$run/gpu.txt"
git rev-parse HEAD > "$run/revision.txt"
"${nsight[@]}" --version > "$run/nsight-version.txt"
for config in "${configs[@]}"; do
    [[ $config =~ ^[a-zA-Z0-9_]+$ ]] || { echo "Invalid configuration name: $config" >&2; exit 2; }
    case_dir="$run/$config"
    mkdir "$case_dir"
    capture=(-m experiments.e3_gpu_profiling.capture --batch "$batch" --seq-len "$seq_len"
             --config "$config" --out "$case_dir")
    echo "Capturing $config at $batch x $seq_len"
    "${container[@]}" python "${capture[@]}" --tool torch
    # Node-level tracing keeps the kernels inside a host-launched CUDA Graph visible.
    "${nsight[@]}" profile --trace=cuda,nvtx --cuda-graph-trace=node:host-only --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop --output="$case_dir/inference" \
        "${target[@]}" "${capture[@]}" --tool nsys
    "${nsight[@]}" export --type=sqlite --output="$case_dir/inference.sqlite" "$case_dir/inference.nsys-rep"
    "${nsight[@]}" stats --report cuda_api_sum,cuda_gpu_kern_sum "$case_dir/inference.sqlite" \
        > "$case_dir/cuda-stats.txt"
done
"${container[@]}" python -m experiments.e3_gpu_profiling.summarize "$run" "${configs[@]}"
cat "$run/summary.csv"
