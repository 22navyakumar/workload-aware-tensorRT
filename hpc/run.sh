#!/bin/bash
# Run a command inside the container with the GPU and a read-only environment, from the repo root.
# Without apptainer/singularity (Cloud Bursting OOD), use the Miniforge env in $CONDA_DIR instead.
#   hpc/run.sh python experiments/e1_partitioning/run_baseline.py
set -euo pipefail

HPC_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HPC_DIR")"
source "$HPC_DIR/paths.sh"
mkdir -p "$HF_HOME"

if ! command -v "$APPTAINER" >/dev/null; then
  [ -x "$CONDA_DIR/bin/python" ] || { echo "No apptainer and no env at $CONDA_DIR"; exit 1; }
  set +u; source "$CONDA_DIR/bin/activate"; set -u  # conda activate reads unset variables
  cd "$REPO" && exec /bin/bash -c "$*"
fi

"$APPTAINER" exec --nv --overlay "$OVERLAY:ro" "$IMAGE" \
  /bin/bash -c "source /ext3/env.sh && cd '$REPO' && $*"
