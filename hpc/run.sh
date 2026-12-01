#!/bin/bash
# Run a command inside the container with the GPU and a read-only environment, from the repo root.
#   hpc/run.sh python experiments/e1_partitioning/run_baseline.py
set -euo pipefail

HPC_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HPC_DIR")"
source "$HPC_DIR/paths.sh"
mkdir -p "$HF_HOME"

"$APPTAINER" exec --nv --overlay "$OVERLAY:ro" "$IMAGE" \
  /bin/bash -c "source /ext3/env.sh && cd '$REPO' && $*"
