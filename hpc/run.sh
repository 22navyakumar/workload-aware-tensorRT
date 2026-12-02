#!/bin/bash
# Run a command inside the container with the GPU and a read-only environment, from the repo root.
# If the Miniforge env in $CONDA_DIR exists (Cloud Bursting setup), use it directly instead of the container.
#   hpc/run.sh python experiments/e1_partitioning/run_baseline.py
set -euo pipefail

HPC_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HPC_DIR")"
source "$HPC_DIR/paths.sh"
mkdir -p "$HF_HOME"

if [ -x "$CONDA_DIR/bin/python" ]; then
  CMD="$*"
  set --  # a sourced script sees our arguments, and conda's activate rejects them
  set +u; source "$CONDA_DIR/bin/activate"; set -u  # conda activate reads unset variables
  cd "$REPO" && exec /bin/bash -c "$CMD"
fi

"$APPTAINER" exec --nv --overlay "$OVERLAY:ro" "$IMAGE" \
  /bin/bash -c "source /ext3/env.sh && cd '$REPO' && $*"
