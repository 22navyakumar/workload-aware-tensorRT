#!/bin/bash
# Phase 0: one-time Conda-in-Apptainer environment on NYU HPC Cloud Bursting
# (follows https://services.rt.nyu.edu/docs/hpc/containers/apptainer_with_conda/).
#
# Run on a compute node, not the login node (2GB memory limit there):
#   srun --account=csci_ga_3033-2026fa --partition=interactive --cpus-per-task=2 --mem=10GB --time=02:00:00 --pty /bin/bash
#   bash hpc/setup_env.sh
set -euo pipefail

source "$(dirname "$0")/paths.sh"

[ -d "$OVERLAY_SRC_DIR" ] || { echo "Missing $OVERLAY_SRC_DIR: check overlay location on this cluster"; exit 1; }
[ -f "$IMAGE" ] || { echo "Missing $IMAGE: pick one from 'ls /share/apps/images' and set IMAGE"; exit 1; }

mkdir -p "$ENV_DIR"
MF=/tmp/Miniforge3-Linux-x86_64.sh
MF_URL=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
[ -f "$MF" ] || curl -fsSL -o "$MF" "$MF_URL" || wget -O "$MF" "$MF_URL"
if [ ! -f "$OVERLAY" ]; then
  cp -rp "$OVERLAY_SRC_DIR/overlay-15GB-500K.ext3.gz" "$ENV_DIR/"
  gunzip "$ENV_DIR/overlay-15GB-500K.ext3.gz"
  mv "$ENV_DIR/overlay-15GB-500K.ext3" "$OVERLAY"
fi

INSTALL=$(cat <<'EOF'
set -euo pipefail
if [ ! -d /ext3/miniforge3 ]; then
  cd /tmp
  # The CUDA image has no wget; setup downloads the installer on the host into /tmp (shared with the container).
  [ -f Miniforge3-Linux-x86_64.sh ] || { echo "Missing /tmp/Miniforge3-Linux-x86_64.sh"; exit 1; }
  bash Miniforge3-Linux-x86_64.sh -b -p /ext3/miniforge3
  rm Miniforge3-Linux-x86_64.sh
fi
cat > /ext3/env.sh <<'ENV'
#!/bin/bash
unset -f which
source /ext3/miniforge3/etc/profile.d/conda.sh
export PATH=/ext3/miniforge3/bin:$PATH
export PYTHONPATH=/ext3/miniforge3/bin:$PATH
ENV
source /ext3/env.sh
conda install pip ipykernel -y
# torch-tensorrt pins the torch build it was compiled against, so let it choose torch.
pip install torch-tensorrt
pip install transformers numpy pandas matplotlib scikit-learn pyyaml
python -c "import torch, torch_tensorrt; print('torch', torch.__version__, '| torch-tensorrt', torch_tensorrt.__version__)"
EOF
)
# NYU's guide needs --fakeroot for a writable ext3 overlay. Some nodes (singularity-only) don't
# support it, so test it first and fall back to a plain writable overlay.
FAKEROOT="${FAKEROOT---fakeroot}"
if [ -n "$FAKEROOT" ] && ! "$APPTAINER" exec $FAKEROOT "$IMAGE" true </dev/null 2>/dev/null; then
  echo "Note: $APPTAINER --fakeroot not available here, using the overlay without it."
  FAKEROOT=""
fi
echo "Using: $APPTAINER exec $FAKEROOT --overlay $OVERLAY:rw $IMAGE"
"$APPTAINER" exec $FAKEROOT --overlay "$OVERLAY:rw" "$IMAGE" /bin/bash -c "$INSTALL" </dev/null

echo "Environment ready in $OVERLAY. Next: sbatch hpc/e1.sbatch (PHASE=env) to check it on a GPU."
