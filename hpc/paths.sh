#!/bin/bash
# Cluster paths shared by the HPC scripts. Override any of them with an environment variable.
# srun --pty shells can start with an empty environment (no $PATH, no $USER), which breaks `set -u`
# and hides singularity in /usr/bin.
export PATH="${PATH:+$PATH:}/usr/local/bin:/usr/bin:/bin"
export USER="${USER:-$(id -un)}"
ENV_DIR="${ENV_DIR:-/scratch/$USER/wat-env}"
OVERLAY="${OVERLAY:-$ENV_DIR/wat.ext3}"
OVERLAY_SRC_DIR="${OVERLAY_SRC_DIR:-/share/apps/overlay-fs-ext3}"
IMAGE="${IMAGE:-/share/apps/images/cuda-12.9.1-cudnn-9.10.2-ubuntu-24.04.2.sif}"
# Keep Hugging Face downloads out of $HOME (small quota).
export HF_HOME="${HF_HOME:-/scratch/$USER/hf-cache}"
# Container runtime: apptainer, or singularity on nodes that only have the older name.
APPTAINER="${APPTAINER:-$(command -v apptainer || command -v singularity || echo apptainer)}"
# Singularity/Apptainer cache and temp dirs: the default /tmp location may not exist on burst nodes.
export SINGULARITY_CACHEDIR="${SINGULARITY_CACHEDIR:-/scratch/$USER/.singularity/cache}"
export SINGULARITY_TMPDIR="${SINGULARITY_TMPDIR:-/scratch/$USER/.singularity/tmp}"
export APPTAINER_CACHEDIR="$SINGULARITY_CACHEDIR" APPTAINER_TMPDIR="$SINGULARITY_TMPDIR"
mkdir -p "$SINGULARITY_CACHEDIR" "$SINGULARITY_TMPDIR"
