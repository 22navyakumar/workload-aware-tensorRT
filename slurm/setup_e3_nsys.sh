#!/bin/bash
# Install NVIDIA's Linux profiler under the same scratch root as the E4 overlay.
# Run from the repo root on a Burst CPU node. No root or GPU is needed.
set -euo pipefail
source slurm/env.sh
dest="$WORK/e3-nsight"
pkg=NsightSystems-linux-cli-public-2026.6.1.251-39333969.deb
sha=3455b6832266542fcf3b5a4c60a3abcdd1340444c7307c9ad20731efbeb0686a
url="https://developer.download.nvidia.com/devtools/repos/ubuntu2404/amd64/$pkg"
mkdir -p "$dest"
cd "$dest"
nsys_bin="$dest/opt/nvidia/nsight-systems-cli/2026.6.1/bin/nsys"
if [[ -x $nsys_bin ]] && singularity exec "$IMAGE" "$nsys_bin" --version; then exit 0; fi
if ! echo "$sha  cli.deb" | sha256sum --check --status; then
    tmp=$(mktemp "$dest/nsys-XXXXXX.deb")
    trap 'rm -f "$tmp"' EXIT
    curl --fail --silent --show-error --location --retry 2 --output "$tmp" "$url"
    echo "$sha  $tmp" | sha256sum --check
    mv "$tmp" cli.deb
fi
singularity exec "$IMAGE" dpkg-deb --extract "$dest/cli.deb" "$dest"
singularity exec "$IMAGE" "$nsys_bin" --version
