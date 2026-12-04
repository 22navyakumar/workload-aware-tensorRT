"""Write e2_colab.ipynb: a self-contained Colab notebook that replicates the shared
A100 sweep on a Colab A100 and builds the E2 report from both runs.

    python experiments/e2_workload_sensitivity/make_colab.py

The repo files the run needs are packed into the notebook as a base64 tarball, so
the notebook does not depend on GitHub access or on which branch is pushed.
Re-run this script after changing any bundled file.
"""
from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "e2_colab.ipynb"

BUNDLE = [
    "configs/workloads.yaml",
    "harness/__init__.py", "harness/bench.py", "harness/compile.py", "harness/configs.py",
    "harness/model.py", "harness/sweep.py", "harness/trt.py",
    "experiments/e2_workload_sensitivity/analyze.py",
    "experiments/e2_workload_sensitivity/backends.py",
    "experiments/e2_workload_sensitivity/report.py",
    "experiments/e2_workload_sensitivity/report_common.py",
    "tests/test_e2_analyze.py",
    "results/e2_workload_sensitivity/hpc_a100_summary.json",
    "results/e2_workload_sensitivity/env_hpc_a100.json",
]

# The HPC run's stack (configs/environment.md). Matching it keeps the comparison about
# the machine, not the software.
TORCH_TRT = "2.14.0"
TRANSFORMERS = "5.22.2"


def bundle_b64() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in BUNDLE:
            tar.add(ROOT / rel, arcname=rel)
    return base64.b64encode(buf.getvalue()).decode()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def cells(b64):
    return [
        md(f"""
# E2 — Workload sensitivity: Colab A100 replication

Runs the team's shared Torch-TensorRT sweep (`harness/sweep.py`, the same 17 configs as
the NYU HPC run) over the 12 grid shapes on a **Colab A100**, then builds the E2 report
comparing this run with the HPC A100 run (job 29729).

**Before you start**
1. *Runtime → Change runtime type →* **A100 GPU**. Keep the same GPU for the whole run:
   the HPC data is an A100-SXM4-40GB, and the proposal holds the GPU fixed.
2. Pro+ lets the runtime keep going with the tab closed (*background execution*). The
   sweep takes roughly **1.5–2 hours**, most of it building TensorRT engines.
3. *Runtime → Run all.* Step 1 asks for Google Drive access; everything is written to
   `MyDrive/e2_workload_sensitivity/`.

**If the runtime disconnects:** run all again. The VM is new, so the install repeats,
but the sweep skips every (config, shape) already in the CSV on Drive and carries on.

Pinned to the HPC stack: `torch-tensorrt=={TORCH_TRT}` (pulls the matching torch and
TensorRT) and `transformers=={TRANSFORMERS}`.
"""),
        md("## 0 · Check the GPU"),
        code("""
import subprocess
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True)
print(smi.stdout or smi.stderr)
GPU = smi.stdout.strip()
assert GPU, "No NVIDIA GPU. Runtime -> Change runtime type -> A100 GPU."
if "A100" not in GPU:
    print("WARNING: not an A100. The HPC run is on an A100, so a different card changes the comparison.\\n"
          "Switch the runtime to A100 unless you mean to compare GPUs.")
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout.split("\\n")[2])  # driver / max CUDA line
"""),
        md("## 1 · Drive and code"),
        code(f"""
from google.colab import drive
drive.mount("/content/drive")
OUT = "/content/drive/MyDrive/e2_workload_sensitivity"
import os; os.makedirs(OUT, exist_ok=True)

# Repo files for this run, packed by experiments/e2_workload_sensitivity/make_colab.py.
BUNDLE = "{b64}"
import base64, io, tarfile
REPO = "/content/repo"
os.makedirs(REPO, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz") as t:
    t.extractall(REPO, filter="data")
os.chdir(REPO)
print("unpacked to", REPO); print(OUT)
"""),
        md(f"""
## 2 · Install

Torch-TensorRT {TORCH_TRT} is built for CUDA 13, so the driver must support CUDA 13.0 or
newer (the line printed in step 0). If it does not, this cell falls back to the
Torch-TensorRT release that matches Colab's own torch, and the report records the
different versions.
"""),
        code(f"""
import re, subprocess, sys
line = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
cuda = float(re.search(r"CUDA Version: (\\d+\\.\\d+)", line).group(1))
if cuda >= 13.0:
    pkgs = ["torch-tensorrt=={TORCH_TRT}", "transformers=={TRANSFORMERS}"]
else:
    import importlib.metadata as md
    tv = md.version("torch").split("+")[0]
    mm = ".".join(tv.split(".")[:2])
    print(f"driver supports CUDA {{cuda}} < 13.0: using Colab's torch {{tv}} with torch-tensorrt {{mm}}.*")
    pkgs = [f"torch-tensorrt=={{mm}}.*", f"torch=={{tv}}", "transformers=={TRANSFORMERS}"]
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs, "pyyaml", "pandas", "matplotlib", "pytest"],
                   capture_output=True, text=True)
print(r.stdout[-2000:], r.stderr[-3000:])
assert r.returncode == 0, "pip install failed (see above)"
# Everything torch-related runs in fresh subprocesses below, so no runtime restart is needed.
"""),
        code("""
import json, subprocess, sys, datetime
probe = r'''
import json, platform, torch, torch_tensorrt, tensorrt, transformers, subprocess
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().split(", ")
print(json.dumps({"gpu": torch.cuda.get_device_name(0), "driver": smi[1], "torch": torch.__version__,
  "torch_tensorrt": torch_tensorrt.__version__, "tensorrt": tensorrt.__version__,
  "transformers": transformers.__version__, "python": platform.python_version()}))
'''
r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-3000:]
ENV = json.loads(r.stdout.strip().splitlines()[-1])
ENV["run"] = f"Google Colab, {datetime.date.today().isoformat()}"
json.dump(ENV, open(f"{OUT}/env_colab_a100.json", "w"), indent=2)
hpc = json.load(open("results/e2_workload_sensitivity/env_hpc_a100.json"))
for k in ["gpu", "torch", "torch_tensorrt", "tensorrt", "transformers"]:
    print(f"{k:15s} colab: {ENV.get(k)!s:28s} hpc: {hpc.get(k)}")
"""),
        md("## 3 · Unit tests"),
        code("""
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], capture_output=True, text=True)
print(r.stdout[-1500:])
TESTS = (r.stdout.strip().splitlines() or ["not run"])[-1]
assert r.returncode == 0, "unit tests failed"
"""),
        md("""
## 4 · Smoke test (≈2 min)

Four configs on one shape (batch 1 × 128): plain PyTorch, one engine, forced GELU fallback,
and CUDA Graphs over forced LayerNorm fallback. If this fails, the full sweep would too.
"""),
        code("""
import pandas as pd
smoke = "/content/smoke.csv"
if os.path.exists(smoke): os.remove(smoke)
!cd /content/repo && python -m harness.sweep --out {smoke} --split grid --limit 1 --repeats 1 --configs eager,trt_default,gelu_mbs5,ln_cudagraphs
s = pd.read_csv(smoke)
display(s[["config_id", "status", "median_ms", "compile_s", "n_trt_blocks", "n_torch_blocks", "max_abs_diff", "error"]])
assert (s["status"] == "ok").all(), "smoke test failed: read the error column before running the full sweep"
"""),
        md("""
## 5 · Full sweep (≈1.5–2 h)

17 configs × 12 shapes, 5 repeats each, appended to Drive as it goes. Resumable: re-running
this cell skips everything already in the CSV. Expect 12 `ln_global` build errors — the same
Torch-TensorRT failure the HPC run recorded.
"""),
        code("""
SWEEP = f"{OUT}/sweep_colab_a100.csv"
!cd /content/repo && python -m harness.sweep --out "{SWEEP}" --split grid
"""),
        md("## 6 · Analyze and build the report"),
        code("""
!cd /content/repo && python experiments/e2_workload_sensitivity/analyze.py --shared "{SWEEP}" --label colab_a100 --env "{OUT}/env_colab_a100.json" --out-dir "{OUT}"
!cd /content/repo && python experiments/e2_workload_sensitivity/report.py results/e2_workload_sensitivity/hpc_a100_summary.json "{OUT}/colab_a100_summary.json" --tests "{TESTS}" --out "{OUT}/report.html"
"""),
        code("""
from IPython.display import HTML, display
display(HTML(open(f"{OUT}/report.html").read()))
"""),
        md("""
## 7 · Bring the results back

Everything is in `MyDrive/e2_workload_sensitivity/`:

| file | what |
|---|---|
| `sweep_colab_a100.csv` | raw rows, same schema as `results/sweep/sweep.csv` |
| `env_colab_a100.json` | GPU, driver and package versions of this run |
| `colab_a100_summary.json` | E2 analysis of this run |
| `colab_a100_*_best_config.png`, `*_slowdown.png` | heatmaps per scenario and view |
| `report.html` | the E2 report, HPC run vs this run |

Download the folder (or zip it with the cell below) and hand it back so it can be committed
to the `e2-workload-sensitivity` branch.
"""),
        code("""
import shutil
z = shutil.make_archive("/content/e2_colab_results", "zip", OUT)
from google.colab import files
files.download(z)
"""),
    ]


def main():
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": cells(bundle_b64()),
    }
    for c in nb["cells"]:
        c.setdefault("id", f"c{nb['cells'].index(c):02d}")
    OUT.write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
