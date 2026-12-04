"""Phase 0 smoke test: print versions, check the GPU, and confirm TensorRT can compile.

Usage:  python hpc/check_env.py [--write PATH]   (--write records the versions in PATH)
"""
import argparse
import platform
import subprocess
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def driver_version():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        )
        return out.stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", type=Path, help="record the versions in this file")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "No GPU visible: run on a GPU node and pass --nv to apptainer."
    import tensorrt
    import torch_tensorrt
    import transformers

    info = {
        "GPU": torch.cuda.get_device_name(),
        "Driver / CUDA": f"{driver_version()} / CUDA {torch.version.cuda}",
        "PyTorch": torch.__version__,
        "Torch-TensorRT / TensorRT": f"{torch_tensorrt.__version__} / {tensorrt.__version__}",
        "transformers": transformers.__version__,
        "Python": platform.python_version(),
    }
    for key, value in info.items():
        print(f"{key:28s} {value}")

    # Compile a tiny FP16 MLP: proves the TensorRT build and run path works end to end.
    model = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 8))
    model = model.half().cuda().eval()
    x = torch.randn(4, 64, device="cuda", dtype=torch.half)
    trt_model = torch_tensorrt.compile(model, ir="dynamo", inputs=[x], enabled_precisions={torch.half})
    with torch.inference_mode():
        err = (trt_model(x) - model(x)).abs().max().item()
    print(f"TensorRT smoke test OK (max abs diff vs eager = {err:.2e})")

    if args.write:
        lines = ["# Environment (recorded by hpc/check_env.py)"]
        lines += [f"- {key}: {value}" for key, value in info.items()]
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text("\n".join(lines) + "\n")
        print(f"Wrote {args.write}")


if __name__ == "__main__":
    main()
