"""Capture one DistilBERT configuration in a fresh process on the project GPU."""
import argparse
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path


def capture(args):
    import torch
    from torch import profiler
    from torch.cuda import profiler as cuda_profiler

    from harness import configs
    from harness.bench import benchmark
    from harness.model import load_model, make_inputs
    from harness.sweep import agreement, settle
    from harness.trt import EncoderWrapper, compile_config, first_tensor, partition_summary, runnable

    if not torch.cuda.is_available():
        raise RuntimeError("E3 capture needs a CUDA GPU. Submit slurm/e3_profile.sbatch on NYU Burst.")
    spec = configs.load_spec()
    (cfg,) = configs.configs(spec, [args.config])
    eager = EncoderWrapper(load_model(spec["model"])).eval()
    model_config = eager.model.config
    if args.seq_len > model_config.max_position_embeddings:
        raise ValueError(f"This model supports up to {model_config.max_position_embeddings} tokens.")
    inputs = make_inputs(args.batch, args.seq_len, vocab_size=model_config.vocab_size, seed=0)
    with torch.inference_mode():
        reference = eager(*inputs)
    module = eager
    partition = None
    if cfg["backend"] == "trt":
        module = compile_config(eager, inputs, cfg.get("settings"))
        partition = partition_summary(module)

    with torch.inference_mode(), runnable(module, cfg.get("cudagraphs", False)) as fn:
        diff, cosine = agreement(first_tensor(fn(*inputs)), reference)
        settle(fn, inputs, spec["settle_s"])
        timings = []
        if args.tool == "torch":
            # Collect the same timing repeats as E4 before enabling either profiler.
            for _ in range(spec["repeats"]):
                timings.append(benchmark(fn, inputs, spec["warmup_iters"], spec["timed_iters"]))
        for _ in range(spec["warmup_iters"]):
            fn(*inputs)
        torch.cuda.synchronize()

        def inference(index, scope):
            with scope(f"e3/inference/{index}"):
                fn(*inputs)
                # Match the isolated-request benchmark and bound GPU work inside each range.
                torch.cuda.synchronize()

        if args.tool == "torch":
            trace = args.out / "inference.pt.trace.json"
            with profiler.profile(
                activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
                schedule=profiler.schedule(wait=0, warmup=1, active=args.iterations, repeat=1),
                on_trace_ready=lambda session: session.export_chrome_trace(str(trace)),
            ) as prof:
                fn(*inputs)
                torch.cuda.synchronize()
                prof.step()
                for i in range(args.iterations):
                    inference(i, profiler.record_function)
                    prof.step()
        else:
            with cuda_profiler.profile():
                for i in range(args.iterations):
                    inference(i, torch.cuda.nvtx.range)

    metadata = {
        "config_id": cfg["id"], "scenario": cfg["scenario"], "settings": cfg.get("settings", {}),
        "cudagraphs": cfg.get("cudagraphs", False), "model": spec["model"],
        "precision": str(next(eager.parameters()).dtype), "batch": args.batch, "seq_len": args.seq_len,
        "seed": 0, "iterations": args.iterations, "warmup_iters": spec["warmup_iters"],
        "settle_s": spec["settle_s"], "tool": args.tool, "partition": partition,
        "max_abs_diff": diff, "cos_sim": cosine, "host": platform.node(),
        "job_id": os.environ.get("SLURM_JOB_ID"), "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "torch_tensorrt": version("torch-tensorrt"), "tensorrt": version("tensorrt-cu13"),
        "transformers": version("transformers"),
    }
    if timings:
        metadata["timed_iters_per_repeat"] = spec["timed_iters"]
        metadata["timings"] = timings
    (args.out / f"{args.tool}.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", choices=("torch", "nsys"), required=True)
    parser.add_argument("--config", required=True, help="Named config in configs/workloads.yaml")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True, help="Directory for this configuration")
    args = parser.parse_args()
    if min(args.batch, args.seq_len, args.iterations) < 1:
        parser.error("batch, sequence length and iterations must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    capture(args)


if __name__ == "__main__":
    main()
