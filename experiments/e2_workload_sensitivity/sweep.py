"""E2 sweep: every configuration x every (batch, seq_len) workload.

    python experiments/e2_workload_sensitivity/sweep.py --family trt     # NVIDIA + torch_tensorrt
    python experiments/e2_workload_sensitivity/sweep.py --family proxy   # graph-capture stand-in

Model, precision, shapes and iteration counts come from configs/workloads.yaml.
One CSV row per (config, batch, seq_len, repeat). Rows are appended as they are
measured, so an interrupted sweep keeps what it finished.

Within a shape, every config is built once, then timed `--repeats` times in a
freshly shuffled order each repeat, so slow drift (clocks, thermals) spreads
across configs instead of landing on whichever ran last.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import random
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness.bench import benchmark  # noqa: E402
from harness.model import load_model, make_inputs  # noqa: E402
import backends  # noqa: E402

FIELDS = ["family", "config", "batch", "seq_len", "repeat", "status", "median_ms", "p95_ms",
          "throughput_seq_per_s", "peak_mem_mb", "max_abs_diff", "build_s",
          "accel_regions", "eager_regions", "error"]


def environment(family, model_name):
    env = {
        "family": family,
        "model": model_name,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "python": platform.python_version(),
    }
    try:
        import transformers
        env["transformers"] = transformers.__version__
    except ImportError:
        pass
    if family == "trt":
        import tensorrt
        import torch_tensorrt
        env["torch_tensorrt"] = torch_tensorrt.__version__
        env["tensorrt"] = tensorrt.__version__
    return env


def free():
    gc.collect()
    torch.cuda.empty_cache()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=["trt", "proxy"], required=True)
    ap.add_argument("--config-file", default=str(ROOT / "configs/workloads.yaml"))
    ap.add_argument("--out", default=None, help="CSV path (default results/e2_workload_sensitivity/sweep_<family>.csv)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batch", type=int, nargs="*", help="override batch sizes")
    ap.add_argument("--seq", type=int, nargs="*", help="override sequence lengths")
    ap.add_argument("--configs", nargs="*", help="subset of config names")
    ap.add_argument("--warmup", type=int, help="override warmup_iters")
    ap.add_argument("--iters", type=int, help="override timed_iters")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config_file).read_text())
    assert cfg["precision"] == "fp16", "E2 holds precision at fp16"
    batches = args.batch or cfg["batch_sizes"]
    seqs = args.seq or cfg["seq_lens"]
    warmup = args.warmup or cfg["warmup_iters"]
    iters = args.iters or cfg["timed_iters"]
    configs = (backends.trt_configs(cfg["compiler_settings"]["min_block_size"])
               if args.family == "trt" else list(backends.PROXY_CONFIGS))
    if args.configs:
        configs = [c for c in configs if c in args.configs]

    out = Path(args.out or ROOT / f"results/e2_workload_sensitivity/sweep_{args.family}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    model = load_model(cfg["model"])
    max_pos = getattr(model.config, "max_position_embeddings", None)
    env = environment(args.family, cfg["model"])
    env.update(repeats=args.repeats, warmup_iters=warmup, timed_iters=iters, max_position_embeddings=max_pos)
    out.with_suffix(".env.json").write_text(json.dumps(env, indent=2) + "\n")
    print(json.dumps(env), flush=True)

    rng = random.Random(args.seed)
    new = not out.exists()
    with out.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()

        def emit(**row):
            w.writerow({"family": args.family, **row})
            fh.flush()

        for b in batches:
            for s in seqs:
                if max_pos and s > max_pos:
                    for c in configs:
                        emit(config=c, batch=b, seq_len=s, repeat=0, status="exceeds_model_max",
                             error=f"seq_len {s} > max_position_embeddings {max_pos}")
                    print(f"[skip] b={b} s={s}: exceeds model max {max_pos}", flush=True)
                    continue
                inputs = make_inputs(b, s, vocab_size=model.config.vocab_size)
                with torch.inference_mode():
                    ref = backends.Encoder(model)(*inputs).float()

                built = {}
                for c in configs:
                    try:
                        built[c] = backends.build(c, model, inputs)
                        with torch.inference_mode():
                            o = built[c].fn(*inputs)
                        built[c].diff = (o.float() - ref).abs().max().item()
                    except torch.cuda.OutOfMemoryError as e:
                        built.pop(c, None)
                        free()
                        emit(config=c, batch=b, seq_len=s, repeat=0, status="oom", error=str(e)[:200])
                    except Exception as e:  # compile failure is a result, not a crash
                        built.pop(c, None)
                        free()
                        emit(config=c, batch=b, seq_len=s, repeat=0, status="build_error",
                             error=f"{type(e).__name__}: {e}"[:300])
                        print(f"[error] {c} b={b} s={s}: {type(e).__name__}: {e}", flush=True)

                for r in range(args.repeats):
                    order = list(built)
                    rng.shuffle(order)
                    for c in order:
                        bi = built[c]
                        try:
                            m = benchmark(bi.fn, inputs, warmup=warmup, iters=iters)
                        except torch.cuda.OutOfMemoryError as e:
                            emit(config=c, batch=b, seq_len=s, repeat=r, status="oom", error=str(e)[:200])
                            continue
                        emit(config=c, batch=b, seq_len=s, repeat=r, status="ok", **m,
                             max_abs_diff=bi.diff, build_s=round(bi.build_s, 3),
                             accel_regions=bi.accel_regions, eager_regions=bi.eager_regions, error="")
                        print(f"b={b:>2} s={s:>4} r={r} {c:<18} {m['median_ms']:8.3f} ms", flush=True)
                del built, ref, inputs
                free()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
