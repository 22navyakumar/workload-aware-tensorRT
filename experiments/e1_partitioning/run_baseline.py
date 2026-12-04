"""Phase 1: PyTorch eager vs default Torch-TensorRT at the reference workload.

Writes results/e1_partitioning/baseline.csv (one row per backend) and prints the speedup.
Usage:  python experiments/e1_partitioning/run_baseline.py [--batch B --seq-len S]
"""
import argparse

from common import (
    RESULTS, append_row, benchmark, build_inputs, build_model, cleanup, compile_variant,
    load_configs, numerics, run_once,
)


def main():
    shared, e1 = load_configs()
    ref_wl = e1["reference_workload"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=ref_wl["batch"])
    parser.add_argument("--seq-len", type=int, default=ref_wl["seq_len"])
    args = parser.parse_args()
    bench_kw = dict(warmup=shared["warmup_iters"], iters=shared["timed_iters"], settle_s=shared.get("settle_s", 0.0))

    model = build_model(shared)
    inputs = build_inputs(model, args.batch, args.seq_len)
    ref = run_once(model, inputs)
    out_csv = RESULTS / "baseline.csv"

    eager = benchmark(model, inputs, **bench_kw)
    append_row(out_csv, {
        "backend": "eager", "model": shared["model"], "batch": args.batch, "seq_len": args.seq_len,
        "compile_s": 0.0, **eager, "max_abs_diff": 0.0, "mean_abs_diff": 0.0, "cosine_sim": 1.0,
    })

    d = e1["default_setting"]
    trt, compile_s = compile_variant(model, inputs, e1, d["min_block_size"], d["strategy"], d["forced"])
    trt_metrics = benchmark(trt, inputs, **bench_kw)
    agree = numerics(ref, run_once(trt, inputs))
    append_row(out_csv, {
        "backend": "trt_default", "model": shared["model"], "batch": args.batch, "seq_len": args.seq_len,
        "compile_s": compile_s, **trt_metrics, **agree,
    })
    del trt
    cleanup()

    print(f"workload b={args.batch} s={args.seq_len}  model={shared['model']}")
    print(f"eager        median {eager['median_ms']:.3f} ms   p95 {eager['p95_ms']:.3f} ms")
    print(f"trt default  median {trt_metrics['median_ms']:.3f} ms   p95 {trt_metrics['p95_ms']:.3f} ms"
          f"   compile {compile_s:.1f} s")
    print(f"speedup      {eager['median_ms'] / trt_metrics['median_ms']:.2f}x")
    print(f"numerics     max|diff| {agree['max_abs_diff']:.3e}   cosine {agree['cosine_sim']:.6f}")
    print(f"-> {out_csv}")


if __name__ == "__main__":
    main()
