"""Phase 3: sweep compiler settings and record partition structure and latency for each one.

Grid per workload:
  min_block_size (configs/workloads.yaml) x strategy (fast / global), with no forced fallbacks
  + forced fallbacks (gelu / attention / layernorm) x forced_fallback_min_block_sizes x strategy
For each config: a dry-run partition map (ops per region), a real compile (compile time, region counts),
latency, memory and numerical agreement with eager. One row per config in results/e1_partitioning/sweep.csv.
Rows already marked ok are skipped, so a timed-out job can simply be resubmitted.

Usage:
  python experiments/e1_partitioning/sweep.py            # reference workload
  python experiments/e1_partitioning/sweep.py --extra    # + extra workloads from e1_config.yaml
  python experiments/e1_partitioning/sweep.py --fresh    # discard previous sweep.csv
"""
import argparse
import json
import math

from common import (
    RESULTS, append_row, benchmark, build_inputs, build_model, cleanup, compile_variant, config_id,
    done_ids, load_configs, numerics, run_once,
)
from partition_map import partition_map, save_map

SWEEP_CSV = RESULTS / "sweep.csv"
METRICS = ["compile_s", "median_ms", "p95_ms", "throughput_seq_per_s", "peak_mem_mb",
           "max_abs_diff", "mean_abs_diff", "cosine_sim"]
STRUCTURE = ["n_trt_regions", "n_torch_regions", "n_boundaries", "n_trt_ops", "n_torch_ops"]


def grid(shared, e1):
    """(min_block_size, strategy, forced) triples to run for each workload."""
    configs = []
    for strategy in e1["strategies"]:
        for mbs in shared["compiler_settings"]["min_block_size"]:
            configs.append((mbs, strategy, "none"))
        for forced in e1["forced_fallbacks"]:
            if forced != "none":
                for mbs in e1["forced_fallback_min_block_sizes"]:
                    configs.append((mbs, strategy, forced))
    return configs


def empty_row(shared, batch, seq_len, mbs, strategy, forced, cid):
    row = {"config_id": cid, "model": shared["model"], "batch": batch, "seq_len": seq_len,
           "min_block_size": mbs, "strategy": strategy, "forced": forced, "status": "ok"}
    row.update({k: math.nan for k in METRICS + STRUCTURE})
    row.update({"fallback_ops": "", "eager_median_ms": math.nan, "speedup_vs_eager": math.nan})
    return row


def run_config(model, inputs, ref, eager_ms, shared, e1, batch, seq_len, mbs, strategy, forced, bench_kw):
    cid = config_id(batch, seq_len, mbs, strategy, forced)
    row = empty_row(shared, batch, seq_len, mbs, strategy, forced, cid)
    row["eager_median_ms"] = eager_ms
    trt = None
    try:
        dry, _ = compile_variant(model, inputs, e1, mbs, strategy, forced, dryrun=True)
        dry_map = partition_map(dry)
        save_map(dry_map, cid, "dryrun")
        del dry
        cleanup()

        trt, row["compile_s"] = compile_variant(model, inputs, e1, mbs, strategy, forced)
        real_map = partition_map(trt)
        save_map(real_map, cid, "compiled")
        row.update({k: real_map[k] for k in STRUCTURE})
        row["n_trt_ops"] = dry_map["n_trt_ops"]  # engine internals are only visible in the dry run
        row["fallback_ops"] = json.dumps(real_map["fallback_ops"])

        row.update(benchmark(trt, inputs, **bench_kw))
        row.update(numerics(ref, run_once(trt, inputs)))
        row["speedup_vs_eager"] = eager_ms / row["median_ms"]
    except Exception as exc:  # record the failure (e.g. OOM, unsupported op) and keep sweeping
        row["status"] = f"error: {type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}"
    finally:
        del trt
        cleanup()
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", action="store_true", help="also run e1_config.yaml extra_workloads")
    parser.add_argument("--fresh", action="store_true", help="delete the previous sweep.csv first")
    args = parser.parse_args()

    shared, e1 = load_configs()
    bench_kw = dict(warmup=shared["warmup_iters"], iters=shared["timed_iters"], settle_s=shared.get("settle_s", 0.0))
    workloads = [e1["reference_workload"]] + (e1["extra_workloads"] if args.extra else [])
    if args.fresh and SWEEP_CSV.exists():
        SWEEP_CSV.unlink()
    done = done_ids(SWEEP_CSV)
    configs = grid(shared, e1)

    model = build_model(shared)
    for wl in workloads:
        batch, seq_len = wl["batch"], wl["seq_len"]
        inputs = build_inputs(model, batch, seq_len)
        ref = run_once(model, inputs)
        eager = benchmark(model, inputs, **bench_kw)
        eager_id = f"b{batch}_s{seq_len}_eager"
        if eager_id not in done:
            row = empty_row(shared, batch, seq_len, "", "eager", "none", eager_id)
            row.update({**eager, "compile_s": 0.0, "max_abs_diff": 0.0, "mean_abs_diff": 0.0,
                        "cosine_sim": 1.0, "eager_median_ms": eager["median_ms"], "speedup_vs_eager": 1.0})
            append_row(SWEEP_CSV, row)
        print(f"== workload b={batch} s={seq_len}: eager {eager['median_ms']:.3f} ms, {len(configs)} configs")

        for i, (mbs, strategy, forced) in enumerate(configs, 1):
            cid = config_id(batch, seq_len, mbs, strategy, forced)
            if cid in done:
                print(f"[{i}/{len(configs)}] {cid}: done, skipping")
                continue
            row = run_config(model, inputs, ref, eager["median_ms"], shared, e1,
                             batch, seq_len, mbs, strategy, forced, bench_kw)
            append_row(SWEEP_CSV, row)
            if row["status"] == "ok":
                print(f"[{i}/{len(configs)}] {cid}: {row['median_ms']:.3f} ms "
                      f"({row['speedup_vs_eager']:.2f}x), {row['n_trt_regions']} TRT / "
                      f"{row['n_torch_regions']} PT regions, compile {row['compile_s']:.0f}s")
            else:
                print(f"[{i}/{len(configs)}] {cid}: {row['status']}")
    print(f"-> {SWEEP_CSV}")


if __name__ == "__main__":
    main()
