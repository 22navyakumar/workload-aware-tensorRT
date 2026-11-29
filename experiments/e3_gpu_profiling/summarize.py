"""Summarize the synchronized E3 inference ranges in an Nsight Systems SQLite export."""
import argparse
import csv
import json
import sqlite3
from pathlib import Path
from statistics import median


def read_iterations(database, count):
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        ranges = db.execute("""
            SELECT COALESCE(n.text, s.value), n.start, n.end
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE COALESCE(n.text, s.value) LIKE 'e3/inference/%' AND n.end IS NOT NULL
            ORDER BY n.start
        """).fetchall()
        if [r[0] for r in ranges] != [f"e3/inference/{i}" for i in range(count)]:
            raise ValueError(f"{database}: expected {count} consecutive labeled inference ranges")
        rows = []
        for i, (_, start, end) in enumerate(ranges):
            kernels = db.execute("""
                SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL
                WHERE start < ? AND end > ? ORDER BY start, end
            """, (end, start)).fetchall()
            if not kernels:
                raise ValueError(f"{database}: no CUDA kernel activity in inference {i}")
            # A100 streams can overlap. Count each nanosecond covered by a kernel once.
            covered, previous_end = 0, start
            for left, right in kernels:
                right = min(right, end)
                covered += max(0, right - max(left, previous_end))
                previous_end = max(previous_end, right)
            rows.append({
                "iteration": i, "kernels": len(kernels), "range_ms": (end - start) / 1e6,
                "kernel_covered_ms": covered / 1e6, "no_kernel_ms": (end - start - covered) / 1e6,
            })
    return rows


def summarize(folder, config_ids):
    summaries, iterations = [], []
    for config_id in config_ids:
        case = folder / config_id
        timing = json.loads((case / "torch.json").read_text())
        capture = json.loads((case / "nsys.json").read_text())
        for key in ("config_id", "scenario", "model", "batch", "seq_len", "settings", "cudagraphs",
                    "seed", "iterations", "gpu", "partition", "precision", "job_id", "host",
                    "torch", "cuda", "torch_tensorrt", "tensorrt", "transformers"):
            if capture[key] != timing[key]:
                raise ValueError(f"{case}: captures disagree on {key}")
        events = json.loads((case / "inference.pt.trace.json").read_text())["traceEvents"]
        markers = [e.get("name") for e in events if e.get("cat") == "user_annotation" and e.get("ph") == "X"
                   and e.get("name", "").startswith("e3/inference/")]
        expected = [f"e3/inference/{i}" for i in range(capture["iterations"])]
        if len(markers) != len(expected) or set(markers) != set(expected):
            raise ValueError(f"{case}: missing or repeated PyTorch inference annotations")
        if not any(e.get("cat") == "kernel" for e in events):
            raise ValueError(f"{case}: PyTorch trace has no CUDA kernel events; check CUPTI")
        rows = read_iterations(case / "inference.sqlite", capture["iterations"])
        part = capture["partition"]
        identity = {k: capture[k] for k in ("config_id", "scenario", "batch", "seq_len")}
        summaries.append({
            **identity, "trt_blocks": part["n_trt_blocks"] if part else 0,
            "fallback_blocks": part["n_torch_blocks"] if part else 0,
            "unprofiled_median_ms": median(r["median_ms"] for r in timing["timings"]),
            "median_kernels": median(r["kernels"] for r in rows),
            "median_trace_range_ms": median(r["range_ms"] for r in rows),
            "median_kernel_covered_ms": median(r["kernel_covered_ms"] for r in rows),
            "median_no_kernel_ms": median(r["no_kernel_ms"] for r in rows),
        })
        iterations.extend({**identity, **r} for r in rows)
    # Publish the comparison only after all requested cases have been validated.
    for name, data in [("iterations.csv", iterations), ("summary.csv", summaries)]:
        with (folder / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("configs", nargs="+")
    args = parser.parse_args()
    summarize(args.folder, args.configs)
