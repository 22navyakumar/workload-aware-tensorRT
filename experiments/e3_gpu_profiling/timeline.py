"""Plot GPU kernel activity for one representative request per configuration."""
import argparse
import csv
import sqlite3
from pathlib import Path
from statistics import median


def representative_request(folder, name, cases):
    """Read the request nearest the median traced duration, in milliseconds."""
    middle = median(float(r["range_ms"]) for r in cases)
    row = min(cases, key=lambda r: (abs(float(r["range_ms"]) - middle), int(r["iteration"])))
    db = folder / name / "inference.sqlite"
    with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
        start, end = conn.execute("""
            SELECT n.start, n.end FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE COALESCE(n.text, s.value) = ? AND n.end IS NOT NULL
        """, (f"e3/inference/{row['iteration']}",)).fetchone()
        kernels = conn.execute("""
            SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE start < ? AND end > ?
        """, (end, start)).fetchall()
    intervals = [((max(left, start) - start) / 1e6, (min(right, end) - max(left, start)) / 1e6)
                 for left, right in kernels]
    return (end - start) / 1e6, intervals


def timeline(folder, out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator

    with (folder / "iterations.csv").open() as f:
        rows = list(csv.DictReader(f))
    names = list(dict.fromkeys(r["config_id"] for r in rows))
    fig, ax = plt.subplots(figsize=(9.6, 1.9 + 0.55 * len(names)), layout="constrained")
    labels = {
        "trt_default": "Default TensorRT",
        "gelu_mbs5": "GELU in PyTorch",
        "gelu_cudagraphs": "GELU in PyTorch\nwith CUDA Graphs",
    }
    for i, name in enumerate(names):
        cases = [r for r in rows if r["config_id"] == name]
        duration, intervals = representative_request(folder, name, cases)
        ax.broken_barh([(0, duration)], (i - 0.23, 0.46), facecolors="#e1e7ed")
        ax.broken_barh(intervals, (i - 0.23, 0.46), facecolors="#145681")
        ax.annotate(f"{duration:.2f} ms", (duration, i), (5, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.set_yticks(range(len(names)), [labels.get(n, n) for n in names])
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.12)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.set_xlabel("Time from request start in Nsight Systems (ms)")
    ax.set_title(f"DistilBERT GPU activity at batch {rows[0]['batch']}, {rows[0]['seq_len']} tokens",
                 loc="left", weight="bold", pad=10)
    ax.grid(axis="x", color="#d7dce1", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(color="#145681", label="GPU kernel running"),
                        Patch(color="#e1e7ed", label="No GPU kernel running")],
               loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    timeline(args.folder, args.out)
