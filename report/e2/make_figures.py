"""Figures and checked numbers for the E2 report section.

    python report/e2/make_figures.py

Reads the three sweeps E2 uses and writes:
  figures/speedup_grids.pdf   speedup over eager PyTorch at the 12 grid shapes,
                              A100 + Torch-TensorRT (CUDA Graphs) beside Radeon + HIP graphs
  figures/colab_vs_nyu.pdf    Colab / NYU latency ratio per configuration
  numbers.json                every number the section quotes, recomputed here

The section text is written by hand; `numbers.json` is what to check it against.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
NYU = ROOT / "results/sweep/sweep.csv"
COLAB = ROOT / "results/e2_workload_sensitivity/sweep_colab_a100.csv"
RADEON = ROOT / "results/e2_workload_sensitivity/sweep_proxy.csv"
SUMMARY = ROOT / "results/e2_workload_sensitivity/hpc_a100_summary.json"

PURPLE, TEAL, RUST, GREY = "#4f0f87", "#35746e", "#b34a22", "#6b6b6b"
BATCHES, SEQS = [1, 4, 8, 16], [128, 256, 512]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
})


def medians(df, cfg_col, split=None):
    """Median over repeats of the per-repeat median latency, per (config, batch, seq)."""
    df = df[df["status"] == "ok"]
    if split is not None and "split" in df:
        df = df[df["split"] == split]
    return df.groupby([cfg_col, "batch", "seq_len"])["median_ms"].median().unstack(0)


def geomean(x):
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.log(x).mean()))


def main():
    nyu_all = medians(pd.read_csv(NYU), "config_id")
    nyu = medians(pd.read_csv(NYU), "config_id", "grid")
    colab = medians(pd.read_csv(COLAB), "config_id", "grid")
    rad = medians(pd.read_csv(RADEON), "config")
    n = {}

    # -- A100: unmodified model, TensorRT + CUDA Graphs vs eager -----------------
    sp_a100 = (nyu["eager"] / nyu["trt_cudagraphs"]).unstack()
    n["a100_speedup"] = {f"{b}x{s}": round(sp_a100.loc[b, s], 2) for b in BATCHES for s in SEQS}
    nat = [c for c in nyu_all if c.startswith("trt_") and c != "trt_default_rebuild"] + ["eager"]
    n["natural_winner_all_20"] = nyu_all[nat].idxmin(axis=1).value_counts().to_dict()
    n["cg_vs_default_1x128_ms"] = [round(nyu.loc[(1, 128), "trt_default"], 3),
                                   round(nyu.loc[(1, 128), "trt_cudagraphs"], 3)]

    # where eager beats every compiled config (all 20 shapes, NYU)
    eager_wins = []
    for pre in ["trt_", "gelu_", "ln_"]:
        ks = [c for c in nyu_all if c.startswith(pre) and c != "trt_default_rebuild"] + ["eager"]
        w = nyu_all[ks].idxmin(axis=1)
        for (b, s), c in w.items():
            if c == "eager":
                best = nyu_all.loc[(b, s), [k for k in ks if k != "eager"]].min()
                eager_wins.append({"scenario": pre.rstrip("_"), "shape": f"{b}x{s}",
                                   "eager_ms": round(nyu_all.loc[(b, s), "eager"], 2),
                                   "best_compiled_ms": round(best, 2)})
    n["eager_wins_nyu_20_shapes"] = eager_wins
    for name, X in [("nyu", nyu), ("colab", colab)]:
        n[f"ln_16x512_{name}_ms"] = {"eager": round(X.loc[(16, 512), "eager"], 2),
                                    "ln_cudagraphs": round(X.loc[(16, 512), "ln_cudagraphs"], 2)}

    # -- Radeon: whole-model HIP graph (graph_r1) vs eager --------------------------
    sp_rad = (rad["eager"] / rad["graph_r1"]).unstack()
    n["radeon_speedup_graph_r1"] = {f"{b}x{s}": round(sp_rad.loc[b, s], 2) for b in BATCHES for s in SEQS}
    rad_cfgs = [c for c in rad if c != "eager"]
    n["radeon_best_graph_speedup_range"] = [round(float((rad["eager"].values[:, None] / rad[rad_cfgs]).max(axis=1).min()), 2),
                                            round(float((rad["eager"].values[:, None] / rad[rad_cfgs]).max(axis=1).max()), 2)]
    n["radeon_winner"] = {f"{b}x{s}": c for (b, s), c in rad.idxmin(axis=1).items()}
    n["eager_ms_1x128"] = {"nyu_a100": round(nyu.loc[(1, 128), "eager"], 2),
                           "colab_a100": round(colab.loc[(1, 128), "eager"], 2),
                           "radeon": round(rad.loc[(1, 128), "eager"], 2)}
    n["eager_ms_16x512"] = {"nyu_a100": round(nyu.loc[(16, 512), "eager"], 2),
                            "radeon": round(rad.loc[(16, 512), "eager"], 2)}
    n["radeon_r1_vs_r7_1x128_ms"] = [round(rad.loc[(1, 128), "graph_r1"], 2), round(rad.loc[(1, 128), "graph_r7"], 2)]

    # -- Colab vs NYU -----------------------------------------------------------------
    # The rebuild control is a noise measurement, not a configuration anyone would deploy.
    common = [c for c in nyu if c in colab and c != "trt_default_rebuild"]
    ratio = {c: geomean(colab[c] / nyu[c]) for c in common}
    gpu_bound = [c for c in common if c.startswith("trt_") or c.endswith("_cudagraphs")]
    cpu_bound = [c for c in common if c not in gpu_bound and c != "eager"]
    n["colab_over_nyu_pct"] = {c: round(100 * (r - 1), 1) for c, r in sorted(ratio.items(), key=lambda kv: kv[1])}
    n["colab_over_nyu_group_pct"] = {
        "gpu_bound": round(100 * (geomean([ratio[c] for c in gpu_bound]) - 1), 1),
        "cpu_bound_split_no_graphs": round(100 * (geomean([ratio[c] for c in cpu_bound]) - 1), 1),
        "eager": round(100 * (ratio["eager"] - 1), 1),
    }

    # -- Exact-match agreement, NYU vs Colab ----------------------------------------
    scen = {"natural": lambda c: c.startswith("trt_") and c != "trt_default_rebuild",
            "break_gelu": lambda c: c.startswith("gelu_"), "break_layernorm": lambda c: c.startswith("ln_")}
    for view in ["all", "no_cudagraphs"]:
        same = total = 0
        for f in scen.values():
            ks = [c for c in common if f(c) and (view == "all" or "cudagraphs" not in c)] + ["eager"]
            same += int((nyu[ks].idxmin(axis=1) == colab[ks].idxmin(axis=1)).sum())
            total += len(nyu)
        n[f"exact_match_{view}"] = f"{same}/{total}"

    # -- Fixed-setting regret per scenario (from the analysis summary) ---------------
    s = json.loads(SUMMARY.read_text())["scenarios"]
    n["regret"] = {f"{sc}/{v}": {k: (round(x, 4) if isinstance(x, float) else x)
                                 for k, x in s[sc][v]["verdict"].items()}
                   for sc in s for v in s[sc]}
    n["build_noise_nyu"] = json.loads(SUMMARY.read_text())["build_noise"]

    (OUT / "numbers.json").write_text(json.dumps(n, indent=1, default=str) + "\n")

    # -- Figure 1: two speedup grids on one colour scale ------------------------------
    (OUT / "figures").mkdir(exist_ok=True)
    cmap = LinearSegmentedColormap.from_list("div", [RUST, "#f2f2f2", TEAL])
    norm = LogNorm(vmin=1 / 8, vmax=8)
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), constrained_layout=True)
    for ax, grid, title in [(axes[0], sp_a100, "A100, TensorRT +\nCUDA Graphs"),
                            (axes[1], sp_rad, "Radeon 8060S,\nwhole-model HIP graph")]:
        g = grid.loc[BATCHES, SEQS].values
        ax.imshow(g, cmap=cmap, norm=norm, aspect="auto")
        for i in range(len(BATCHES)):
            for j in range(len(SEQS)):
                v = g[i, j]
                ink = "white" if abs(np.log(v)) > np.log(3) else "#1a1a1a"
                ax.text(j, i, f"{v:.2f}×", ha="center", va="center", fontsize=7, color=ink)
        ax.set_xticks(range(len(SEQS)), SEQS)
        ax.set_yticks(range(len(BATCHES)), BATCHES)
        ax.set_xlabel("tokens per sequence")
        ax.set_title(title)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("batch size")
    fig.savefig(OUT / "figures/speedup_grids.pdf")
    plt.close(fig)

    # -- Figure 2: Colab / NYU ratio per configuration ---------------------------------
    order = sorted(ratio, key=ratio.get)
    fig, ax = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)
    colors = [PURPLE if c in gpu_bound else (GREY if c == "eager" else RUST) for c in order]
    y = np.arange(len(order))
    ax.barh(y, [100 * (ratio[c] - 1) for c in order], color=colors, height=0.7)
    ax.set_yticks(y, order, fontsize=6.5)
    ax.set_xlabel("Colab latency above NYU (%)")
    ax.axvline(0, color="#999", lw=0.6)
    ax.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PURPLE, label="GPU-bound: one engine or CUDA Graphs"),
                       Patch(color=RUST, label="CPU-bound: split, no CUDA Graphs"),
                       Patch(color=GREY, label="eager PyTorch")],
              loc="lower right", fontsize=6, frameon=False)
    fig.savefig(OUT / "figures/colab_vs_nyu.pdf")
    plt.close(fig)
    print(json.dumps({k: n[k] for k in ["colab_over_nyu_group_pct", "exact_match_all", "exact_match_no_cudagraphs",
                                        "eager_ms_1x128", "radeon_best_graph_speedup_range", "eager_wins_nyu_20_shapes"]},
                     indent=1))


if __name__ == "__main__":
    main()
