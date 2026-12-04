"""Phase 4: figures and a summary table from sweep.csv and the partition maps. No GPU needed.

Writes to results/e1_partitioning/:
  figures/latency_vs_min_block_size.png   latency vs min_block_size, one line per partitioner
  figures/latency_vs_boundaries.png       latency vs number of TRT/PyTorch boundaries
  figures/partition_maps.png              region strips for representative configs
  summary.md                              best / default / eager per workload, all configs, failures
Usage:  python experiments/e1_partitioning/analyze.py [--results DIR]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

# Reference categorical palette (slots 1-3, validated as a set) and recessive ink.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STRATEGY_COLOR = {"fast": BLUE, "global": ORANGE}
BACKEND_COLOR = {"tensorrt": BLUE, "pytorch": ORANGE}
FORCED_MARKER = {"none": "o", "gelu": "^", "attention": "s", "layernorm": "D"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "lines.linewidth": 2, "lines.markersize": 7, "legend.frameon": False, "figure.dpi": 150,
})


def load_sweep(results):
    df = pd.read_csv(results / "sweep.csv")
    # A resubmitted sweep may retry a failed config: keep the most recent row per config.
    return df.drop_duplicates("config_id", keep="last").reset_index(drop=True)


def workloads(df):
    return sorted({(int(b), int(s)) for b, s in zip(df["batch"], df["seq_len"])})


def wl_label(batch, seq_len):
    return f"batch {batch}, seq {seq_len}"


def eager_ms(df, batch, seq_len):
    rows = df[(df.strategy == "eager") & (df.batch == batch) & (df.seq_len == seq_len)]
    return rows["median_ms"].iloc[0] if len(rows) else None


def plot_latency_vs_mbs(df, out):
    ok = df[(df.status == "ok") & (df.strategy != "eager") & (df.forced == "none")]
    wls = workloads(ok)
    if not wls:
        return
    fig, axes = plt.subplots(1, len(wls), figsize=(5.2 * len(wls), 3.8), squeeze=False)
    for ax, (b, s) in zip(axes[0], wls):
        sub = ok[(ok.batch == b) & (ok.seq_len == s)]
        for strategy, color in STRATEGY_COLOR.items():
            line = sub[sub.strategy == strategy].sort_values("min_block_size")
            if line.empty:
                continue
            x = line["min_block_size"].astype(int)
            ax.plot(x, line["median_ms"], marker="o", color=color, label=f"{strategy} partitioner")
            ax.fill_between(x, line["median_ms"], line["p95_ms"], color=color, alpha=0.12, linewidth=0)
        eager = eager_ms(df, b, s)
        if eager is not None:
            ax.axhline(eager, color=INK_2, linestyle="--", linewidth=1)
            ax.annotate(f"PyTorch eager {eager:.2f} ms", (1, eager), xycoords=("axes fraction", "data"),
                        xytext=(-4, 4), textcoords="offset points", ha="right", color=INK_2, fontsize=8)
        ax.set_xscale("log")
        ticks = sorted(sub["min_block_size"].astype(int).unique())
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_ylim(bottom=0)
        ax.set_xlabel("min_block_size")
        ax.set_ylabel("latency, ms (line = median, band to p95)")
        ax.set_title(wl_label(b, s), loc="left", fontsize=10)
    axes[0][0].legend(loc="lower left")
    fig.suptitle("Latency vs. minimum TensorRT block size", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_latency_vs_boundaries(df, out):
    ok = df[(df.status == "ok") & (df.strategy != "eager")]
    wls = workloads(ok)
    if not wls:
        return
    fig, axes = plt.subplots(1, len(wls), figsize=(5.2 * len(wls), 3.8), squeeze=False)
    for ax, (b, s) in zip(axes[0], wls):
        sub = ok[(ok.batch == b) & (ok.seq_len == s)]
        offsets = {k: (i - (len(STRATEGY_COLOR) - 1) / 2) * 0.25 for i, k in enumerate(STRATEGY_COLOR)}
        for (strategy, forced), pts in sub.groupby(["strategy", "forced"]):
            # small sideways offset per partitioner so overlapping configs stay visible
            ax.scatter(pts["n_boundaries"] + offsets.get(strategy, 0), pts["median_ms"], s=42,
                       color=STRATEGY_COLOR.get(strategy, AQUA), marker=FORCED_MARKER.get(forced, "o"),
                       edgecolors="white", linewidths=1.5, zorder=3)
        eager = eager_ms(df, b, s)
        if eager is not None:
            ax.axhline(eager, color=INK_2, linestyle="--", linewidth=1)
            ax.annotate("PyTorch eager", (1, eager), xycoords=("axes fraction", "data"),
                        xytext=(-4, 4), textcoords="offset points", ha="right", color=INK_2, fontsize=8)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("TensorRT / PyTorch boundaries")
        ax.set_ylabel("median latency, ms")
        ax.set_title(wl_label(b, s), loc="left", fontsize=10)
    handles = [plt.Line2D([], [], color=c, marker="o", linestyle="", label=f"{k} partitioner")
               for k, c in STRATEGY_COLOR.items()]
    handles += [plt.Line2D([], [], color=INK_2, marker=m, linestyle="", label=f"forced: {k}")
                for k, m in FORCED_MARKER.items() if k in set(ok.forced)]
    axes[0][-1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("Do more graph boundaries mean slower inference?", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def representative_configs(df, e1):
    """Default, extremes of min_block_size per strategy, and each forced fallback, at the reference workload."""
    ref = e1["reference_workload"]
    ok = df[(df.status == "ok") & (df.strategy != "eager")
            & (df.batch == ref["batch"]) & (df.seq_len == ref["seq_len"])]
    d = e1["default_setting"]
    picks = ok[(ok.min_block_size == d["min_block_size"]) & (ok.strategy == d["strategy"])
               & (ok.forced == "none")]["config_id"].tolist()
    for strategy in e1["strategies"]:
        line = ok[(ok.strategy == strategy) & (ok.forced == "none")].sort_values("min_block_size")
        if len(line):
            picks += [line["config_id"].iloc[0], line["config_id"].iloc[-1]]
    for forced in e1["forced_fallbacks"]:
        if forced != "none":
            rows = ok[(ok.forced == forced) & (ok.strategy == d["strategy"])].sort_values("min_block_size")
            picks += rows["config_id"].head(1).tolist()
    return list(dict.fromkeys(picks)), ok.set_index("config_id")


def plot_partition_maps(df, e1, maps_dir, out):
    picks, ok = representative_configs(df, e1)
    rows = [(cid, json.loads((maps_dir / f"{cid}.dryrun.json").read_text()))
            for cid in picks if (maps_dir / f"{cid}.dryrun.json").exists()]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rows) + 1.2))
    for y, (cid, pmap) in enumerate(rows):
        sizes = [r["n_ops"] or 1 for r in pmap["regions"]]
        total = sum(sizes)
        widths = [max(n / total, 0.015) for n in sizes]  # keep 1-op fallbacks visible
        scale = sum(widths)
        x = 0.0
        for region, w in zip(pmap["regions"], widths):
            w /= scale
            ax.barh(y, w, left=x, height=0.62, color=BACKEND_COLOR[region["backend"]],
                    edgecolor="white", linewidth=1)
            x += w
        r = ok.loc[cid]
        ax.text(1.01, y, f"{pmap['n_trt_regions']} TRT · {pmap['n_torch_regions']} PT · "
                f"{pmap['n_boundaries']} boundaries · {r['median_ms']:.2f} ms",
                va="center", fontsize=8, color=INK_2)
    ax.set_yticks(range(len(rows)),
                  [f"mbs={int(ok.loc[c, 'min_block_size'])} {ok.loc[c, 'strategy']}"
                   + ("" if ok.loc[c, "forced"] == "none" else f" +{ok.loc[c, 'forced']}") for c, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=k) for k, c in
               [("TensorRT region", BLUE), ("PyTorch region", ORANGE)]]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ref = e1["reference_workload"]
    ax.set_title(f"Partition maps in execution order, width = share of ops "
                 f"({wl_label(ref['batch'], ref['seq_len'])})", loc="left", fontsize=10, pad=24)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def md_table(frame):
    def fmt(v):
        if isinstance(v, float):
            return str(int(v)) if v.is_integer() else f"{v:.3f}"
        return str(v)

    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def write_summary(df, e1, out):
    cols = ["config_id", "median_ms", "p95_ms", "speedup_vs_eager", "n_trt_regions", "n_torch_regions",
            "n_boundaries", "n_torch_ops", "compile_s", "peak_mem_mb", "cosine_sim"]
    d = e1["default_setting"]
    lines = ["# E1 results summary", ""]
    for b, s in workloads(df):
        sub = df[(df.batch == b) & (df.seq_len == s)]
        ok = sub[(sub.status == "ok") & (sub.strategy != "eager")].sort_values("median_ms")
        eager = eager_ms(df, b, s)
        lines += [f"## {wl_label(b, s)}", ""]
        if eager is not None:
            lines.append(f"- PyTorch eager: {eager:.3f} ms")
        default = ok[(ok.min_block_size == d["min_block_size"]) & (ok.strategy == d["strategy"])
                     & (ok.forced == "none")]
        if len(default):
            r = default.iloc[0]
            lines.append(f"- Default TRT ({r.config_id}): {r.median_ms:.3f} ms, {r.speedup_vs_eager:.2f}x vs eager")
        if len(ok):
            r = ok.iloc[0]
            gain = f", {default.iloc[0].median_ms / r.median_ms:.2f}x vs default" if len(default) else ""
            lines.append(f"- Best tested ({r.config_id}): {r.median_ms:.3f} ms, "
                         f"{r.speedup_vs_eager:.2f}x vs eager{gain}")
            if ok["n_boundaries"].nunique() > 1:
                corr = ok["n_boundaries"].corr(ok["median_ms"], method="spearman")
                lines.append(f"- Spearman correlation, boundaries vs latency: {corr:.2f}")
            low = ok[ok.cosine_sim < 0.999]
            if len(low):
                lines.append(f"- Check numerics: cosine < 0.999 for {', '.join(low.config_id)}")
            lines += ["", md_table(ok[cols])]
        failed = sub[sub.status != "ok"]
        if len(failed):
            lines += ["", "Failed configs:", ""] + [f"- {r.config_id}: {r.status}" for r in failed.itertuples()]
        lines.append("")
    out.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "e1_partitioning")
    args = parser.parse_args()
    e1 = yaml.safe_load((HERE / "e1_config.yaml").read_text())
    figures = args.results / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    df = load_sweep(args.results)
    plot_latency_vs_mbs(df, figures / "latency_vs_min_block_size.png")
    plot_latency_vs_boundaries(df, figures / "latency_vs_boundaries.png")
    plot_partition_maps(df, e1, args.results / "maps", figures / "partition_maps.png")
    write_summary(df, e1, args.results / "summary.md")
    print(f"-> {figures}\n-> {args.results / 'summary.md'}")


if __name__ == "__main__":
    main()
