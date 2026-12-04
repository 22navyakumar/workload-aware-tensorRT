"""E2 analysis: which configuration wins each (batch, seq_len) cell, and does it vary?

Shared TensorRT sweep (harness/sweep.py schema, one analysis per scenario):
    python experiments/e2_workload_sensitivity/analyze.py --shared results/sweep/sweep.csv \
        --label hpc_a100 --env results/e2_workload_sensitivity/env_hpc_a100.json
  -> results/e2_workload_sensitivity/<label>_summary.json and <label>_<scenario>_*.png

Stand-in sweep (experiments/e2_workload_sensitivity/sweep.py schema):
    python experiments/e2_workload_sensitivity/analyze.py results/e2_workload_sensitivity/sweep_proxy.csv
  -> next to the CSV: <stem>_summary.json, <stem>_best_config.png, <stem>_slowdown.png

Tie rule. A config is *tied* with the cell's fastest config when its median is
within max(spread of either config across repeats, 1% of the best median).
"Spread" is the interquartile range of the per-repeat medians. Not max - min:
the GPU is shared, and one disturbed repeat would otherwise make a config tie
with everything (first pass on the ROCm run: worst max - min was 32% of latency). A cell whose runner-up is tied
has no meaningful winner, and is drawn as a tie rather than handed to whichever
config happened to come first.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pandas as pd

REL_FLOOR = 0.01  # 1% — below this no difference is reported as real
BASELINE = "eager"
ROOT = Path(__file__).resolve().parents[2]


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["status"] == "ok"].copy()
    g = ok.groupby(["config", "batch", "seq_len"])
    extra = {"min_cos_sim": ("cos_sim", "min")} if "cos_sim" in ok else {}
    agg = g.agg(
        **extra,
        median_ms=("median_ms", "median"),
        lo_ms=("median_ms", "min"),
        hi_ms=("median_ms", "max"),
        p95_ms=("p95_ms", "median"),
        peak_mem_mb=("peak_mem_mb", "max"),
        max_abs_diff=("max_abs_diff", "max"),
        build_s=("build_s", "max"),
        accel_regions=("accel_regions", "first"),
        eager_regions=("eager_regions", "first"),
        q1_ms=("median_ms", lambda x: x.quantile(.25)),
        q3_ms=("median_ms", lambda x: x.quantile(.75)),
        n=("median_ms", "size"),
    ).reset_index()
    agg["spread_ms"] = agg["q3_ms"] - agg["q1_ms"]
    agg["range_ms"] = agg["hi_ms"] - agg["lo_ms"]
    agg = agg.drop(columns=["q1_ms", "q3_ms"])
    return agg


def tolerance(best_ms, best_spread, other_spread):
    return max(best_spread, other_spread, REL_FLOOR * best_ms)


def winners(agg: pd.DataFrame, baseline: str = BASELINE) -> pd.DataFrame:
    rows = []
    for (b, s), cell in agg.groupby(["batch", "seq_len"]):
        cell = cell.sort_values("median_ms")
        best = cell.iloc[0]
        tied = [best["config"]]
        for _, c in cell.iloc[1:].iterrows():
            if c["median_ms"] - best["median_ms"] <= tolerance(best["median_ms"], best["spread_ms"], c["spread_ms"]):
                tied.append(c["config"])
        ru = cell.iloc[1] if len(cell) > 1 else None
        base = cell[cell["config"] == baseline]
        base_ms = float(base["median_ms"].iloc[0]) if len(base) else math.nan
        rows.append({
            "batch": int(b), "seq_len": int(s),
            "best": best["config"], "best_ms": float(best["median_ms"]),
            "runner_up": None if ru is None else ru["config"],
            "runner_up_ms": None if ru is None else float(ru["median_ms"]),
            "gap_pct": None if ru is None else 100 * (ru["median_ms"] / best["median_ms"] - 1),
            "tie": len(tied) > 1,
            "tied_with": tied,
            "speedup_vs_baseline": base_ms / float(best["median_ms"]),
        })
    return pd.DataFrame(rows)


def slowdowns(agg: pd.DataFrame) -> pd.DataFrame:
    """Each config's latency relative to the fastest config in the same cell."""
    best = agg.groupby(["batch", "seq_len"])["median_ms"].transform("min")
    out = agg[["config", "batch", "seq_len", "median_ms"]].copy()
    out["slowdown"] = agg["median_ms"] / best
    return out


def regret(agg: pd.DataFrame, win: pd.DataFrame) -> pd.DataFrame:
    """Cost of using one fixed config everywhere instead of the per-cell best."""
    sd = slowdowns(agg)
    n_cells = len(win)
    rows = []
    for cfg, g in sd.groupby("config"):
        rows.append({
            "config": cfg,
            "cells_measured": len(g),
            "geomean_slowdown": math.exp(sum(map(math.log, g["slowdown"])) / len(g)),
            "max_slowdown": float(g["slowdown"].max()),
            "outright_wins": int(((win["best"] == cfg) & ~win["tie"]).sum()),
            "within_noise_of_best": int(win["tied_with"].apply(lambda t: cfg in t).sum()),
            "complete": len(g) == n_cells,
        })
    r = pd.DataFrame(rows)
    # A config missing cells (OOM/build error) cannot be the fixed choice.
    return r.sort_values(["complete", "geomean_slowdown"], ascending=[False, True]).reset_index(drop=True)


def verdict(win: pd.DataFrame, reg: pd.DataFrame) -> dict:
    best_fixed = reg[reg["complete"]].iloc[0]
    decisive = win[~win["tie"]]
    distinct = sorted(decisive["best"].unique())
    beats_fixed = decisive[decisive["best"] != best_fixed["config"]]
    return {
        "cells": int(len(win)),
        "decisive_cells": int(len(decisive)),
        "tied_cells": int(win["tie"].sum()),
        "distinct_decisive_winners": distinct,
        "best_fixed_config": best_fixed["config"],
        "best_fixed_geomean_slowdown": float(best_fixed["geomean_slowdown"]),
        "best_fixed_max_slowdown": float(best_fixed["max_slowdown"]),
        "cells_where_selection_beats_best_fixed": int(len(beats_fixed)),
        # The headline: does the best setting vary across workloads, beyond noise?
        "best_setting_varies": len(beats_fixed) > 0,
    }


# ------------------------------------------------------------------- figures
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seqblue", SEQ_BLUE)


def _ink(rgba):
    r, g, b = rgba[:3]
    return "#191919" if (0.299 * r + 0.587 * g + 0.114 * b) > 0.55 else "#ffffff"


def plot_best(win, skipped, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    bs = sorted(set(win["batch"]) | {b for b, _ in skipped})
    ss = sorted(set(win["seq_len"]) | {s for _, s in skipped})
    sp = win["speedup_vs_baseline"]
    norm = Normalize(vmin=1.0, vmax=max(1.05, float(sp.max())))
    cmap = _cmap()
    fig, ax = plt.subplots(figsize=(1.9 * len(ss) + 1.6, 1.0 * len(bs) + 1.4), dpi=150)
    for i, b in enumerate(bs):
        for j, s in enumerate(ss):
            row = win[(win["batch"] == b) & (win["seq_len"] == s)]
            if row.empty:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="#efefef", edgecolor="white",
                                           lw=2, hatch="///" if (b, s) in skipped else None))
                ax.text(j + .5, i + .5, "over model\nmax length" if (b, s) in skipped else "no data",
                        ha="center", va="center", fontsize=8, color="#666666")
                continue
            r = row.iloc[0]
            color = cmap(norm(r["speedup_vs_baseline"]))
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white", lw=2))
            label = "tie" if r["tie"] else r["best"]
            sub = f"{len(r['tied_with'])} within noise" if r["tie"] else f"+{r['gap_pct']:.1f}% to next"
            ax.text(j + .5, i + .38, label, ha="center", va="center", fontsize=9, weight="bold", color=_ink(color))
            ax.text(j + .5, i + .66, f"×{r['speedup_vs_baseline']:.2f} vs eager · {sub}",
                    ha="center", va="center", fontsize=6.5, color=_ink(color))
    ax.set_xlim(0, len(ss)); ax.set_ylim(len(bs), 0)
    ax.set_xticks([j + .5 for j in range(len(ss))], [str(s) for s in ss])
    ax.set_yticks([i + .5 for i in range(len(bs))], [str(b) for b in bs])
    ax.set_xlabel("sequence length"); ax.set_ylabel("batch size")
    ax.tick_params(length=0)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    ax.set_title(title, fontsize=10, loc="left")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=.04, pad=.02)
    cb.set_label("best config speedup vs eager", fontsize=8); cb.outline.set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_slowdown(agg, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    sd = slowdowns(agg)
    cfgs = sorted(sd["config"].unique(), key=lambda c: (c != BASELINE, c))
    bs, ss = sorted(sd["batch"].unique()), sorted(sd["seq_len"].unique())
    norm = Normalize(vmin=1.0, vmax=max(1.05, float(sd["slowdown"].max())))
    cmap = _cmap()
    cols = min(3, len(cfgs)); rows = math.ceil(len(cfgs) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.3 * rows + .6), dpi=150, squeeze=False)
    for k, ax in enumerate(axes.flat):
        if k >= len(cfgs):
            ax.axis("off"); continue
        g = sd[sd["config"] == cfgs[k]]
        for i, b in enumerate(bs):
            for j, s in enumerate(ss):
                v = g[(g["batch"] == b) & (g["seq_len"] == s)]["slowdown"]
                if v.empty:
                    ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="#efefef", edgecolor="white", lw=1.5))
                    continue
                c = cmap(norm(float(v.iloc[0])))
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=c, edgecolor="white", lw=1.5))
                ax.text(j + .5, i + .5, f"{float(v.iloc[0]):.2f}", ha="center", va="center", fontsize=7, color=_ink(c))
        ax.set_xlim(0, len(ss)); ax.set_ylim(len(bs), 0)
        ax.set_xticks([j + .5 for j in range(len(ss))], [str(s) for s in ss], fontsize=7)
        ax.set_yticks([i + .5 for i in range(len(bs))], [str(b) for b in bs], fontsize=7)
        ax.tick_params(length=0)
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        ax.set_title(cfgs[k], fontsize=9, loc="left")
    fig.suptitle(title + "  (latency ÷ fastest config in that cell; rows = batch, cols = seq len)", fontsize=9, x=.01, ha="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def summarize(df: pd.DataFrame, skipped, env: dict) -> dict:
    agg = aggregate(df)
    win = winners(agg)
    reg = regret(agg, win)
    failures = df[~df["status"].isin(["ok", "exceeds_model_max"])][["config", "batch", "seq_len", "status", "error"]]
    return {
        "environment": env,
        "verdict": verdict(win, reg),
        "winners": win.to_dict(orient="records"),
        "regret": reg.to_dict(orient="records"),
        "aggregate": agg.drop(columns=["lo_ms", "hi_ms"]).to_dict(orient="records"),
        "skipped_shapes": [list(x) for x in skipped],
        "failures": failures.fillna("").to_dict(orient="records"),
        "tie_rule": f"tied if gap <= max(interquartile range of either config's repeat medians, {REL_FLOOR:.0%} of the best median)",
    }


# ------------------------------------------------- shared sweep (harness/sweep.py)
CONTROL_SCENARIO = "control"  # same settings as the default, built twice: build noise, not a choice


def load_shared(path) -> pd.DataFrame:
    """harness/sweep.py CSV -> this module's column names, grid shapes only."""
    df = pd.read_csv(path)
    df = df[df["split"] == "grid"].rename(columns={
        "config_id": "config", "compile_s": "build_s",
        "n_trt_blocks": "accel_regions", "n_torch_blocks": "eager_regions"})
    df["status"] = df["status"].replace({"error": "build_error"})
    df["cudagraphs"] = df["settings"].fillna("{}").map(lambda t: bool(json.loads(t).get("cudagraphs", False)))
    return df


VIEWS = {
    # Every config in the scenario, CUDA Graphs variants included.
    "all": lambda d: d,
    # Partition and build settings only. CUDA Graphs is a runtime wrapper that wins almost
    # everywhere and hides which min_block_size / partitioner is best underneath it.
    "no_cudagraphs": lambda d: d[~d["cudagraphs"]],
}


def scenario_frames(df: pd.DataFrame) -> dict:
    """{scenario: {view: rows a selector may choose between}}; eager (scenario 'all') joins every one."""
    names = sorted(set(df["scenario"]) - {"all", CONTROL_SCENARIO})
    return {s: {v: f(df[df["scenario"].isin([s, "all"])]) for v, f in VIEWS.items()} for s in names}


def build_noise(df: pd.DataFrame) -> dict | None:
    """Gap between the default and its rebuild: how far one config moves between two builds."""
    ctrl = df[(df["scenario"] == CONTROL_SCENARIO) & (df["status"] == "ok")]
    if ctrl.empty:
        return None
    base = df[(df["config"] == "trt_default") & (df["status"] == "ok")]
    a = ctrl.groupby(["batch", "seq_len"])["median_ms"].median()
    b = base.groupby(["batch", "seq_len"])["median_ms"].median()
    gap = ((a / b) - 1).abs().dropna() * 100
    return {"config": str(ctrl["config"].iloc[0]), "cells": int(len(gap)),
            "median_gap_pct": float(gap.median()), "max_gap_pct": float(gap.max())}


def analyze_shared(csv_path: Path, label: str, env: dict, out_dir: Path, grid: list) -> dict:
    df = load_shared(csv_path)
    present = set(map(tuple, df[["batch", "seq_len"]].drop_duplicates().itertuples(index=False)))
    skipped = sorted(set(grid) - present)
    env = {"family": "trt", **env,
           "hosts": sorted(df["host"].dropna().astype(str).unique()) if "host" in df else [],
           "model": str(df["model"].iloc[0]), "precision": str(df["precision"].iloc[0])}
    out = {"label": label, "source_csv": str(csv_path), "environment": env,
           "build_noise": build_noise(df), "scenarios": {}}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, views in scenario_frames(df).items():
        out["scenarios"][name] = {}
        for view, frame in views.items():
            s = summarize(frame, skipped, env)
            out["scenarios"][name][view] = s
            tag = f"E2 · {label} · {name} · {view}"
            stem = f"{label}_{name}_{view}"
            plot_best(pd.DataFrame(s["winners"]), set(skipped), out_dir / f"{stem}_best_config.png",
                      f"{tag} — best config per workload")
            plot_slowdown(aggregate(frame), out_dir / f"{stem}_slowdown.png", tag)
    (out_dir / f"{label}_summary.json").write_text(json.dumps(out, indent=2, default=_jsonable) + "\n")
    return out


def analyze(csv_path: Path) -> dict:
    df = pd.read_csv(csv_path)
    agg = aggregate(df)
    win = winners(agg)
    reg = regret(agg, win)
    skipped = sorted({(int(b), int(s)) for b, s in
                      df[df["status"] == "exceeds_model_max"][["batch", "seq_len"]].itertuples(index=False)})
    failures = df[~df["status"].isin(["ok", "exceeds_model_max"])][["config", "batch", "seq_len", "status", "error"]]
    env_path = csv_path.with_suffix(".env.json")
    env = json.loads(env_path.read_text()) if env_path.exists() else {}
    summary = {
        "source_csv": csv_path.name,
        "environment": env,
        "verdict": verdict(win, reg),
        "winners": win.to_dict(orient="records"),
        "regret": reg.to_dict(orient="records"),
        "aggregate": agg.drop(columns=["lo_ms", "hi_ms"]).to_dict(orient="records"),
        "skipped_shapes": skipped,
        "failures": failures.to_dict(orient="records"),
        "tie_rule": f"tied if gap <= max(interquartile range of either config's repeat medians, {REL_FLOOR:.0%} of the best median)",
    }
    stem = csv_path.with_suffix("")
    tag = f"E2 · {env.get('family', '?')} · {env.get('gpu', '?')}"
    plot_best(win, set(map(tuple, skipped)), f"{stem}_best_config.png", f"{tag} — best config per workload")
    plot_slowdown(agg, f"{stem}_slowdown.png", tag)
    Path(f"{stem}_summary.json").write_text(json.dumps(summary, indent=2, default=_jsonable) + "\n")
    return summary


def _jsonable(o):
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, float) and math.isnan(o):
        return None
    raise TypeError(type(o))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="*", help="stand-in CSVs (sweep.py schema)")
    ap.add_argument("--shared", type=Path, help="harness/sweep.py CSV")
    ap.add_argument("--label", help="run name for the shared sweep, e.g. hpc_a100 or colab_a100")
    ap.add_argument("--env", type=Path, help="JSON describing the machine the shared sweep ran on")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/e2_workload_sensitivity")
    a = ap.parse_args(argv)
    if a.shared:
        sys.path.insert(0, str(ROOT))
        from harness import configs as cfgmod
        grid = cfgmod.grid_workloads(cfgmod.load_spec())
        env = json.loads(a.env.read_text()) if a.env else {}
        out = analyze_shared(a.shared, a.label or a.shared.stem, env, a.out_dir, grid)
        for name, views in out["scenarios"].items():
            for view, s in views.items():
                print(name, view, json.dumps(s["verdict"]))
        print("build noise:", out["build_noise"])
    for p in a.csv:
        print(json.dumps(analyze(Path(p))["verdict"], indent=2))


if __name__ == "__main__":
    main()
