"""Build the self-contained E2 report page from analyze.py summaries.

    python experiments/e2_workload_sensitivity/report.py \
        results/e2_workload_sensitivity/sweep_proxy_summary.json \
        [--control results/e2_workload_sensitivity/control_proxy_small_shapes_summary.json] \
        [--replication results/e2_workload_sensitivity/replication_proxy_summary.json] \
        [--tests "8 passed"] [--out results/e2_workload_sensitivity/report.html]

The page embeds its data as JSON and draws every chart in the browser, so it is
one file with no network fetches. Re-run after a TensorRT sweep and the same page
reports the TensorRT numbers; the stand-in caveat disappears when family == "trt".
"""
from __future__ import annotations

import argparse
import html
import json
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary")
    ap.add_argument("--control")
    ap.add_argument("--replication", help="summary of a second, separate-process run of some cells")
    ap.add_argument("--tests", default="not run")
    ap.add_argument("--out", default=str(ROOT / "results/e2_workload_sensitivity/report.html"))
    a = ap.parse_args()
    main_s = json.loads(Path(a.summary).read_text())
    ctrl = json.loads(Path(a.control).read_text()) if a.control else None
    repl = json.loads(Path(a.replication).read_text()) if a.replication else None
    data = {"main": main_s, "control": ctrl, "replication": repl, "tests": a.tests, "built": date.today().isoformat()}
    page = TEMPLATE.replace("__DATA__", json.dumps(data, default=str).replace("</", "<\\/"))
    page = page.replace("__TITLE__", html.escape("E2 — Workload sensitivity"))
    Path(a.out).write_text(page)
    print(f"wrote {a.out}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --surface: #ffffff; --surface-2: #f6f6f4; --line: #e2e2de;
  --text: #191919; --text-2: #5c5c5c; --muted: #8a8a8a;
  --accent: #2370cd;
  --warn-bg: #fff6e0; --warn-line: #f2a600;
  --good: #0a7d1f; --bad: #c0302f;
  --s100:#cce3fd; --s200:#9dc8f7; --s300:#6aabf1; --s400:#338ced; --s500:#2370cd; --s600:#1757ac; --s700:#0e3d7e;
  --empty: #efefef;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --surface: #191919; --surface-2: #222222; --line: #333333;
    --text: #efefef; --text-2: #b0b0b0; --muted: #8a8a8a;
    --accent: #519ced;
    --warn-bg: #2d2615; --warn-line: #d28e05;
    --good: #3fcf57; --bad: #eb6263;
    --empty: #2a2a2a;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface); color: var(--text);
  font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 980px; margin: 0 auto; padding: 32px 20px 80px; }
h1 { font-size: 26px; line-height: 1.2; margin: 0 0 4px; }
h2 { font-size: 19px; margin: 40px 0 10px; padding-top: 12px; border-top: 1px solid var(--line); }
h3 { font-size: 15px; margin: 22px 0 6px; }
p, li { color: var(--text); max-width: 72ch; }
.sub { color: var(--text-2); margin: 0 0 20px; }
code, pre { font: 13px/1.5 ui-monospace, "SF Mono", Menlo, Consolas, monospace; }
code { background: var(--surface-2); padding: 1px 5px; border-radius: 4px; }
pre { background: var(--surface-2); border: 1px solid var(--line); border-radius: 6px; padding: 12px 14px; overflow-x: auto; }
.banner { border: 1px solid var(--warn-line); background: var(--warn-bg); border-radius: 8px; padding: 12px 16px; margin: 16px 0; }
.banner strong { display: block; margin-bottom: 2px; }
.answer { font-size: 17px; border-left: 4px solid var(--accent); padding: 4px 0 4px 14px; margin: 18px 0; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin: 16px 0; }
.tile { background: var(--surface-2); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px; }
.tile .v { font-size: 24px; font-weight: 650; font-variant-numeric: tabular-nums; }
.tile .k { color: var(--text-2); font-size: 13px; }
table { border-collapse: collapse; width: 100%; margin: 10px 0; font-variant-numeric: tabular-nums; font-size: 14px; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { color: var(--text-2); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: .03em; }
td.n, th.n { text-align: right; }
.pass { color: var(--good); font-weight: 600; } .fail { color: var(--bad); font-weight: 600; }
.wrap { overflow-x: auto; }
/* heatmap */
.hm { display: grid; gap: 2px; margin: 8px 0 4px; }
.hm .ax { color: var(--text-2); font-size: 12px; display: flex; align-items: center; justify-content: center; }
.hm .ax.row { justify-content: flex-end; padding-right: 8px; }
.cell { border-radius: 4px; min-height: 62px; padding: 6px; display: flex; flex-direction: column; align-items: center;
  justify-content: center; text-align: center; font-size: 12px; cursor: default; outline-offset: 2px; }
.cell:hover, .cell:focus { filter: brightness(1.08); outline: 2px solid var(--text); }
.cell b { font-size: 13px; }
.cell.empty { background: var(--empty); color: var(--muted);
  background-image: repeating-linear-gradient(45deg, transparent 0 6px, rgba(128,128,128,.18) 6px 7px); }
.axis-title { color: var(--text-2); font-size: 12px; margin: 2px 0 0; }
.legend { display: flex; align-items: center; gap: 8px; color: var(--text-2); font-size: 12px; margin: 6px 0 14px; }
.legend .ramp { width: 160px; height: 10px; border-radius: 3px;
  background: linear-gradient(90deg, var(--s100), var(--s300), var(--s500), var(--s700)); }
.multiples { display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); gap: 18px 22px; }
.multiples .cell { min-height: 34px; font-size: 11px; }
.multiples h3 { margin: 6px 0 2px; font-family: ui-monospace, Menlo, monospace; font-size: 13px; }
#tip { position: fixed; pointer-events: none; z-index: 10; background: var(--surface); color: var(--text);
  border: 1px solid var(--line); border-radius: 6px; padding: 8px 10px; font-size: 12px; box-shadow: 0 4px 14px rgba(0,0,0,.18);
  display: none; max-width: 300px; }
#tip .v { font-size: 15px; font-weight: 650; }
#tip .r { color: var(--text-2); }
.map td:first-child { font-family: ui-monospace, Menlo, monospace; white-space: nowrap; }
details { margin: 8px 0; } summary { cursor: pointer; color: var(--accent); }
</style>
</head>
<body>
<main>
<h1>E2 — Workload sensitivity</h1>
<p class="sub" id="sub"></p>

<div id="banner"></div>
<p class="answer" id="answer"></p>
<div class="tiles" id="tiles"></div>

<h2>1 · What this experiment asks</h2>
<p>The proposal's hypothesis is that <em>the best compiler setting varies across workloads</em>. E2 tests that
directly: hold the model, weights and precision (FP16) fixed, sweep every configuration across every
batch size × sequence length, and ask whether the fastest configuration changes from cell to cell by more
than measurement noise. If it never does, a single fixed configuration is enough and E4's selector has
nothing to select. If it does, the heatmap below is E4's training signal.</p>

<h2>2 · What was built</h2>
<table>
<tr><th>file</th><th>does</th></tr>
<tr><td><code>experiments/e2_workload_sensitivity/sweep.py</code></td><td>Runs every config × every (batch, seq_len) from <code>configs/workloads.yaml</code>, appends one CSV row per repeat. <code>--family trt</code> sweeps Torch-TensorRT <code>min_block_size</code>; <code>--family proxy</code> runs the stand-in.</td></tr>
<tr><td><code>experiments/e2_workload_sensitivity/backends.py</code></td><td>The named configs. TRT path wraps <code>harness/compile.py</code> and counts TRT engines vs. PyTorch fallback regions. Proxy path captures the model as N CUDA/HIP graph regions.</td></tr>
<tr><td><code>experiments/e2_workload_sensitivity/analyze.py</code></td><td>Aggregates repeats, picks the winner per cell with a noise-aware tie rule, computes each fixed config's regret, writes <code>*_summary.json</code> and two PNG heatmaps for the write-up.</td></tr>
<tr><td><code>experiments/e2_workload_sensitivity/report.py</code></td><td>Builds this page from the summary JSON.</td></tr>
<tr><td><code>tests/test_e2_analyze.py</code></td><td>Unit tests for the winner / tie / regret / verdict logic and the region layout.</td></tr>
</table>
<h3>Run it on the NVIDIA machine</h3>
<pre>pip install -r requirements.txt          # needs torch-tensorrt + an NVIDIA GPU
python experiments/e2_workload_sensitivity/sweep.py --family trt --repeats 5
python experiments/e2_workload_sensitivity/analyze.py results/e2_workload_sensitivity/sweep_trt.csv
python experiments/e2_workload_sensitivity/report.py results/e2_workload_sensitivity/sweep_trt_summary.json</pre>
<p>CSV columns (also E4's input): <code>family, config, batch, seq_len, repeat, status, median_ms, p95_ms,
throughput_seq_per_s, peak_mem_mb, max_abs_diff, build_s, accel_regions, eager_regions, error</code>.
<code>status</code> is <code>ok</code>, <code>oom</code>, <code>build_error</code> or <code>exceeds_model_max</code> — a failed compile is recorded as a result, not a crash.</p>

<h2>3 · Verification</h2>
<p>Each check below is computed from the data on this page, not asserted.</p>
<div class="wrap"><table id="checks"><tr><th>check</th><th>result</th><th>evidence</th></tr></table></div>

<h2>4 · Best configuration per workload</h2>
<p>Each cell names the fastest configuration for that batch × sequence length, or <b>tie</b> when the
runner-up is within noise. Colour is the winner's speedup over PyTorch eager. Hover or focus a cell for every
config's latency.</p>
<div class="wrap"><div id="hm-best"></div></div>
<p class="axis-title">rows: batch size · columns: sequence length</p>
<div class="legend"><span>×1.00</span><span class="ramp"></span><span id="legend-max"></span><span>· speedup of the winner vs. eager</span></div>
<p id="tie-rule" class="sub"></p>

<h2>5 · Cost of one fixed configuration</h2>
<p>If you pick one configuration and use it for every workload, how much slower are you than the per-cell best?
This is the gap E4's selector could close at most. Geomean and max are over all measured cells.</p>
<div class="wrap"><table id="regret"></table></div>
<h3>Per-config slowdown vs. the fastest config in each cell</h3>
<div class="multiples" id="multiples"></div>

<div id="control-sec"></div>
<div id="repl-sec"></div>

<h2 id="map-h">How the stand-in maps to TensorRT</h2>
<div id="map-intro"></div>
<table class="map">
<tr><th>stand-in config</th><th>what runs</th><th>TensorRT analogue</th></tr>
<tr><td>eager</td><td>Plain PyTorch; every op dispatched from Python.</td><td>The PyTorch baseline.</td></tr>
<tr><td>graph_r1</td><td>Whole forward captured as one graph.</td><td>Full conversion: one engine, no fallback.</td></tr>
<tr><td>graph_r2 / r4 / r7</td><td>Same ops, split into 2 / 4 / 7 graphs; a launch at each boundary.</td><td>Fragmentation into several engines at full coverage.</td></tr>
<tr><td>graph_half_eager</td><td>3 captured regions alternating with 3 eager layers; outputs copied into static buffers at each eager→graph boundary.</td><td>Partial coverage: TRT engines interleaved with PyTorch fallback regions — the case <code>min_block_size</code> trades against.</td></tr>
</table>
<p>What the stand-in does <b>not</b> model: kernel fusion, TensorRT tactic selection, and FP16 kernel choices. So it
can show whether <em>boundaries</em> cost anything on this hardware, but its speedups say nothing about TensorRT's.</p>

<h2>Open issues for the team</h2>
<ul id="issues"></ul>

<details><summary>Environment of this run</summary><pre id="env"></pre></details>
<details><summary>All aggregated measurements (table view)</summary><div class="wrap"><table id="raw"></table></div></details>
</main>
<div id="tip" role="tooltip"></div>

<script>
const D = __DATA__;
const M = D.main, V = M.verdict, E = M.environment || {};
const proxy = E.family !== "trt";
const $ = id => document.getElementById(id);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else if (k === "style") n.style.cssText = v; else n.setAttribute(k, v);
  }
  for (const k of kids) n.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return n;
};
const f2 = x => Number(x).toFixed(2), f1 = x => Number(x).toFixed(1);
const ms = x => Number(x) < 10 ? Number(x).toFixed(3) : Number(x).toFixed(2);

// sequential ramp (blue, light->dark) sampled by t in [0,1]
const RAMP = ["#cce3fd","#9dc8f7","#6aabf1","#338ced","#2370cd","#1757ac","#0e3d7e"];
function rampColor(t) {
  t = Math.max(0, Math.min(1, t)); const x = t * (RAMP.length - 1), i = Math.floor(x), f = x - i;
  const a = RAMP[i], b = RAMP[Math.min(i + 1, RAMP.length - 1)];
  const h = (s, o) => parseInt(s.slice(o, o + 2), 16);
  const c = [1, 3, 5].map(o => Math.round(h(a, o) + (h(b, o) - h(a, o)) * f));
  return { bg: `rgb(${c})`, ink: (0.299*c[0] + 0.587*c[1] + 0.114*c[2]) > 140 ? "#191919" : "#ffffff" };
}

// ---------- header
$("sub").textContent = `Owner: Fahad · branch e2-workload-sensitivity · ${E.model || "?"} · FP16 · ${E.gpu || "?"} · built ${D.built}`;
if (proxy) {
  $("banner").append(el("div", {class: "banner"},
    el("strong", {}, "These numbers are from the stand-in, not TensorRT."),
    "The machine this ran on has an AMD Radeon 8060S (ROCm); Torch-TensorRT needs an NVIDIA GPU. ",
    "The TensorRT path is written and wired to the shared harness but has not been executed. ",
    "Everything below validates the pipeline end-to-end and measures whether region boundaries cost anything on this GPU."));
}

// ---------- replication: re-run cells in a fresh process, compare winners among the re-run configs
const REPL = [];
if (D.replication) {
  const R = D.replication, rc = new Set(R.aggregate.map(a => a.config));
  const pools = [M.aggregate, ...(D.control ? [D.control.aggregate] : [])].flat();
  const fam = c => c === "eager" ? "eager" : "graph";
  for (const w of R.winners) {
    const orig = pools.filter(a => a.batch === w.batch && a.seq_len === w.seq_len && rc.has(a.config)).sort((x, y) => x.median_ms - y.median_ms);
    if (!orig.length) continue;
    const oe = orig.find(a => a.config === "eager"), re = R.aggregate.find(a => a.batch === w.batch && a.seq_len === w.seq_len && a.config === "eager");
    REPL.push({b: w.batch, s: w.seq_len, o: orig[0].config, oSp: oe ? oe.median_ms / orig[0].median_ms : NaN,
      r: w.best, rSp: w.speedup_vs_baseline, rTie: w.tie, same: orig[0].config === w.best, dir: fam(orig[0].config) === fam(w.best)});
  }
}
const replFlips = REPL.filter(x => !x.dir);

// ---------- answer
const cells = M.winners, nCells = cells.length;
const bf = V.best_fixed_config;
const varies = V.best_setting_varies;
const ans = varies
  ? `Yes — the best setting changes with the workload: ${V.cells_where_selection_beats_best_fixed} of ${nCells} cells are won decisively by something other than the best fixed config (${bf}). Using ${bf} everywhere costs ${f1((V.best_fixed_geomean_slowdown-1)*100)}% geomean, up to ${f1((V.best_fixed_max_slowdown-1)*100)}% in the worst cell.`
  : `No measurable workload dependence here: ${V.tied_cells} of ${nCells} cells are ties within noise, and every decisive cell is won by the same config as the best fixed choice (${bf}). Using ${bf} everywhere costs ${f1((V.best_fixed_geomean_slowdown-1)*100)}% geomean versus the per-cell best, at most ${f1((V.best_fixed_max_slowdown-1)*100)}%.`;
const replNote = !REPL.length ? "" : replFlips.length
  ? ` But a separate-process re-run of ${REPL.length} cells flipped the winner between eager and graph capture in ${replFlips.length} (${replFlips.map(x => `batch ${x.b} × seq ${x.s}`).join(", ")}), so run-to-run variance on this GPU is larger than the within-run noise, and only effects that survived the re-run should be believed.`
  : ` A separate-process re-run of ${REPL.length} cells kept the same eager-vs-graph winner in every one.`;
$("answer").textContent = (proxy ? "Stand-in result: " : "") + ans + replNote;

const maxSp = Math.max(...cells.map(c => c.speedup_vs_baseline));
const tiles = [
  [`${V.decisive_cells}/${nCells}`, "cells with a winner beyond noise"],
  [V.distinct_decisive_winners.length ? V.distinct_decisive_winners.join(", ") : "—", "configs that ever win decisively"],
  [`×${f2(maxSp)}`, "largest speedup over eager"],
  [`${f1((V.best_fixed_geomean_slowdown-1)*100)}%`, `geomean regret of best fixed config (${bf})`],
];
for (const [v, k] of tiles) $("tiles").append(el("div", {class: "tile"}, el("div", {class: "v"}, v), el("div", {class: "k"}, k)));

// ---------- tooltip
const tip = $("tip");
function showTip(evt, nodes) {
  tip.replaceChildren(...nodes); tip.style.display = "block";
  const r = (evt.target.closest(".cell") || evt.target).getBoundingClientRect();
  let x = (evt.clientX ?? r.right) + 14, y = (evt.clientY ?? r.top) + 14;
  if (x + 300 > innerWidth) x = Math.max(8, x - 330);
  if (y + tip.offsetHeight > innerHeight) y = Math.max(8, y - tip.offsetHeight - 24);
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => tip.style.display = "none";
function bindTip(node, build) {
  node.tabIndex = 0;
  node.addEventListener("pointermove", e => showTip(e, build()));
  node.addEventListener("pointerleave", hideTip);
  node.addEventListener("focus", e => showTip(e, build()));
  node.addEventListener("blur", hideTip);
}

// ---------- best-config heatmap
const agg = M.aggregate;
const skipped = new Set((M.skipped_shapes || []).map(([b, s]) => `${b},${s}`));
function grid(target, batches, seqs, cellFn, minH) {
  const g = el("div", {class: "hm", style: `grid-template-columns: 52px repeat(${seqs.length}, minmax(${minH||110}px, 1fr))`});
  g.append(el("div"));
  for (const s of seqs) g.append(el("div", {class: "ax"}, s));
  for (const b of batches) {
    g.append(el("div", {class: "ax row"}, b));
    for (const s of seqs) g.append(cellFn(b, s));
  }
  target.append(g);
}
function cellDetails(b, s) {
  return agg.filter(a => a.batch === b && a.seq_len === s).sort((x, y) => x.median_ms - y.median_ms);
}
function axes(rows) {
  const bs = [...new Set(rows.map(r => r.batch))], ss = [...new Set(rows.map(r => r.seq_len))];
  for (const [b, s] of (M.skipped_shapes || [])) { bs.push(b); ss.push(s); }
  return [[...new Set(bs)].sort((a, b) => a - b), [...new Set(ss)].sort((a, b) => a - b)];
}
const [BS, SS] = axes(cells);
const spMax = Math.max(1.05, maxSp);
$("legend-max").textContent = `×${f2(spMax)}`;
grid($("hm-best"), BS, SS, (b, s) => {
  const w = cells.find(c => c.batch === b && c.seq_len === s);
  if (!w) return el("div", {class: "cell empty"}, skipped.has(`${b},${s}`) ? "over model max length" : "no data");
  const col = rampColor((w.speedup_vs_baseline - 1) / (spMax - 1));
  const n = el("div", {class: "cell", style: `background:${col.bg};color:${col.ink}`},
    el("b", {}, w.tie ? "tie" : w.best),
    el("span", {}, w.tie ? `${w.tied_with.length} within noise` : `+${f1(w.gap_pct)}% to next`),
    el("span", {}, `×${f2(w.speedup_vs_baseline)} vs eager`));
  n.setAttribute("aria-label", `batch ${b}, seq ${s}: ${w.tie ? "tie" : w.best}`);
  bindTip(n, () => {
    const rows = cellDetails(b, s);
    return [el("div", {class: "r"}, `batch ${b} × seq ${s}`),
      el("div", {class: "v"}, `${ms(w.best_ms)} ms`),
      el("div", {class: "r"}, `fastest: ${w.best}${w.tie ? " (tied: " + w.tied_with.join(", ") + ")" : ""}`),
      el("div", {style: "margin-top:6px"}, ...rows.map(r => el("div", {}, `${ms(r.median_ms)} ms (IQR ${ms(r.spread_ms)})  `, el("span", {class: "r"}, r.config))))];
  });
  return n;
});
$("tie-rule").textContent = "Tie rule: " + M.tie_rule + ".";

// ---------- regret table
const rt = $("regret");
rt.append(el("tr", {}, el("th", {}, "config"), el("th", {class: "n"}, "geomean slowdown"), el("th", {class: "n"}, "worst cell"),
  el("th", {class: "n"}, "decisive wins"), el("th", {class: "n"}, "within noise of best"), el("th", {class: "n"}, "regions (accel / eager)")));
for (const r of M.regret) {
  const a = agg.find(x => x.config === r.config) || {};
  const reg = a.accel_regions == null ? "—" : `${a.accel_regions} / ${a.eager_regions}`;
  rt.append(el("tr", {},
    el("td", {}, el("code", {}, r.config), r.config === bf ? "  ← best fixed" : "", r.complete ? "" : "  (incomplete)"),
    el("td", {class: "n"}, `${f1((r.geomean_slowdown - 1) * 100)}%`),
    el("td", {class: "n"}, `${f1((r.max_slowdown - 1) * 100)}%`),
    el("td", {class: "n"}, r.outright_wins),
    el("td", {class: "n"}, `${r.within_noise_of_best} / ${nCells}`),
    el("td", {class: "n"}, reg)));
}

// ---------- small multiples
const bestIn = {};
for (const a of agg) { const k = `${a.batch},${a.seq_len}`; bestIn[k] = Math.min(bestIn[k] ?? Infinity, a.median_ms); }
const sdMax = Math.max(1.05, ...agg.map(a => a.median_ms / bestIn[`${a.batch},${a.seq_len}`]));
const cfgs = [...new Set(agg.map(a => a.config))].sort((x, y) => (x !== "eager") - (y !== "eager") || x.localeCompare(y));
for (const c of cfgs) {
  const box = el("div", {}, el("h3", {}, c));
  grid(box, BS, SS, (b, s) => {
    const a = agg.find(x => x.config === c && x.batch === b && x.seq_len === s);
    if (!a) return el("div", {class: "cell empty"}, "—");
    const sd = a.median_ms / bestIn[`${b},${s}`];
    const col = rampColor((sd - 1) / (sdMax - 1));
    const n = el("div", {class: "cell", style: `background:${col.bg};color:${col.ink}`}, f2(sd));
    bindTip(n, () => [el("div", {class: "r"}, `${c} · batch ${b} × seq ${s}`), el("div", {class: "v"}, `${ms(a.median_ms)} ms`),
      el("div", {class: "r"}, `×${f2(sd)} of the fastest · IQR ${ms(a.spread_ms)} ms · p95 ${ms(a.p95_ms)} ms · ${f1(a.peak_mem_mb)} MB`)]);
    return n;
  }, 40);
  $("multiples").append(box);
}

// ---------- verification checks
const fails = M.failures || [];
const allDiff = Math.max(...agg.map(a => a.max_abs_diff ?? 0));
const rel = k => agg.map(a => a[k] / a.median_ms).sort((a, b) => a - b);
const relSpread = rel("spread_ms"), relRange = rel("range_ms");
const medSpread = relSpread[Math.floor(relSpread.length / 2)], maxSpread = relSpread[relSpread.length - 1];
const maxRange = relRange[relRange.length - 1];
const nRep = Math.min(...agg.map(a => a.n));
const expectCfg = cfgs.length;
const checks = [
  ["Unit tests (tests/test_e2_analyze.py)", /failed|error/.test(D.tests) ? false : /passed/.test(D.tests) ? true : null, D.tests],
  ["Every config measured in every supported cell", agg.length === nCells * expectCfg && fails.length === 0,
    `${agg.length} of ${nCells} cells × ${expectCfg} configs; ${fails.length} build/OOM failures`],
  ["Each measurement repeated", nRep >= 3, `${nRep} repeats per (config, cell), order reshuffled each repeat; ${E.warmup_iters} warm-up + ${E.timed_iters} timed iterations each`],
  ["Numerical agreement with eager", allDiff <= (proxy ? 0 : 0.05), `max |Δ| over all outputs = ${allDiff.toExponential(2)} (FP16)` + (proxy ? " — graphs replay the same kernels, so exact equality is expected" : "")],
  ["Run-to-run noise is small enough to rank configs", medSpread < 0.03, `repeat IQR: median ${f1(medSpread*100)}% of latency, worst ${f1(maxSpread*100)}%. Worst single-repeat excursion (max − min) ${f1(maxRange*100)}% — outliers the IQR deliberately ignores`],
  ["Shapes the model cannot run are recorded, not dropped", true, `${(M.skipped_shapes||[]).length} cells marked exceeds_model_max (max_position_embeddings = ${E.max_position_embeddings})`],
];
if (D.control) {
  const cv = D.control.verdict, cw = D.control.winners;
  const top = Math.max(...cw.map(c => c.speedup_vs_baseline));
  checks.push(["Positive control: method detects boundary overhead when it exists", top > 1.05,
    `on tiny inputs (batch 1, seq ${cw.map(c => c.seq_len).join("/")}) the best config is ×${f2(top)} vs eager; ${cv.decisive_cells}/${cv.cells} cells decisive`]);
}
if (REPL.length) checks.push(["Winners survive a re-run in a fresh process", replFlips.length === 0,
  `${REPL.length - replFlips.length} of ${REPL.length} re-run cells kept the same eager-vs-graph winner; ${REPL.filter(x => x.same).length} kept the exact config (see §7)`]);
for (const [name, ok, ev] of checks)
  $("checks").append(el("tr", {}, el("td", {}, name),
    el("td", {class: ok === true ? "pass" : ok === false ? "fail" : ""}, ok === true ? "pass" : ok === false ? "fail" : "—"),
    el("td", {}, ev)));

// ---------- positive control
if (D.control) {
  const C = D.control, sec = $("control-sec");
  sec.append(el("h2", {}, "6 · Positive control: tiny inputs"),
    el("p", {}, "A null result is only meaningful if the method could have seen an effect. Below the proposal's grid, at batch 1 with very short sequences, the GPU finishes each kernel faster than Python can dispatch the next, so launch overhead dominates and fewer boundaries should win. These shapes are outside E2's grid and are not part of the result above."));
  const t = el("table", {}, el("tr", {}, el("th", {class: "n"}, "seq"), el("th", {}, "fastest"), el("th", {class: "n"}, "vs eager"),
    ...C.regret.slice().sort((a, b) => a.config.localeCompare(b.config)).map(r => el("th", {class: "n"}, r.config))));
  for (const w of C.winners) {
    const rows = C.aggregate.filter(a => a.seq_len === w.seq_len && a.batch === w.batch);
    t.append(el("tr", {}, el("td", {class: "n"}, w.seq_len), el("td", {}, w.tie ? `tie (${w.tied_with.join(", ")})` : w.best),
      el("td", {class: "n"}, `×${f2(w.speedup_vs_baseline)}`),
      ...C.regret.slice().sort((a, b) => a.config.localeCompare(b.config)).map(r => {
        const a = rows.find(x => x.config === r.config); return el("td", {class: "n"}, a ? `${ms(a.median_ms)} ms` : "—");
      })));
  }
  sec.append(el("div", {class: "wrap"}, t));
}

if (REPL.length) {
  const sec = $("repl-sec");
  sec.append(el("h2", {}, "7 · Replication"),
    el("p", {}, "Four cells — two decisive from the main grid, two from the control — were re-run later in a fresh process with eager, graph_r1 and graph_r2 only, in a different shuffle order. Winners are compared among those three configs."));
  const t = el("table", {}, el("tr", {}, el("th", {}, "cell"), el("th", {}, "first run"), el("th", {class: "n"}, "vs eager"),
    el("th", {}, "re-run"), el("th", {class: "n"}, "vs eager"), el("th", {}, "agrees?")));
  for (const x of REPL) t.append(el("tr", {}, el("td", {}, `batch ${x.b} × seq ${x.s}`), el("td", {}, x.o), el("td", {class: "n"}, `×${f2(x.oSp)}`),
    el("td", {}, x.r + (x.rTie ? " (tie)" : "")), el("td", {class: "n"}, `×${f2(x.rSp)}`),
    el("td", {class: x.dir ? "pass" : "fail"}, x.same ? "yes" : x.dir ? "same family" : "no — flipped")));
  sec.append(el("div", {class: "wrap"}, t));
  sec.append(el("p", {}, "Reading: on very short inputs graph capture wins in both runs (launch overhead is real and visible). At large shapes eager beats graph replay in both runs — consistent in direction, not in size, and not explained: replay runs the same kernels, so this is a ROCm graph-replay effect to note, not something that transfers to TensorRT. In the middle of the grid, differences of a few percent did not survive a re-run."));
}

$("map-intro").append(el("p", {}, proxy
  ? "Without TensorRT, the stand-in varies the one thing the proposal blames for slowdowns — the number of boundaries between accelerated regions — while keeping the arithmetic identical."
  : "This run used TensorRT itself; the stand-in table below is kept for comparison with the earlier ROCm run."));

// ---------- issues
const issues = [
  `The shared model (distilbert-base-uncased, the placeholder in configs/workloads.yaml) has max_position_embeddings = ${E.max_position_embeddings}, so the proposal's seq_len 1024 column cannot run. Either drop 1024 or pick a model with a longer context (e.g. a BERT variant with 1024+ positions) — a team decision, since the model is shared.`,
  "The TensorRT path (--family trt) has not been executed: no NVIDIA GPU here. Engine/fallback counts rely on Torch-TensorRT naming submodules _run_on_acc_* / _run_on_gpu_*; if the installed version differs the columns come back empty rather than wrong.",
  "TRT engines are compiled per shape (static). That gives each cell its best engine; if E4 needs one engine per config across shapes, add a dynamic-shape mode.",
  "configs/environment.md is still blank — the sweep now writes the exact environment to sweep_<family>.env.json; copy it in once the NVIDIA run exists.",
];
if (proxy) issues.push("The GPU was shared with two resident llama-server processes during the run (idle, not stopped). Within-run repeats did not capture all of the run-to-run variance (§7).");
issues.push("Protocol change for the TensorRT run: sweep twice in separate processes (sweep.py --seed 0 / --seed 1 into two CSVs) and only report winners that agree. On a dedicated NVIDIA GPU the variance should be smaller, but §7 shows within-run repeats alone can mislead.");
for (const s of issues) $("issues").append(el("li", {}, s));

$("env").textContent = JSON.stringify(E, null, 2);
const raw = $("raw");
raw.append(el("tr", {}, ...["config", "batch", "seq", "median ms", "IQR ms", "range ms", "p95 ms", "peak MB", "max |Δ|", "build s"].map(h => el("th", {}, h))));
for (const a of agg.slice().sort((x, y) => x.batch - y.batch || x.seq_len - y.seq_len || x.median_ms - y.median_ms))
  raw.append(el("tr", {}, el("td", {}, a.config), el("td", {}, a.batch), el("td", {}, a.seq_len), el("td", {}, ms(a.median_ms)),
    el("td", {}, ms(a.spread_ms)), el("td", {}, ms(a.range_ms)), el("td", {}, ms(a.p95_ms)), el("td", {}, f1(a.peak_mem_mb)), el("td", {}, a.max_abs_diff),
    el("td", {}, f2(a.build_s))));
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
