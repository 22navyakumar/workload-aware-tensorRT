"""Build the E2 report page from shared-sweep summaries (analyze.py --shared).

    python experiments/e2_workload_sensitivity/report.py \
        results/e2_workload_sensitivity/hpc_a100_summary.json \
        [results/e2_workload_sensitivity/colab_a100_summary.json] \
        [--tests "8 passed"] [--out results/e2_workload_sensitivity/report.html]

The first summary is the primary run; the heatmaps show it. A second summary is a
replication on another machine: the page then checks, cell by cell, whether the
same configuration wins in both runs. One file, data embedded, no network fetches.
"""
from __future__ import annotations

import argparse
import html
import json
from datetime import date
from pathlib import Path

from report_common import CSS

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summaries", nargs="+")
    ap.add_argument("--tests", default="not run")
    ap.add_argument("--out", default=str(ROOT / "results/e2_workload_sensitivity/report.html"))
    a = ap.parse_args()
    runs = [json.loads(Path(p).read_text()) for p in a.summaries]
    data = {"runs": runs, "tests": a.tests, "built": date.today().isoformat()}
    page = (TEMPLATE.replace("__CSS__", CSS)
            .replace("__TITLE__", html.escape("E2 — Workload sensitivity (Torch-TensorRT)"))
            .replace("__DATA__", json.dumps(data, default=str).replace("</", "<\\/")))
    Path(a.out).write_text(page)
    print(f"wrote {a.out}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
__CSS__
.pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px 26px; }
.pair h3 { margin-top: 4px; }
.pair table { font-size: 12.5px; } .pair th, .pair td { padding: 6px 6px; }
.pair code { font-size: 11.5px; padding: 1px 3px; }
.yes { color: var(--good); font-weight: 600; } .no { color: var(--bad); font-weight: 600; }
.note { color: var(--text-2); font-size: 13px; }
</style>
</head>
<body>
<main>
<h1>E2 — Workload sensitivity</h1>
<p class="sub" id="sub"></p>
<p class="answer" id="answer"></p>
<div class="wrap"><table id="overview"></table></div>
<p class="note">“Selection helps” counts the cells where a config other than the best fixed one wins beyond noise. Regret
is how much slower the best fixed config is than the per-cell winner (geomean over cells / worst cell).</p>

<h2>1 · Setup</h2>
<p>One model (<span id="model"></span>, FP16), the 12 grid shapes batch {1, 4, 8, 16} × seq {128, 256, 512}, and the
shared configuration list in <code>configs/workloads.yaml</code>, run by the shared <code>harness/sweep.py</code>: each engine is
built once, the GPU is kept busy for <code>settle_s</code> seconds, then 5 repeats of 20 warm-up + 100 timed iterations.
Configs are only compared within a <b>scenario</b>:</p>
<table>
<tr><th>scenario</th><th>what it is</th></tr>
<tr><td><code>natural</code></td><td>DistilBERT as Torch-TensorRT partitions it. Every operator converts, so it is one engine; configs differ in build effort and CUDA Graphs.</td></tr>
<tr><td><code>break_gelu</code></td><td>GELU forced to PyTorch: 6 engines with fallback between them. <code>min_block_size</code> and the partitioner now matter.</td></tr>
<tr><td><code>break_layernorm</code></td><td>LayerNorm forced to PyTorch: up to 13 engines, the most fragmented case.</td></tr>
</table>
<p>Each scenario is read two ways. <b>All configs</b> includes the CUDA Graphs variants. <b>Partition settings only</b> drops
them, because CUDA Graphs removes the per-launch cost that partitioning settings trade against, and would otherwise
hide which <code>min_block_size</code> is best underneath it.</p>
<p id="runs"></p>

<h2>2 · Verification</h2>
<div class="wrap"><table id="checks"><tr><th>check</th><th>result</th><th>evidence</th></tr></table></div>

<div id="scenarios"></div>
<div id="repl"></div>

<h2>Open issues</h2>
<ul id="issues"></ul>
<details><summary>Environment of each run</summary><pre id="env"></pre></details>
</main>
<div id="tip" role="tooltip"></div>
<script>
const D = __DATA__;
const RUNS = D.runs, A = RUNS[0], B = RUNS[1] || null;
const VIEWS = [["all", "All configs"], ["no_cudagraphs", "Partition settings only"]];
const $ = id => document.getElementById(id);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v; else if (k === "style") n.style.cssText = v; else n.setAttribute(k, v);
  }
  for (const k of kids) if (k != null) n.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return n;
};
const f2 = x => Number(x).toFixed(2), f1 = x => Number(x).toFixed(1);
const ms = x => Number(x) < 10 ? Number(x).toFixed(3) : Number(x).toFixed(2);
const pct = x => `${f1((x - 1) * 100)}%`;
const RAMP = ["#cce3fd","#9dc8f7","#6aabf1","#338ced","#2370cd","#1757ac","#0e3d7e"];
function rampColor(t) {
  t = Math.max(0, Math.min(1, t)); const x = t * (RAMP.length - 1), i = Math.floor(x), f = x - i;
  const a = RAMP[i], b = RAMP[Math.min(i + 1, RAMP.length - 1)], h = (s, o) => parseInt(s.slice(o, o + 2), 16);
  const c = [1, 3, 5].map(o => Math.round(h(a, o) + (h(b, o) - h(a, o)) * f));
  return { bg: `rgb(${c})`, ink: (0.299*c[0] + 0.587*c[1] + 0.114*c[2]) > 140 ? "#191919" : "#ffffff" };
}
const tip = $("tip");
function showTip(evt, nodes) {
  tip.replaceChildren(...nodes); tip.style.display = "block";
  const r = (evt.target.closest(".cell") || evt.target).getBoundingClientRect();
  let x = (evt.clientX ?? r.right) + 14, y = (evt.clientY ?? r.top) + 14;
  if (x + 300 > innerWidth) x = Math.max(8, x - 330);
  if (y + tip.offsetHeight > innerHeight) y = Math.max(8, y - tip.offsetHeight - 24);
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
function bindTip(node, build) {
  node.tabIndex = 0;
  node.addEventListener("pointermove", e => showTip(e, build()));
  node.addEventListener("pointerleave", () => tip.style.display = "none");
  node.addEventListener("focus", e => showTip(e, build()));
  node.addEventListener("blur", () => tip.style.display = "none");
}
function grid(target, batches, seqs, cellFn, minW) {
  const g = el("div", {class: "hm", style: `grid-template-columns: 44px repeat(${seqs.length}, minmax(${minW}px, 1fr))`});
  g.append(el("div"));
  for (const s of seqs) g.append(el("div", {class: "ax"}, s));
  for (const b of batches) { g.append(el("div", {class: "ax row"}, b)); for (const s of seqs) g.append(cellFn(b, s)); }
  target.append(g);
}
const scen = Object.keys(A.scenarios);
const S = (run, sc, v) => run && run.scenarios[sc] && run.scenarios[sc][v];
const cellOf = (s, b, q) => s.winners.find(w => w.batch === b && w.seq_len === q);
const anyS = S(A, scen[0], "all");
const BS = [...new Set(anyS.winners.map(w => w.batch))].sort((a, b) => a - b);
const SQ = [...new Set(anyS.winners.map(w => w.seq_len))].sort((a, b) => a - b);
const E = A.environment;

$("sub").textContent = `Owner: Fahad · branch e2-workload-sensitivity · primary run: ${A.label} (${E.gpu || "?"}) · ` +
  (B ? `replication: ${B.label} (${B.environment.gpu || "?"}) · ` : "") + `built ${D.built}`;
$("model").textContent = E.model;
$("runs").textContent = "Runs: " + RUNS.map(r => `${r.label} — ${r.environment.run || r.environment.gpu || "no description"}`).join("; ") +
  `. Shapes over the model's 512-token limit (seq 1024) are not run.`;

// ---------- replication per cell
function agreement(sc, v) {
  if (!B || !S(B, sc, v)) return null;
  const a = S(A, sc, v), b = S(B, sc, v), rows = [];
  for (const w of a.winners) {
    const x = cellOf(b, w.batch, w.seq_len); if (!x) continue;
    // Same winner, or each run's winner is inside the other run's tie set: no contradiction.
    const same = w.best === x.best || (x.tied_with || []).includes(w.best) || (w.tied_with || []).includes(x.best);
    rows.push({b: w.batch, s: w.seq_len, a: w, x, same, decisiveBoth: !w.tie && !x.tie});
  }
  return rows;
}

// ---------- overview + answer
const ov = $("overview");
ov.append(el("tr", {}, el("th", {}, "scenario"), el("th", {}, "view"), el("th", {}, "best fixed config"),
  el("th", {class: "n"}, "decisive cells"), el("th", {class: "n"}, "selection helps"), el("th", {class: "n"}, "regret geomean / worst"),
  B ? el("th", {class: "n"}, `winners agree with ${B.label}`) : null));
const varies = [];
for (const sc of scen) for (const [v, vname] of VIEWS) {
  const s = S(A, sc, v); if (!s) continue; const V = s.verdict, ag = agreement(sc, v);
  if (V.best_setting_varies) varies.push(`${sc} (${vname.toLowerCase()})`);
  ov.append(el("tr", {}, el("td", {}, el("code", {}, sc)), el("td", {}, vname), el("td", {}, el("code", {}, V.best_fixed_config)),
    el("td", {class: "n"}, `${V.decisive_cells}/${V.cells}`),
    el("td", {class: "n"}, V.cells_where_selection_beats_best_fixed ? `${V.cells_where_selection_beats_best_fixed} cell${V.cells_where_selection_beats_best_fixed > 1 ? "s" : ""}` : "—"),
    el("td", {class: "n"}, `${pct(V.best_fixed_geomean_slowdown)} / ${pct(V.best_fixed_max_slowdown)}`),
    ag ? el("td", {class: "n " + (ag.every(r => r.same) ? "yes" : "no")}, `${ag.filter(r => r.same).length}/${ag.length}`) : null));
}
const allBest = scen.map(sc => S(A, sc, "all").verdict);
$("answer").textContent =
  `With CUDA Graphs available, one config per scenario is fastest almost everywhere, so a fixed choice is within ` +
  `${pct(Math.max(...allBest.map(v => v.best_fixed_geomean_slowdown)))} geomean of per-workload selection. ` +
  (varies.length ? `The best setting does depend on the workload in: ${varies.join("; ")} — mostly once an operator falls back to PyTorch, where the right min_block_size, and whether to compile at all, change with batch and sequence length.`
                 : `No scenario shows a workload-dependent winner beyond noise.`) +
  (B ? ` Replication on ${B.label}: see §${scen.length + 3}.` : ` Single run so far; the Colab replication is pending.`);

// ---------- verification
const tests = D.tests;
const checks = [["Unit tests (tests/test_e2_analyze.py)", /failed|error/.test(tests) ? false : /passed/.test(tests) ? true : null, tests]];
for (const run of RUNS) {
  const aggs = scen.flatMap(sc => S(run, sc, "all").aggregate);
  const uniq = new Map(aggs.map(a => [`${a.config},${a.batch},${a.seq_len}`, a]));
  const vals = [...uniq.values()];
  const fails = scen.flatMap(sc => S(run, sc, "all").failures);
  const failedCfg = [...new Set(fails.map(f => f.config))];
  const rel = vals.map(a => a.spread_ms / a.median_ms).sort((x, y) => x - y);
  const maxDiff = Math.max(...vals.map(a => a.max_abs_diff ?? 0));
  const minCos = Math.min(...vals.map(a => a.min_cos_sim ?? 1));
  const nRep = Math.min(...vals.map(a => a.n));
  const tag = RUNS.length > 1 ? ` [${run.label}]` : "";
  checks.push([`Coverage${tag}`, vals.length > 0 && failedCfg.every(c => c === "ln_global"),
    `${vals.length} (config, shape) pairs measured; ${fails.length} failed builds${failedCfg.length ? " (" + failedCfg.join(", ") + ")" : ""} — ln_global failing is the known Torch-TensorRT error in the E4 log`]);
  checks.push([`Repeats${tag}`, nRep >= 5, `${nRep} repeats per pair`]);
  checks.push([`Numerical agreement with eager${tag}`, maxDiff <= 0.05 && minCos >= 0.9999,
    `max |Δ| = ${maxDiff.toFixed(4)} (FP16), min cosine similarity = ${minCos.toFixed(6)}`]);
  checks.push([`Within-run noise${tag}`, rel[Math.floor(rel.length / 2)] < 0.02,
    `repeat IQR: median ${f1(rel[Math.floor(rel.length / 2)] * 100)}% of latency, worst ${f1(rel[rel.length - 1] * 100)}%`]);
  if (run.build_noise) checks.push([`Build-to-build noise${tag}`, run.build_noise.median_gap_pct < 1,
    `${run.build_noise.config} vs trt_default: median gap ${f2(run.build_noise.median_gap_pct)}%, worst ${f2(run.build_noise.max_gap_pct)}% — differences below this are not evidence`]);
}
if (B) {
  let tot = 0, ok = 0, dTot = 0, dOk = 0;
  for (const sc of scen) for (const [v] of VIEWS) for (const r of agreement(sc, v) || []) {
    tot++; ok += r.same; if (r.decisiveBoth) { dTot++; dOk += r.same; }
  }
  checks.push(["Winners replicate on a second machine", dOk === dTot,
    `${ok}/${tot} cells consistent across runs; ${dOk}/${dTot} of the cells decisive in both runs have the same winner`]);
}
for (const [name, ok, ev] of checks)
  $("checks").append(el("tr", {}, el("td", {}, name),
    el("td", {class: ok === true ? "pass" : ok === false ? "fail" : ""}, ok === true ? "pass" : ok === false ? "fail" : "—"), el("td", {}, ev)));

// ---------- per scenario
let secNo = 3;
for (const sc of scen) {
  const sec = el("section", {});
  sec.append(el("h2", {}, `${secNo++} · Scenario ${sc}`));
  const pair = el("div", {class: "pair"});
  for (const [v, vname] of VIEWS) {
    const s = S(A, sc, v); if (!s) continue;
    const box = el("div", {}, el("h3", {}, vname));
    const spMax = Math.max(1.05, ...s.winners.map(w => w.speedup_vs_baseline));
    grid(box, BS, SQ, (b, q) => {
      const w = cellOf(s, b, q);
      if (!w) return el("div", {class: "cell empty"}, "not run");
      const col = rampColor(Math.log(w.speedup_vs_baseline) / Math.log(spMax));
      const n = el("div", {class: "cell", style: `background:${col.bg};color:${col.ink}`},
        el("b", {}, w.tie ? "tie" : w.best),
        el("span", {}, w.tie ? `${w.tied_with.length} within noise` : `+${f1(w.gap_pct)}% to next`),
        el("span", {}, `×${f2(w.speedup_vs_baseline)} vs eager`));
      bindTip(n, () => {
        const rows = s.aggregate.filter(a => a.batch === b && a.seq_len === q).sort((x, y) => x.median_ms - y.median_ms);
        return [el("div", {class: "r"}, `${sc} · ${vname} · batch ${b} × seq ${q}`), el("div", {class: "v"}, `${ms(w.best_ms)} ms`),
          el("div", {class: "r"}, w.tie ? `tied: ${w.tied_with.join(", ")}` : `fastest: ${w.best}`),
          el("div", {style: "margin-top:6px"}, ...rows.map(r => el("div", {}, `${ms(r.median_ms)} ms  `,
            el("span", {class: "r"}, `${r.config}${r.accel_regions != null ? ` · ${r.accel_regions} trt / ${r.eager_regions} torch` : ""}`))))];
      });
      return n;
    }, 92);
    box.append(el("p", {class: "note"}, `rows: batch · columns: sequence length · colour: winner's speedup over eager (log scale, up to ×${f2(spMax)})`));
    const t = el("table", {}, el("tr", {}, el("th", {}, "config"), el("th", {class: "n"}, "regret geomean"), el("th", {class: "n"}, "worst"),
      el("th", {class: "n"}, "decisive wins"), el("th", {class: "n"}, "blocks trt/torch")));
    for (const r of s.regret) {
      const a = s.aggregate.find(x => x.config === r.config) || {};
      t.append(el("tr", {}, el("td", {}, el("code", {}, r.config), r.config === s.verdict.best_fixed_config ? " ← best fixed" : "", r.complete ? "" : " (incomplete)"),
        el("td", {class: "n"}, pct(r.geomean_slowdown)), el("td", {class: "n"}, pct(r.max_slowdown)), el("td", {class: "n"}, r.outright_wins),
        el("td", {class: "n"}, a.accel_regions == null ? "—" : `${a.accel_regions}/${a.eager_regions}`)));
    }
    box.append(el("div", {class: "wrap"}, t));
    pair.append(box);
  }
  sec.append(pair);
  $("scenarios").append(sec);
}

// ---------- replication section
if (B) {
  const sec = $("repl");
  sec.append(el("h2", {}, `${secNo++} · Replication: ${A.label} vs ${B.label}`),
    el("p", {}, `Each cell shows the winner in both runs. Green: same winner, or one run's winner is inside the other's tie set. Red: the two machines disagree beyond noise.`));
  const pair = el("div", {class: "pair"});
  for (const sc of scen) for (const [v, vname] of VIEWS) {
    const ag = agreement(sc, v); if (!ag) continue;
    const box = el("div", {}, el("h3", {}, `${sc} · ${vname}`));
    grid(box, BS, SQ, (b, q) => {
      const r = ag.find(x => x.b === b && x.s === q);
      if (!r) return el("div", {class: "cell empty"}, "—");
      const n = el("div", {class: "cell", style: `background:var(--surface-2);border:2px solid ${r.same ? "var(--good)" : "var(--bad)"}`},
        el("b", {class: r.same ? "yes" : "no"}, r.same ? "agree" : "differ"),
        el("span", {}, r.a.tie ? "tie" : r.a.best), el("span", {class: "r"}, r.x.tie ? "tie" : r.x.best));
      bindTip(n, () => [el("div", {class: "r"}, `batch ${b} × seq ${q}`),
        el("div", {}, `${A.label}: ${r.a.tie ? "tie " + r.a.tied_with.join(", ") : r.a.best} (${ms(r.a.best_ms)} ms)`),
        el("div", {}, `${B.label}: ${r.x.tie ? "tie " + r.x.tied_with.join(", ") : r.x.best} (${ms(r.x.best_ms)} ms)`)]);
      return n;
    }, 80);
    pair.append(box);
  }
  sec.append(pair);
  // machine-to-machine latency ratio for the same config and shape
  const ratios = [];
  for (const sc of scen) for (const a of S(A, sc, "all").aggregate) {
    const x = S(B, sc, "all") && S(B, sc, "all").aggregate.find(y => y.config === a.config && y.batch === a.batch && y.seq_len === a.seq_len);
    if (x) ratios.push(x.median_ms / a.median_ms);
  }
  if (ratios.length) {
    ratios.sort((x, y) => x - y);
    sec.append(el("p", {}, `Same config and shape, ${B.label} ÷ ${A.label} latency: median ×${f2(ratios[Math.floor(ratios.length / 2)])}, ` +
      `range ×${f2(ratios[0])} – ×${f2(ratios[ratios.length - 1])} over ${ratios.length} pairs. A uniform shift means a slower or faster card; ` +
      `what matters for E2 is whether the ranking holds.`));
  }
}

// ---------- issues
for (const s of [
  "DistilBERT has 512 positions, so the proposal's seq 1024 column cannot run; the shared sweep drops it. Changing the model is a team decision.",
  "Every DistilBERT operator converts, so min_block_size only matters in the two forced-fallback scenarios (break_gelu, break_layernorm). Those are deliberate graph breaks; E3 keeps natural and forced fallbacks apart, and so should the write-up.",
  "ln_global fails to build on every shape (Torch-TensorRT error recorded in the E4 log); it is excluded from the fixed-config choice.",
  "The earlier ROCm stand-in (report_proxy.html) only validated the pipeline; none of its numbers are TensorRT numbers.",
]) $("issues").append(el("li", {}, s));
$("env").textContent = RUNS.map(r => `${r.label}\n${JSON.stringify(r.environment, null, 2)}\nbuild noise: ${JSON.stringify(r.build_noise)}`).join("\n\n");
document.body.dataset.ready = "1";
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
