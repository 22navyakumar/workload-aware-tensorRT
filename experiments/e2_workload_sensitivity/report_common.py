"""Shared page style for the E2 report generators."""

CSS = r""":root {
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
"""
