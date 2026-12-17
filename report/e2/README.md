# E2 report section (IEEE format)

| File | What it is |
|---|---|
| `e2_section.tex` | The section body, no preamble. `report/main.tex` includes it after E3. |
| `e2_refs.bib` | Its four new references. It also cites three entries from `../e4/e4_refs.bib`. |
| `figures/*.pdf` | Two vector figures. |
| `make_figures.py` | Regenerates the figures and writes `numbers.json`, every number the text quotes. |
| `main.tex`, `main.pdf` | Standalone wrapper and its output (3 pages). |

Sources: `results/sweep/sweep.csv` (NYU A100), `results/e2_workload_sensitivity/sweep_colab_a100.csv`
(Colab A100), `results/e2_workload_sensitivity/sweep_proxy.csv` (AMD Radeon 8060S stand-in) and
`results/e2_workload_sensitivity/hpc_a100_summary.json`.

## Rebuilding

```bash
python report/e2/make_figures.py
cd report/e2 && tectonic main.tex     # or pdflatex main && bibtex main && pdflatex main && pdflatex main
cd report && tectonic main.tex        # the team draft: E3, E2, E4
```

After rerunning `make_figures.py`, compare `numbers.json` with the text before rebuilding.
