# E3 paper and presentation materials

[Read the one-page E3 paper](main.pdf) or [download the two editable presentation slides with speaker notes](../../slides/e3/e3_gpu_profiling.pptx). The [experiment results](../../results/e3_gpu_profiling/README.md) include the measurements, individual request timings and full-size timelines for all three comparisons.

The [combined working draft](../e3_e4_draft.pdf) contains E3 and Tanish’s E4 section from [his pull request at revision `4babde5`](https://github.com/22navyakumar/workload-aware-tensorRT/tree/4babde5012ca685539948b92814906553adabd5e/report/e4). The [team LaTeX file](../main.tex) includes E3 and picks up E4 when its directory is present. With both sections in the checkout, run `pdflatex main`, `bibtex main`, then `pdflatex main` twice from the `report` directory. E1 and E2 can be inserted before E3 as their authors finish them.

For a separate team paper, copy the `e3` directory beside the main file, load `graphicx` and `booktabs`, and add the following lines where the section belongs.

```tex
\newcommand{\EThreeFigDir}{e3/figures}
\input{e3/e3_section}
```

The slide file contains two content slides. Both use the original GPU timelines. The latency table, titles, captions and speaker notes are editable. The notes link to the measurements for each slide.

To rebuild the standalone paper, run `pdflatex main.tex` twice from `report/e3/` with the standard `IEEEtran` class installed. The vector figure is included. To regenerate it after restoring the original Nsight SQLite files, run `python -m report.e3.make_figures` from the repository root with Matplotlib installed.
