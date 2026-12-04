"""Build the paper's two timelines from the same requests as the full-size plots."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from experiments.e3_gpu_profiling.timeline import representative_request


def main():
    here = Path(__file__).resolve().parent
    results = here.parents[1] / "results" / "e3_gpu_profiling"
    panels = [
        ("(a) Default and forced partitions", "job-47172-b1-s128-uryyfd",
         [("trt_default", "Default"), ("gelu_mbs5", "Forced GELU")]),
        ("(b) Forced GELU with and without replay", "job-48736-b1-s128-vDB8zy",
         [("gelu_mbs5", "Graphs off"), ("gelu_cudagraphs", "Graphs on")]),
    ]
    active, gap = "#145681", "#dce3e9"
    with plt.rc_context({"font.size": 8, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 1, figsize=(3.48, 2.25), sharex=True)
        fig.subplots_adjust(left=0.23, right=0.985, bottom=0.30, top=0.90, hspace=0.92)
        for ax, (title, run_name, configs) in zip(axes, panels):
            run = results / run_name
            with (run / "iterations.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            for y, (config, _) in enumerate(configs):
                cases = [row for row in rows if row["config_id"] == config]
                duration, kernels = representative_request(run, config, cases)
                lane = (y - 0.31, 0.62)
                ax.broken_barh([(0, duration)], lane, facecolors=gap)
                ax.broken_barh(kernels, lane, facecolors=active)
            ax.set_title(title, loc="left", fontsize=8.3, fontweight="bold", pad=4)
            ax.set_yticks([0, 1], [label for _, label in configs])
            ax.set_ylim(1.44, -0.44)
            ax.set_xlim(0, 3.05)
            ax.set_xticks([0, 1, 2, 3])
            ax.tick_params(axis="both", length=0, pad=3)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#9caab5", linewidth=0.45)
        axes[-1].set_xlabel("Time from request start in Nsight (ms)", labelpad=3)
        fig.legend(handles=[Patch(color=active, label="Kernel running"),
                            Patch(color=gap, label="No kernel running")],
                   loc="lower center", ncol=2, frameon=False, fontsize=7.5,
                   handlelength=1.1, columnspacing=1.1)
        fig.savefig(here / "figures" / "kernel_timelines.pdf", metadata={"CreationDate": None})
        plt.close(fig)


if __name__ == "__main__":
    main()
