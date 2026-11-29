# E3 run log

## 2026-11-29

- Brought the shared model configuration, compiler wrapper, timing harness and NYU Slurm setup onto the E3 branch from Tanish’s E4 commit `4babde5`.
- Prepared the matched batch-1, 128-token comparison on the class A100. Each configuration gets one PyTorch timeline and one Nsight Systems timeline.
- Submitted CPU environment build `47142` from the NYU Burst JupyterLab session using the four version constraints in this directory.
