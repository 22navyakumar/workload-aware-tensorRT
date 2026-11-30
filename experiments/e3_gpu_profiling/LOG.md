# E3 run log

## 2026-11-30

- Enabled node-level Nsight tracing for graph replay in capture revision `c970858`. Both follow-ups used the same environment, compiler configurations and timing procedure as the original run.
- A100 job `48735` completed in 5 min 24 s on `b-19-23`. At batch 16 and 512 tokens, default TensorRT took 5.271 ms and forced GELU took 6.013 ms per batch. Both spent about 90% of each profiled request running kernels. [Large-input summary](../../results/e3_gpu_profiling/job-48735-b16-s512-wmTedU/summary.csv)
- A100 job `48736` completed in 4 min 56 s on `b-19-35`. At batch 1 and 128 tokens with GELU in PyTorch, enabling CUDA Graphs lowered latency from 1.807 ms to 0.560 ms. All ten Nsight requests in each build executed 116 kernels. Replay submitted them with a single graph launch per request. [Graph comparison](../../results/e3_gpu_profiling/job-48736-b1-s128-vDB8zy/summary.csv)
- Verified the raw archive against NYU’s checksum, reproduced both pairs of summary tables, and derived the per-request launch counts, gaps and representative timelines. [Results and figures](../../results/e3_gpu_profiling/README.md)

## 2026-11-29

- Brought the shared model configuration, compiler wrapper, timing harness and NYU Slurm setup onto the E3 branch from Tanish’s E4 commit `4babde5`.
- Prepared the matched batch-1, 128-token comparison on the class A100. Each configuration gets one PyTorch timeline and one Nsight Systems timeline.
- Submitted CPU environment build `47142` from the NYU Burst JupyterLab session using the four version constraints in this directory.
- CPU build `47142` completed in 5 min 34 s. Installed Nsight Systems 2026.6.1 under the user's Burst scratch directory and verified the vendor package checksum.
- A100 job `47172` ran commit `571af17` on node `b-19-120` and exited successfully in 4 min 29 s. It produced two PyTorch traces, two Nsight reports and 20 labeled Nsight request intervals. Both tables reproduced byte for byte from the downloaded raw captures.
- At batch 1 and 128 tokens, unprofiled latency was 0.583 ms for default TensorRT and 1.808 ms for forced GELU. Every captured kernel could be matched to its host launch. The [results](../../results/e3_gpu_profiling/README.md) include the measured partitions, dispatch times and timeline.
