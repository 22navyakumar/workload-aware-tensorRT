# E3 results on the NYU A100

**Sending GELU back to PyTorch made one 128-token DistilBERT request take 3.10× as long.** With its default settings, TensorRT ran the encoder as one engine. Forcing GELU into PyTorch split the same model into six TensorRT engines and six PyTorch blocks. The GPU ran more kernels, and the intervals before the CPU issued the next launch grew longer.

| Per request | Default TensorRT | GELU in PyTorch |
| --- | ---: | ---: |
| Latency with profiling off | 0.583 ms | 1.808 ms |
| TensorRT engines / PyTorch blocks | 1 / 0 | 6 / 6 |
| GPU kernels launched | 68 | 116 |
| Time with a GPU kernel running in Nsight | 0.384 ms | 0.644 ms |
| Time between kernels before the next CPU launch call began | 0.002 ms | 1.423 ms |

The latency is the median of five repeat medians, using 100 timed requests per repeat. The last three rows use medians across ten synchronized Nsight requests per configuration. PyTorch Profiler and Nsight each ran in their own process. [Measured summary](job-47172-b1-s128-uryyfd/summary.csv) · [Individual requests](job-47172-b1-s128-uryyfd/iterations.csv)

![Two Nsight request timelines. Default TensorRT executes a tight group of kernels. The forced-GELU run shows groups of kernels separated by longer gaps.](job-47172-b1-s128-uryyfd/timeline.png)

Each row shows the captured request closest to that configuration’s median traced duration. Both rows use the same time scale. The chart includes profiler overhead.

## What the traces show

PyTorch Profiler recorded one TensorRT engine call per default request. In every forced-GELU request it recorded six engine calls and six PyTorch GELU calls. The last fallback block also contains a linear operation, an addition and layer normalization. This experiment measures the effect of the resulting partition as a whole. [Default partition](job-47172-b1-s128-uryyfd/trt_default/torch.json) · [Forced partition](job-47172-b1-s128-uryyfd/gelu_mbs5/torch.json)

In Nsight, every GPU kernel matched a CPU launch call by correlation ID. For each gap between kernels, we checked when the CPU entered the launch call for the next kernel. With forced GELU, the median request spent **1.852 ms** between kernels, and the median time spent waiting for the CPU to enter the next launch call was **1.423 ms**. For the default build those values were **0.109 ms** and **0.002 ms**. This directly shows late CPU submission in the profiled run. The traces also show extra GPU work. Profiling changes the timing, so these durations cannot allocate the 1.226 ms ordinary latency difference exactly. [Analysis query](../../experiments/e3_gpu_profiling/dispatch.sql) · [Default launch timings](job-47172-b1-s128-uryyfd/trt_default/dispatch.csv) · [Forced-GELU launch timings](job-47172-b1-s128-uryyfd/gelu_mbs5/dispatch.csv)

## Run details

- NYU Burst Slurm job `47172`, one NVIDIA A100-SXM4-40GB, FP16, batch 1 × 128 tokens. The same weights, input seed and `min_block_size=5` were used in both builds. This result covers one workload and a deliberately forced fallback. The default build showed zero natural fallbacks here.
- Both builds agreed with eager PyTorch to cosine similarity above 0.99999 on the tested input. Maximum absolute differences were 0.00390625 and 0.0048828125, respectively.
- The capture ran at commit `571af17` with cached DistilBERT revision `12040accade4e8a0f71eabdb258fecc2e7e948be`. PyTorch 2.14.1+cu130, Torch-TensorRT 2.14.0, TensorRT 11.1.0.106 and Transformers 5.22.2 match Tanish’s environment. [GPU and driver](job-47172-b1-s128-uryyfd/gpu.txt) · [Nsight version](job-47172-b1-s128-uryyfd/nsight-version.txt)
- The raw capture archive on the experiment owner’s NYU account is `~/e3-job-47172-traces.tar.gz`. Its SHA-256 is `54a3aeb9ceb192277138c27e44f1445bdd82853c21b2e8b78ed46f1e6a8d1210`. It contains the original Nsight reports, SQLite exports, PyTorch timelines, metadata and summary tables. [Reproduction commands](../../experiments/e3_gpu_profiling/README.md)
