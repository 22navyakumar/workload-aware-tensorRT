# E3 results on the NYU A100

Forcing DistilBERT to run GELU in PyTorch cost **3.10×** at one sequence of 128 tokens and **1.14×** at 16 sequences of 512 tokens, with CUDA Graphs off. At the smaller workload, turning on CUDA Graphs cut the forced build’s latency by **69%**. The traces show how much time the GPU spent between kernels in each case.

## Follow-up 1. Does the fallback still cost as much on larger inputs?

| Median per batch of 16 sequences × 512 tokens | Default TensorRT | GELU in PyTorch |
| --- | ---: | ---: |
| Latency with profiling off | **5.271 ms** | **6.013 ms** |
| TensorRT engines / PyTorch blocks | 1 / 0 | 6 / 6 |
| GPU kernels per request | 68 | 115 |
| Time with a GPU kernel running in Nsight | 4.892 ms | 5.529 ms |
| Time between the first and last kernels with no kernel running | 0.138 ms | 0.309 ms |

The fallback added **0.742 ms per batch**, or **14.1%**. A GPU kernel was running for about **90%** of the profiled request in both builds. Across all ten requests per build, the CPU had already entered the next launch call by the end of the preceding GPU work whenever there was a gap. At one sequence of 128 tokens, the original forced build spent only **23%** of the profiled request running kernels, with long gaps before CPU submission. This shows why the same split has a much smaller relative cost at the larger shape. [Timing summary](job-48735-b16-s512-wmTedU/summary.csv) · [Requests](job-48735-b16-s512-wmTedU/iterations.csv) · [Default dispatch](job-48735-b16-s512-wmTedU/trt_default/dispatch.csv) · [Forced dispatch](job-48735-b16-s512-wmTedU/gelu_mbs5/dispatch.csv)

![At batch 16 and 512 tokens, both builds keep the GPU running kernels through most of the request.](job-48735-b16-s512-wmTedU/timeline.png)

## Follow-up 2. Can CUDA Graphs recover the time lost on a small input?

| Median per request of 1 sequence × 128 tokens, GELU in PyTorch | CUDA Graphs off | CUDA Graphs on |
| --- | ---: | ---: |
| Latency with profiling off | **1.807 ms** | **0.560 ms** |
| TensorRT engines / PyTorch blocks | 6 / 6 | 6 / 6 |
| GPU kernels executed | 116 | 116 |
| Direct kernel launches from the CPU | 116 | 0 |
| Graph launches from the CPU | 0 | 1 |
| Time between the first and last kernels with no kernel running | 2.001 ms | 0.006 ms |

CUDA Graphs let the CPU submit a previously recorded sequence of GPU operations in one call. In all ten replayed requests, Nsight recorded one graph launch and all 116 kernels inside that graph. The partition and kernel count stayed the same while the gaps between kernels nearly disappeared. Ordinary latency fell by **1.247 ms**, a **3.23× speedup**. The gap measurements come from a separate, instrumented run. [Timing summary](job-48736-b1-s128-vDB8zy/summary.csv) · [Launches without graphs](job-48736-b1-s128-vDB8zy/gelu_mbs5/launches.csv) · [Launches with graphs](job-48736-b1-s128-vDB8zy/gelu_cudagraphs/launches.csv) · [Gaps without graphs](job-48736-b1-s128-vDB8zy/gelu_mbs5/dispatch.csv) · [Gaps with graphs](job-48736-b1-s128-vDB8zy/gelu_cudagraphs/dispatch.csv)

![The forced-GELU build shows separated groups of kernels with graphs off and a tightly spaced replay with graphs on.](job-48736-b1-s128-vDB8zy/timeline.png)

Tanish’s independent sweep also timed the single-engine build with CUDA Graphs enabled. At 1 × 128, his five-repeat medians were **0.493 ms** for the single engine and **0.559 ms** for forced GELU, both using graphs. His default compiler produced one engine and zero PyTorch blocks at all 20 input shapes. A trace of a naturally occurring fallback is still conditional on E1 identifying one. [Tanish’s measured sweep, job 29729](https://github.com/22navyakumar/workload-aware-tensorRT/blob/4babde5012ca685539948b92814906553adabd5e/results/sweep/sweep.csv)

### Follow-up run details

- NYU Burst jobs `48735` (16 × 512, node `b-19-23`, 5 min 24 s) and `48736` (1 × 128, node `b-19-35`, 4 min 56 s) each ran both sides of their comparison on a single A100-SXM4-40GB. The capture revision was `c970858`. All four configurations used the shared FP16 DistilBERT model and seed 0.
- Latencies use the median of five repeat medians with 100 timed requests per repeat and both profilers off. Each configuration also produced ten labeled requests in PyTorch Profiler and ten in Nsight Systems. Node-level tracing exposed the individual kernels in graph replay. GPU activity percentages measure the share of the traced request with at least one kernel running across the streams. The figures include profiler overhead.
- Every configuration had cosine similarity above 0.99999 against eager PyTorch on its test input. The largest absolute difference was 0.013672 at 16 × 512 and 0.003906 at 1 × 128. [Large-run metadata](job-48735-b16-s512-wmTedU/trt_default/torch.json) · [Graph-run metadata](job-48736-b1-s128-vDB8zy/gelu_cudagraphs/torch.json)
- The full archive is `~/e3-followups-c970858-traces.tar.gz` on NYU. Its verified SHA-256 is `850f1e601db181f65b32129c0ca867205c26dab73fd0d5a258bccdbbf36bab75`. Both sets of summary and iteration tables reproduced byte for byte from the downloaded captures. [Reproduction commands](../../experiments/e3_gpu_profiling/README.md)

## Original comparison at one sequence of 128 tokens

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

### What the traces show

PyTorch Profiler recorded one TensorRT engine call per default request. In every forced-GELU request it recorded six engine calls and six PyTorch GELU calls. The last fallback block also contains a linear operation, an addition and layer normalization. This experiment measures the effect of the resulting partition as a whole. [Default partition](job-47172-b1-s128-uryyfd/trt_default/torch.json) · [Forced partition](job-47172-b1-s128-uryyfd/gelu_mbs5/torch.json)

In Nsight, every GPU kernel matched a CPU launch call by correlation ID. For each gap between kernels, we checked when the CPU entered the launch call for the next kernel. With forced GELU, the median request spent **1.852 ms** between kernels, and the median time spent waiting for the CPU to enter the next launch call was **1.423 ms**. For the default build those values were **0.109 ms** and **0.002 ms**. This directly shows late CPU submission in the profiled run. The traces also show extra GPU work. Profiling changes the timing, so these durations cannot allocate the 1.226 ms ordinary latency difference exactly. [Analysis query](../../experiments/e3_gpu_profiling/dispatch.sql) · [Default launch timings](job-47172-b1-s128-uryyfd/trt_default/dispatch.csv) · [Forced-GELU launch timings](job-47172-b1-s128-uryyfd/gelu_mbs5/dispatch.csv)

### Original run details

- NYU Burst Slurm job `47172`, one NVIDIA A100-SXM4-40GB, FP16, batch 1 × 128 tokens. The same weights, input seed and `min_block_size=5` were used in both builds. This result covers one workload and a deliberately forced fallback. The default build showed zero natural fallbacks here.
- Both builds agreed with eager PyTorch to cosine similarity above 0.99999 on the tested input. Maximum absolute differences were 0.00390625 and 0.0048828125, respectively.
- The capture ran at commit `571af17` with cached DistilBERT revision `12040accade4e8a0f71eabdb258fecc2e7e948be`. PyTorch 2.14.1+cu130, Torch-TensorRT 2.14.0, TensorRT 11.1.0.106 and Transformers 5.22.2 match Tanish’s environment. [GPU and driver](job-47172-b1-s128-uryyfd/gpu.txt) · [Nsight version](job-47172-b1-s128-uryyfd/nsight-version.txt)
- The raw capture archive on the experiment owner’s NYU account is `~/e3-job-47172-traces.tar.gz`. Its SHA-256 is `54a3aeb9ceb192277138c27e44f1445bdd82853c21b2e8b78ed46f1e6a8d1210`. It contains the original Nsight reports, SQLite exports, PyTorch timelines, metadata and summary tables. [Reproduction commands](../../experiments/e3_gpu_profiling/README.md)
