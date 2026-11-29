# E3 experiment plan

The team is testing how the way Torch-TensorRT splits a model affects inference speed. E3 looks inside a request to explain the timing. It can start with the named builds in Tanish’s shared harness while E1 and E2 run their sweeps.

## First comparison

Use FP16 `distilbert-base-uncased` on one NYU A100. Hold the input, seed, compiler settings and GPU allocation constant. Begin with batch 1 and 128 tokens, where repeating a launch across engine boundaries could be visible in the timeline.

| Configuration | What changes |
| --- | --- |
| `trt_default` | The compiler chooses the partition with `min_block_size=5`. Record any fallback it produces. |
| `gelu_mbs5` | The same compiler settings, with GELU explicitly assigned to PyTorch. Record where fallback occurs. |

For each build, compare its output to eager PyTorch and save the actual partition. Use the shared 2-second settling period and five timing repeats, each with 20 warm-ups and 100 timed requests. Report the median of the five repeat medians.

Capture 10 synchronized requests per tool. Run PyTorch Profiler and Nsight Systems in separate processes so each tool sees the workload independently. Exclude engine building and warm-up from both traces. Label the requests so the CPU operator view and GPU timeline can be inspected by iteration.

## Interpreting the traces

For each Nsight range, count kernels, merge their overlapping intervals across streams, and measure how much of the request lies outside those intervals. That remainder can include CPU dispatch, synchronization and copies. Check the CPU CUDA API row and GPU streams together before attributing a gap to a launch. Use the ordinary timing runs to report latency because the profilers add overhead.

If the default compiler produces one TensorRT engine, report that observation explicitly. The GELU run measures an induced fallback. A second workload, or a naturally partitioned configuration identified by E1, can test how far that explanation carries.
