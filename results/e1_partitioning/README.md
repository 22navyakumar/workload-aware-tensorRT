# E1 results: graph partitioning

**Unmodified, DistilBERT compiles to one TensorRT engine, so partitioning settings have almost nothing to change.** Every `min_block_size` gives the same single engine and the same latency (0.58 to 0.60 ms, 6.4× faster than PyTorch eager). Boundaries only appear when an operator is forced back to PyTorch, and then they are expensive: latency rises to 1.8 to 3.2 ms, and the number of TensorRT/PyTorch boundaries tracks latency closely (Spearman 0.93). Which operator falls back also matters, not only how many boundaries it creates.

Data: `sweep.csv` and `baseline.csv` (job 57218, one A100-SXM4-40GB node, 2026-12-04). Batch 1 × 128 tokens, FP16, 22 configs, 5 timing repeats of 100 iterations after a 2 s warm-up, the same protocol and software as E2 to E4 (`environment.md`). Reproduce with `sbatch hpc/e1.sbatch`.

## Setup

- **Settings swept.** `min_block_size` 1, 3, 5, 10, 20 × partitioner (fast, global). Forced fallbacks (`torch_executed_ops`) at `min_block_size` 1 and 5 × both partitioners: GELU, attention (`aten.scaled_dot_product_attention.default`) and LayerNorm (`aten.native_layer_norm.default`).
- **Partition maps.** For each config, a dry run lists the ops in every TensorRT and PyTorch region (`maps/*.dryrun.*`), and the real compile is mapped again (`maps/*.compiled.*`).
- **Noise floor.** The 5 repeats of each config differ by 0.8% (median; 6% at most). Differences below about 1% mean nothing.
- **Numerics.** Every config agrees with eager: cosine similarity 1.000, largest absolute difference 0.006 in FP16.

## Results

| Forced to PyTorch | TRT / PyTorch regions | Boundaries | Median latency | vs. eager (3.84 ms) | Compile |
|---|---|---|---|---|---|
| nothing, fast partitioner | 1 / 0 | 0 | 0.58 to 0.60 ms | 6.4× to 6.6× | 7 s |
| nothing, global partitioner | 1 / 0 | 0 | 0.65 to 0.67 ms | 5.8× to 5.9× | 7 s |
| GELU (6 ops) | 6 to 7 / 6 | 11 to 12 | 1.83 to 1.87 ms | 2.1× | 23 to 36 s |
| attention (6 ops) | 7 / 6 | 12 | 2.46 to 2.57 ms | 1.5× to 1.6× | 26 to 30 s |
| LayerNorm (13 ops) | 7 to 13 / 7 to 13 | 13 to 25 | 2.87 to 3.21 ms | 1.2× to 1.3× | 24 to 58 s |

![Latency vs. boundaries](figures/latency_vs_boundaries.png)
![Partition maps](figures/partition_maps.png)

## Findings

1. **Without fallbacks, `min_block_size` does nothing.** All 127 ops in the lowered graph have converters, so every value from 1 to 20 builds the same single engine; the latency differences (0.58 to 0.60 ms fast) are within 3%. This matches E4's partition check.
2. **Each boundary costs time.** Forcing GELU out splits the model into 6 to 7 engines and makes it 3.1× slower than the single engine; LayerNorm (two per layer, up to 25 boundaries) makes it 4.9× to 5.4× slower. Across all configs, boundaries and latency have Spearman 0.93.
3. **The operator matters, not just the boundary count.** GELU and attention fallbacks give the same partition structure (6 ops in PyTorch, 12 boundaries) but attention is 0.6 ms slower (2.47 vs. 1.86 ms). PyTorch's standalone attention is much slower than TensorRT's fused kernel, while GELU is cheap either way. E3's traces are the place to see this.
4. **With fallbacks, `min_block_size` starts to matter.** With LayerNorm forced out, `min_block_size` 5 also pushes the 4-op FFN segments (`linear`, `gelu`, `linear`, `add`) back to PyTorch: 37 ops in PyTorch instead of 13. That has fewer boundaries (13 vs. 25) but is slower (3.05 vs. 2.87 ms, fast partitioner), so fewer boundaries is not automatically better when it moves more work to PyTorch.
5. **The global partitioner is about 10% slower on the unmodified model** (0.65 vs. 0.59 ms), although both build one engine with no PyTorch regions. The gap is well above the noise floor and holds at every `min_block_size`; the cause is not visible in the partition map.
6. **Fallbacks also cost compile time:** 7 s for one engine, 23 to 58 s with forced fallbacks (more, smaller engines). Build times share a timing cache within the job, so treat `compile_s` as approximate.

## Caveats

- `b1_s128_mbs5_global_layernorm` fails to build (`AttributeError: 'GraphModule' object has no attribute '_frozen_param0'`), the same Torch-TensorRT 2.14.0 bug E4 hit with `ln_global`. With `min_block_size` 1 the same combination builds.
- A softmax fallback (`aten._softmax.default`) has no effect here: attention is a single fused SDPA op in the lowered graph, so the attention fallback replaces it.
- One workload only (batch 1 × 128). E2 and E4 cover how the picture changes with batch size and sequence length.
- `peak_mem_mb` counts PyTorch's allocator only, not memory inside TensorRT engines.

## Files

| File | Contents |
|---|---|
| `sweep.csv` | One row per config: settings, status, latency, region and boundary counts, ops in PyTorch, compile time, numerics, repeat spread |
| `baseline.csv` | PyTorch eager vs. default Torch-TensorRT |
| `summary.md` | Generated table of all configs (`analyze.py`) |
| `maps/` | Partition map per config, dry run and compiled, as JSON and text |
| `figures/` | Latency vs. boundaries, latency vs. `min_block_size`, partition maps |
| `environment.md` | GPU, driver and package versions of this run |
