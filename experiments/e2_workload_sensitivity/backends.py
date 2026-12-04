"""Named execution configurations for E2.

Two families, one interface: ``build(name, model, inputs) -> Built``.

* ``trt_mbs{N}``  Torch-TensorRT with ``min_block_size=N`` (the real experiment;
                  needs an NVIDIA GPU and ``torch_tensorrt``).
* ``graph_*``     A stand-in for machines without TensorRT (e.g. ROCm). The model
                  is split into stages (embeddings+mask, then each encoder layer)
                  and contiguous stages are captured as CUDA/HIP graphs. Each
                  captured region is one launch with no Python dispatch inside it;
                  every region boundary costs a graph launch, and a boundary next
                  to an eager region also costs a copy into the graph's static
                  input buffer. It isolates the *boundary* mechanism the proposal
                  is about. It does NOT fuse kernels or pick tactics the way
                  TensorRT does, so its speedups are not TensorRT speedups.
* ``eager``       Plain PyTorch, the baseline for both families.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from torch import nn

PROXY_CONFIGS = ["eager", "graph_r1", "graph_r2", "graph_r4", "graph_r7", "graph_half_eager"]


@dataclass
class Built:
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
    build_s: float
    # Regions compiled/captured vs. left in PyTorch. None when not applicable.
    accel_regions: int | None = None
    eager_regions: int | None = None
    keepalive: list = field(default_factory=list)  # graphs/buffers that must outlive fn


class Encoder(nn.Module):
    """HF model -> plain tensor output, so every backend returns the same thing."""

    def __init__(self, hf):
        super().__init__()
        self.hf = hf

    def forward(self, input_ids, attention_mask):
        return self.hf(input_ids, attention_mask).last_hidden_state


def trt_configs(min_block_sizes):
    return ["eager"] + [f"trt_mbs{n}" for n in min_block_sizes]


def build(name: str, hf_model, inputs) -> Built:
    t0 = time.perf_counter()
    if name == "eager":
        enc = Encoder(hf_model)
        return Built(fn=enc, build_s=0.0, accel_regions=0, eager_regions=1)
    if name.startswith("trt_mbs"):
        return _build_trt(hf_model, inputs, int(name[len("trt_mbs"):]), t0)
    if name.startswith("graph_"):
        return _build_graph(name, hf_model, inputs, t0)
    raise ValueError(f"unknown config {name!r}")


# --------------------------------------------------------------------- TensorRT
def _build_trt(hf_model, inputs, min_block_size, t0):
    from harness.compile import compile_trt  # imports torch_tensorrt

    enc = Encoder(hf_model).eval()
    with torch.inference_mode():
        trt_mod = compile_trt(enc, inputs, min_block_size=min_block_size)
    torch.cuda.synchronize()
    build_s = time.perf_counter() - t0
    # Torch-TensorRT's dynamo partitioner names TRT engines `_run_on_acc_<i>` and
    # PyTorch fallback submodules `_run_on_gpu_<i>`. If a future version renames
    # them the counts come back as None rather than a wrong number.
    names = [n for n, _ in trt_mod.named_children()]
    acc = sum(n.startswith("_run_on_acc") for n in names)
    gpu = sum(n.startswith("_run_on_gpu") for n in names)
    known = acc + gpu > 0
    return Built(fn=trt_mod, build_s=build_s,
                 accel_regions=acc if known else None,
                 eager_regions=gpu if known else None)


# ------------------------------------------------------------- graph stand-in
def _distilbert_stages(hf):
    """Stage list for DistilBERT: state is the tuple (hidden, mask4d)."""
    from transformers.masking_utils import create_bidirectional_mask

    def head(state):
        ids, mask = state
        h = hf.embeddings(ids)
        m = create_bidirectional_mask(config=hf.config, inputs_embeds=h, attention_mask=mask)
        return (h, m)

    def make_layer(layer):
        def run(state):
            h, m = state
            return (layer(h, m), m)
        return run

    return [head] + [make_layer(l) for l in hf.transformer.layer]


def _regions_for(name, n_stages):
    """-> list of (stage_indices, captured: bool)."""
    idx = list(range(n_stages))
    if name == "graph_half_eager":
        # Head + layer0 captured together, then odd layers fall back to eager:
        # 3 captured regions interleaved with 3 eager ones (for 6 layers).
        regions, cur = [], [0]
        for i in idx[1:]:
            layer = i - 1
            if layer % 2 == 0:
                cur.append(i)
            else:
                regions.append((cur, True))
                regions.append(([i], False))
                cur = []
        if cur:
            regions.append((cur, True))
        return [r for r in regions if r[0]]
    n = int(name[len("graph_r"):])
    if not 1 <= n <= n_stages:
        raise ValueError(f"{name}: region count must be 1..{n_stages}")
    return [([int(i) for i in chunk], True) for chunk in np.array_split(idx, n)]


def _run_stages(stages, ids, state):
    for i in ids:
        state = stages[i](state)
    return state


def _build_graph(name, hf, inputs, t0):
    if hf.config.model_type != "distilbert":
        raise NotImplementedError("graph stand-in stages are written for DistilBERT only")
    stages = _distilbert_stages(hf)
    regions = _regions_for(name, len(stages))
    ids, mask = inputs
    static_in = (ids.clone(), mask.clone())

    with torch.inference_mode():
        # Warm up on a side stream before capture (cuBLAS/hipBLAS handles, allocator).
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _run_stages(stages, range(len(stages)), static_in)
        torch.cuda.current_stream().wait_stream(s)

        plan, keep = [], []
        state = static_in
        for stage_ids, captured in regions:
            if not captured:
                plan.append(("eager", stage_ids, None))
                state = _run_stages(stages, stage_ids, state)  # shapes for the next buffer
                continue
            if plan and plan[-1][0] == "eager":
                # Previous region was eager: its output is a fresh tensor each call,
                # so this graph reads from a static buffer that we copy into.
                buf = tuple(t.clone() if t is not None else None for t in state)
            else:
                buf = state  # chained directly to the previous graph's static output
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = _run_stages(stages, stage_ids, buf)
            plan.append(("graph", g, (buf, out)))
            keep.append(g)
            state = out
        torch.cuda.synchronize()

    def fn(input_ids, attention_mask):
        static_in[0].copy_(input_ids)
        static_in[1].copy_(attention_mask)
        st = static_in
        for kind, a, b in plan:
            if kind == "eager":
                st = _run_stages(stages, a, st)
            else:
                buf, out = b
                if st is not buf:
                    for dst, src in zip(buf, st):
                        if dst is not None:
                            dst.copy_(src)
                a.replay()
                st = out
        return st[0]

    n_cap = sum(c for _, c in regions)
    return Built(fn=fn, build_s=time.perf_counter() - t0,
                 accel_regions=n_cap, eager_regions=len(regions) - n_cap,
                 keepalive=[keep, plan, static_in])
