"""Shared helpers for the E1 scripts: configs, model and inputs, compilation variants, numerics, CSV output."""
import csv
import gc
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from harness.bench import benchmark as _benchmark  # noqa: E402
from harness.compile import compile_trt  # noqa: E402
from harness.model import LastHiddenState, load_model, make_inputs  # noqa: E402
from harness.sweep import settle  # noqa: E402

RESULTS = ROOT / "results" / "e1_partitioning"
MAPS = RESULTS / "maps"
FIGURES = RESULTS / "figures"


def load_configs():
    """Return (shared, e1) config dicts."""
    shared = yaml.safe_load((ROOT / "configs" / "workloads.yaml").read_text())
    e1 = yaml.safe_load((Path(__file__).parent / "e1_config.yaml").read_text())
    return shared, e1


def benchmark(fn, inputs, warmup=20, iters=100, settle_s=0.0):
    """harness.bench.benchmark, after keeping the GPU busy for settle_s seconds (see harness.sweep.settle)."""
    settle(fn, inputs, settle_s)
    return _benchmark(fn, inputs, warmup=warmup, iters=iters)


def build_model(shared):
    """Shared FP16 model in eval mode, wrapped to return last_hidden_state as a tensor."""
    model = LastHiddenState(load_model(shared["model"])).eval()
    return model


def build_inputs(model, batch, seq_len):
    return make_inputs(batch, seq_len, vocab_size=model.model.config.vocab_size)


def resolve_ops(names):
    """Turn strings like 'aten.gelu.default' into torch.ops.aten.gelu.default OpOverloads."""
    ops = set()
    for name in names:
        obj = torch.ops
        for part in name.split("."):
            obj = getattr(obj, part)
        ops.add(obj)
    return ops


def config_id(batch, seq_len, min_block_size, strategy, forced):
    return f"b{batch}_s{seq_len}_mbs{min_block_size}_{strategy}_{forced}"


def compile_variant(model, inputs, e1, min_block_size, strategy, forced, dryrun=False):
    """Compile one E1 configuration. Returns (module, compile_seconds)."""
    kwargs = dict(e1["strategies"][strategy])
    forced_ops = e1["forced_fallbacks"][forced]
    if forced_ops:
        kwargs["torch_executed_ops"] = resolve_ops(forced_ops)
    if dryrun:
        kwargs["dryrun"] = True
    torch.cuda.synchronize()
    start = time.perf_counter()
    module = compile_trt(model, inputs, min_block_size=min_block_size, **kwargs)
    torch.cuda.synchronize()
    return module, time.perf_counter() - start


@torch.inference_mode()
def run_once(fn, inputs):
    out = fn(*inputs)
    if isinstance(out, (tuple, list)):
        out = out[0]
    return out


def numerics(ref, out):
    """Agreement of a compiled output with the eager FP16 reference."""
    ref, out = ref.float(), out.float()
    diff = (ref - out).abs()
    cos = torch.nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0)
    return {
        "max_abs_diff": diff.max().item(),
        "mean_abs_diff": diff.mean().item(),
        "cosine_sim": cos.item(),
    }


def cleanup():
    """Free compiled engines between configurations so runs don't affect each other."""
    gc.collect()
    torch.cuda.empty_cache()
    torch._dynamo.reset()


def append_row(path, row):
    """Append one result row to a CSV, writing the header if the file is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def done_ids(path):
    """IDs of configurations already measured successfully (lets a sweep resume after a timeout)."""
    if not path.exists():
        return set()
    with path.open() as f:
        return {r["config_id"] for r in csv.DictReader(f) if r.get("status") == "ok"}
