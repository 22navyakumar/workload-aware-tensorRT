"""Phase 2: build a partition map, the ordered list of TensorRT and PyTorch regions in a compiled graph.

Torch-TensorRT (dynamo IR) returns a torch.fx.GraphModule whose submodules are named
`_run_on_acc_N` (TensorRT) and `_run_on_gpu_N` (PyTorch fallback). With dryrun=True no engines
are built: the TRT regions stay as fx graphs, so we can also list the ops inside them.

Usage:
  python experiments/e1_partitioning/partition_map.py                      # default setting
  python experiments/e1_partitioning/partition_map.py --min-block-size 1 --strategy global
  python experiments/e1_partitioning/partition_map.py --all                # every mbs x strategy
  python experiments/e1_partitioning/partition_map.py --verify             # also build engines, check counts
"""
import argparse
import json
import operator
from collections import Counter

import torch

from common import MAPS, build_inputs, build_model, cleanup, compile_variant, config_id, load_configs

TRT, TORCH = "tensorrt", "pytorch"
SKIP_TARGETS = {operator.getitem}


def _op_name(node):
    target = node.target
    if isinstance(target, torch._ops.OpOverload):
        return str(target)  # e.g. 'aten.mm.default'
    return getattr(target, "__name__", str(target))


def _module_path(node):
    """Source module of an op (e.g. 'transformer.layer.3.ffn.lin1'), from export metadata."""
    stack = node.meta.get("nn_module_stack")
    if not stack:
        return None
    path = list(stack.values())[-1][0]
    return path.removeprefix("model.") if isinstance(path, str) else None


def _graph_ops(gm):
    """(op names, module paths) for the compute nodes of an fx graph."""
    ops, paths = [], []
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target not in SKIP_TARGETS:
            ops.append(_op_name(node))
            path = _module_path(node)
            if path and path not in paths:
                paths.append(path)
    return ops, paths


def _backend(name, module):
    if name.startswith("_run_on_acc"):
        return TRT
    if name.startswith("_run_on_gpu"):
        return TORCH
    return TRT if "TensorRT" in type(module).__name__ else TORCH


def _region(name, backend, module=None, ops=None, paths=None):
    if ops is None and isinstance(module, torch.fx.GraphModule):
        ops, paths = _graph_ops(module)
    return {
        "name": name,
        "backend": backend,
        "n_ops": len(ops) if ops is not None else None,  # None: built TRT engine, ops not visible
        "ops": dict(Counter(ops)) if ops is not None else None,
        "modules": paths or [],
    }


def partition_map(gm):
    """Ordered regions of a Torch-TensorRT compiled GraphModule, plus summary counts."""
    regions, inline_ops, inline_paths = [], [], []

    def flush_inline():
        if inline_ops:
            regions.append(_region("inline", TORCH, ops=list(inline_ops), paths=list(inline_paths)))
            inline_ops.clear()
            inline_paths.clear()

    for node in gm.graph.nodes:
        if node.op == "call_module":
            flush_inline()
            module = gm.get_submodule(node.target)
            regions.append(_region(node.target, _backend(node.target, module), module))
        elif node.op == "call_function" and node.target not in SKIP_TARGETS:
            # Ops left directly in the top-level graph run in PyTorch.
            inline_ops.append(_op_name(node))
            path = _module_path(node)
            if path and path not in inline_paths:
                inline_paths.append(path)
    flush_inline()

    backends = [r["backend"] for r in regions]
    torch_regions = [r for r in regions if r["backend"] == TORCH]
    trt_regions = [r for r in regions if r["backend"] == TRT]
    trt_counts = [r["n_ops"] for r in trt_regions]
    return {
        "n_trt_regions": len(trt_regions),
        "n_torch_regions": len(torch_regions),
        "n_boundaries": sum(a != b for a, b in zip(backends, backends[1:])),
        "n_trt_ops": sum(trt_counts) if None not in trt_counts else None,
        "n_torch_ops": sum(r["n_ops"] or 0 for r in torch_regions),
        "fallback_ops": dict(sum((Counter(r["ops"] or {}) for r in torch_regions), Counter())),
        "regions": regions,
    }


def render_text(pmap, title=""):
    """Readable partition map, one line per region."""
    lines = [title] if title else []
    lines.append(
        f"{pmap['n_trt_regions']} TensorRT region(s), {pmap['n_torch_regions']} PyTorch region(s), "
        f"{pmap['n_boundaries']} boundaries, {pmap['n_torch_ops']} op(s) in PyTorch"
    )
    lines.append(" -> ".join("TRT" if r["backend"] == TRT else "PT" for r in pmap["regions"]))
    for r in pmap["regions"]:
        size = f"{r['n_ops']} ops" if r["n_ops"] is not None else "engine"
        line = f"  [{r['backend']:8s}] {r['name']:16s} {size:>9s}"
        if r["backend"] == TORCH and r["ops"]:
            line += "  " + ", ".join(f"{op} x{n}" for op, n in r["ops"].items())
        if r["modules"]:
            where = r["modules"][0] if len(r["modules"]) == 1 else f"{r['modules'][0]} .. {r['modules'][-1]}"
            line += f"  @ {where}"
        lines.append(line)
    return "\n".join(lines)


def save_map(pmap, cid, kind):
    """Write maps/<config_id>.<kind>.json and .txt; kind is 'dryrun' or 'compiled'."""
    MAPS.mkdir(parents=True, exist_ok=True)
    (MAPS / f"{cid}.{kind}.json").write_text(json.dumps(pmap, indent=2))
    (MAPS / f"{cid}.{kind}.txt").write_text(render_text(pmap, f"{cid} ({kind})") + "\n")


def map_config(model, inputs, e1, batch, seq_len, mbs, strategy, forced, verify=False):
    """Dry-run partition map for one config, optionally checked against a real compile."""
    cid = config_id(batch, seq_len, mbs, strategy, forced)
    dry, _ = compile_variant(model, inputs, e1, mbs, strategy, forced, dryrun=True)
    pmap = partition_map(dry)
    save_map(pmap, cid, "dryrun")
    del dry
    cleanup()
    print(render_text(pmap, cid), "\n")
    if verify:
        trt, _ = compile_variant(model, inputs, e1, mbs, strategy, forced)
        real = partition_map(trt)
        save_map(real, cid, "compiled")
        del trt
        cleanup()
        same = all(pmap[k] == real[k] for k in ("n_trt_regions", "n_torch_regions", "n_boundaries"))
        print(f"verify: compiled graph {'matches' if same else 'DIFFERS FROM'} the dry run "
              f"({real['n_trt_regions']} TRT / {real['n_torch_regions']} PyTorch regions)\n")
    return pmap


def main():
    shared, e1 = load_configs()
    d, ref_wl = e1["default_setting"], e1["reference_workload"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-block-size", type=int, default=d["min_block_size"])
    parser.add_argument("--strategy", default=d["strategy"], choices=list(e1["strategies"]))
    parser.add_argument("--forced", default=d["forced"], choices=list(e1["forced_fallbacks"]))
    parser.add_argument("--batch", type=int, default=ref_wl["batch"])
    parser.add_argument("--seq-len", type=int, default=ref_wl["seq_len"])
    parser.add_argument("--all", action="store_true", help="map every min_block_size x strategy")
    parser.add_argument("--verify", action="store_true", help="also build engines and compare counts")
    args = parser.parse_args()

    model = build_model(shared)
    inputs = build_inputs(model, args.batch, args.seq_len)
    if args.all:
        settings = [(m, s, "none") for s in e1["strategies"] for m in shared["compiler_settings"]["min_block_size"]]
    else:
        settings = [(args.min_block_size, args.strategy, args.forced)]
    for mbs, strategy, forced in settings:
        map_config(model, inputs, e1, args.batch, args.seq_len, mbs, strategy, forced, args.verify)
    print(f"-> {MAPS}")


if __name__ == "__main__":
    main()
