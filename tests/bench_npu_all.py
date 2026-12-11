#!/usr/bin/env python3
"""Full-coverage benchmark: every registered operator, measured or explained.

The backend's registration table is the source of truth: each ``m.impl`` entry
in the NPU sources names one aten operator.  For every entry this driver
resolves the same aten name on the reference side, synthesises one argument
list from that schema, runs both sides on the same inputs, checks the outputs
numerically and times both.

Every registration ends in exactly one bucket and the report prints all
counts.  Nothing is dropped silently:

  measured            a ratio is reported, with the parity verdict
  no reference        the aten name has no callable entry on the other side
  bad inputs          the reference rejected the synthesised arguments
  reference crashed   the reference implementation faulted on those arguments
  tp failed           the reference is fine but this side raises or faults
  tp mismatch         both run, but the outputs differ beyond tolerance

Each operator is evaluated in its own child process, so a fault in either
implementation costs one row instead of the whole run.
"""

import argparse
import glob
import json
import os
import re
import statistics
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")

import tensorplay as tp

REG = re.compile(r'm\.impl\("(?P<name>[^"]+)"')

INDEX_ARGS = {"index", "indices", "target", "targets", "labels", "dim_index",
              "permutation", "source_index", "ids", "positions"}
BOOL_ARGS = {"condition", "mask"}
CHANNEL_ARGS = {"weight", "bias", "scale", "zero_point", "mean", "rstd", "invstd",
                "running_mean", "running_var", "save_mean", "save_invstd",
                "gamma", "beta", "channel_max", "channel_min"}

STR_DEFAULTS = {"equation": "ij,jk,kl->il",
                "padding_mode": "zeros", "approximate": "none", "reduction": "sum",
                "diagonal": 0, "kind": "linear", "rounding_mode": "trunc",
                "norm": "backward"}
INT_DEFAULTS = {"dim": 1, "dims": [1], "dim0": 0, "dim1": 1, "dim2": 2, "dim3": 3, "k": 3,
                "split_size": 2, "num_splits": 2, "sections": [3, 3],
                "repeats": [2, 1], "start": 0, "end": 10, "step": 1, "groups": 1,
                "axis": 0, "n": 4, "batch": 1, "chunk_size": 2, "rank": 2,
                "num_heads": 2, "head_dim": 4}
FLOAT_DEFAULTS = {"p": 0.5, "eps": 1e-5, "alpha": 1.0, "beta": 1.0, "value": 1.0,
                  "beta1": 0.9, "beta2": 0.999, "lr": 0.1, "scale": 1.0,
                  "growth_factor": 2.0, "backoff_factor": 0.5,
                  "negative_slope": 0.01, "lambd": 1.0, "divisor": 1.0,
                  "other": 2.0, "self": 1.0, "exponent": 2.0, "fill_value": 0.0,
                  "momentum": 0.1, "threshold": 0.5, "min": -1.0, "max": 1.0, "p": 1.0,  # noqa: F601
                  "min_val": -1.0, "max_val": 1.0, "posinf": 1.0, "neginf": -1.0,
                  "start": 0.0, "end": 1.0, "step": 0.1, "bound": 1.0}
ARRAY_RULES = {"stride": 1, "dilation": 1, "output_padding": 0, "padding": 0,
               "pad": 0, "kernel_size": 2, "output_size": 4, "pooled_size": 4,
               "img_size": 8, "dims": None, "gene_shape": None}


def registrations(root):
    table, seen = [], set()
    for path in sorted(glob.glob(os.path.join(root, "tensorplay_npu", "csrc", "*.cpp"))):
        family = os.path.basename(path)[:-4]
        with open(path) as fh:
            for line in fh:
                m = REG.search(line)
                if not m:
                    continue
                name = m.group("name")
                if name in seen:
                    continue
                seen.add(name)
                table.append((family, name))
    return table


# A registration names its overload in this project's spelling, so the lookup
# tries the equivalent aten spellings before giving up.
PREFERRED_OVERLOADS = ("default", "int", "input", "Scalar", "Tensor",
                       "memory_format", "x", "dx", "dy", "start")


def resolve(name):
    base, _, overload = name.partition(".")
    op = getattr(torch.ops.aten, base, None)
    if op is None:
        return None
    candidates = list(op.overloads())
    if overload:
        for spelling in (overload, f"int_{overload}", f"{overload}_int"):
            if spelling in candidates:
                return getattr(op, spelling)
        return None
    for spelling in PREFERRED_OVERLOADS:
        if spelling in candidates:
            return getattr(op, spelling)
    plain = [candidate for candidate in candidates if not candidate.endswith("out")]
    if len(plain) != 1:
        return None
    return getattr(op, plain[0])


def rank_count(base):
    rank = re.search(r"([123])d(?=_|$)", base)
    return int(rank[1]) if rank else 2


def rank_plan(base):
    """Extents for the spatial operators, following the rank the name spells."""
    if rank_count(base) == 1:
        return (1, 3, 8), (4, 3, 3), (4,), [2], [1]
    if rank_count(base) == 3:
        return (1, 3, 6, 6, 6), (4, 3, 3, 3, 3), (4,), [2, 2, 2], [1, 2, 3]
    return (1, 3, 8, 8), (4, 3, 3, 3), (4,), [2, 2], [1, 2]


def shape_plan(base):
    plan = {}
    data, kernel, channel, window, _ = rank_plan(base)
    # The spatial operators keep their rank in the name, and a leading
    # underscore does not change it: ``_adaptive_avg_pool3d`` is the same 5-D
    # recipe as ``adaptive_avg_pool3d``.
    bare = base[1:] if base.startswith("_") else base
    if base == "searchsorted":
        plan.update(sorted_sequence=(8,), self=(8,), values=(4,))
    elif base.startswith(("index_add", "index_copy", "index_fill", "index_select")):
        plan.update(self=(6, 8), index=(3,), source=(6, 3), value=())
    elif base.startswith(("conv", "_conv")):
        if bare.startswith("conv_transpose"):
            kernel = (kernel[1], kernel[0], *kernel[2:])
        plan.update(input=data, weight=kernel, bias=channel)
        if bare == "convolution_backward":
            spatial = tuple(size - extent + 1 for size, extent in zip(data[2:], kernel[2:]))
            plan["grad_output"] = (data[0], channel[0], *spatial)
    elif bare.startswith(("max_pool", "avg_pool", "adaptive_", "upsample",
                          "grid_sampler", "fractional_max_pool")):
        plan.update(input=data, self=data, grid=(data[0], *data[2:], rank_count(base)))
        if bare.startswith("upsample"):
            plan["input"] = data
            plan["self"] = data
        if bare.endswith("backward"):
            # The backward form takes the gradient of the resized result, whose
            # extents the matching forward produces; leaving it at the generic
            # shape would make the pair describe a pool that maps 8 to 8.
            if bare.startswith("grid_sampler"):
                plan["grad_output"] = data
            elif bare.startswith("avg_pool"):
                spatial = tuple(size - extent + 1 for size, extent in zip(data[2:], window))
                plan["grad_output"] = (data[0], data[1], *spatial)
            else:
                extents = int_list_for("output_size", base)
                plan["grad_output"] = (data[0], data[1], *extents)
    elif base in ("addmm", "addmm_", "baddbmm", "baddbmm_"):
        plan.update(self=(6, 4), input=(6, 4), mat1=(6, 5), mat2=(5, 4),
                    batch1=(2, 4, 5), batch2=(2, 5, 3))
    elif base.startswith(("glu",)) and base.endswith("backward"):
        plan.update(grad_output=(6, 4), self=(6, 8), input=(6, 8))
    elif base.startswith(("matmul", "mm", "bmm", "addmm", "baddbmm", "mv", "dot",
                          "inner", "outer", "linear", "addmv", "addr", "tensordot",
                          "einsum", "chain_matmul")):
        plan.update(self=(6, 5), mat1=(6, 5), mat2=(5, 4), other=(5,), input=(4,),
                    weight=(6, 5), bias=(6,), batch1=(2, 4, 5), batch2=(2, 5, 3),
                    vec=(5,), vec1=(6,), vec2=(5,), mat=(6, 5))
    elif base.startswith(("batch_norm", "group_norm", "layer_norm", "instance_norm",
                          "native_batch_norm", "native_group_norm",
                          "native_layer_norm")):
        plan.update(input=(2, 4, 5, 5), self=(2, 4, 5, 5), weight=(4,), bias=(4,),
                    running_mean=(4,), running_var=(4,), save_mean=(4,),
                    save_invstd=(4,), mean=(4,), rstd=(4,), invstd=(4,),
                    grad_output=(2, 4, 5, 5))
    elif base.startswith("embedding"):
        plan.update(weight=(10, 4), indices=(3, 4))
    elif base.startswith(("softmax", "log_softmax", "gumbel")):
        plan.update(self=(6, 8), input=(6, 8))
    elif bare.startswith(("prelu", "_prelu")):
        # ``prelu`` takes the slope as a one-dimensional channel vector; the
        # uncoupled form takes any broadcastable slope, so it is given the
        # per-channel layout of a convolution, which every backend reads the
        # same way.
        slope = (1, 4, 1, 1) if "_prelu" in base else (4,)
        plan.update(self=(2, 4, 5, 5), input=(2, 4, 5, 5), weight=slope,
                    grad_output=(2, 4, 5, 5))
    elif base.startswith("_amp"):
        plan.update(self=(1,), scale=(1,), found_inf=(1,), growth_tracker=(1,))
    elif base.startswith("_foreach_"):
        plan.update(self=(4, 4), other=(4, 4), tensors=[(4, 4)], grads=[(4, 4)],
                    scalars=[1.0], scalars1=[1.0], scalars2=[1.0], scalars3=[1.0])
    elif base.startswith("_transform"):
        plan.update(self=(2, 3, 4), input=(2, 3, 4), qkv=(2, 3, 4), weight=(3,), bias=(3,))
    elif base in ("item", "_local_scalar_dense", "_choose_qparams_per_tensor",
                  "_choose_qparams_optimized"):
        plan.update(self=(1,), input=(1,), ratio=(1,))
    elif base.startswith("topk"):
        plan.update(self=(6, 8), input=(6, 8), other=(6, 3))
    elif base in ("_cummax_helper", "_cummin_helper"):
        # The running extreme and its position are written side by side into
        # buffers the caller sized like the input.
        plan.update(self=(6, 8), values=(6, 8), indices=(6, 8))
    return plan


def int_list_for(argname, base):
    if argname == "bias_sizes" and base == "convolution_backward":
        return [4]
    if argname == "output_mask" and base.startswith("grid_sampler"):
        return [True, True]
    if argname == "output_size" and base.startswith("upsample"):
        return [16] * rank_count(base)
    if argname == "output_size" and "adaptive" in base:
        return [3] * rank_count(base)
    if argname == "output_size" and "upsample" in base:
        return [16] * rank_count(base)
    if argname == "input_size" and "upsample" in base:
        return [1, 3] + [8] * rank_count(base)
    fill = ARRAY_RULES.get(argname)
    if fill is None:
        return None
    count = rank_count(base)
    if argname == "pad":
        count *= 2
    return [fill] * count


def build_plan(op, name, trim=True):
    """One argument list: (argument name, kind, value, keyword-only).

    ``trim`` drops arguments left at their default; the realistic profile keeps
    them so a mode the walk would drop can still be set afterwards.
    """
    schema = op._schema
    base = name.partition(".")[0]
    tensor_plan = shape_plan(base)
    args = []
    for arg in schema.arguments:
        atype = str(arg.type)
        kwonly = bool(getattr(arg, "kwarg_only", False))
        bare = re.sub(r"\([^)]*\)", "", atype).replace("?", "")
        if base == "searchsorted" and arg.name == "sorter":
            args.append((arg.name, "none", None, kwonly))
            continue
        if arg.name in ("dtype", "layout", "device", "pin_memory", "memory_format"):
            args.append((arg.name, "none", None, kwonly))
            continue
        while True:
            wrapped = re.match(r"Optional\[(.*)\]$", bare)
            if not wrapped:
                break
            bare = wrapped.group(1)
        if bare.startswith("Tensor["):
            args.append((arg.name, "tensor_list", ("float32", (4, 5)), kwonly))
            continue
        if bare.startswith("Tensor"):
            if arg.name == "target" and base.endswith("_loss"):
                args.append((arg.name, "tensor", ("int64", (4,), "index"), kwonly))
                continue
            if base.startswith("_assert") and arg.name == "self":
                args.append((arg.name, "tensor", ("bool", (), "half"), kwonly))
                continue
            if base.startswith("_foreach_") and arg.name == "other" and not kwonly:
                args.append((arg.name, "tensor", ("float32", (), "randn"), kwonly))
                continue
            if arg.name in tensor_plan:
                shape = tensor_plan[arg.name]
                if base == "searchsorted" and arg.name == "sorted_sequence":
                    args.append((arg.name, "tensor", ("float32", shape, "sorted"), kwonly))
                elif base.startswith("logical_"):
                    # The predicate operators read flags, so their operands are
                    # built as flags.
                    args.append((arg.name, "tensor", ("bool", shape, "half"), kwonly))
                elif base.startswith(("bitwise_", "lshift", "rshift", "__lshift__", "__rshift__")):
                    args.append((arg.name, "tensor", ("int64", shape, "index"), kwonly))
                elif name.startswith("_amp") and arg.name == "growth_tracker":
                    args.append((arg.name, "tensor", ("int32", shape, "index"), kwonly))
                elif arg.name in INDEX_ARGS:
                    args.append((arg.name, "tensor", ("int64", shape, "index"), kwonly))
                elif arg.name in BOOL_ARGS:
                    args.append((arg.name, "tensor", ("bool", shape, "half"), kwonly))
                else:
                    args.append((arg.name, "tensor", ("float32", shape, "randn"), kwonly))
            elif base.startswith("logical_"):
                args.append((arg.name, "tensor", ("bool", (6, 8), "half"), kwonly))
            elif base.startswith(("bitwise_", "lshift", "rshift", "__lshift__", "__rshift__")):
                args.append((arg.name, "tensor", ("int64", (6, 8), "index"), kwonly))
            elif arg.name in INDEX_ARGS:
                args.append((arg.name, "tensor", ("int64", (4, 4), "index"), kwonly))
            elif arg.name in BOOL_ARGS:
                args.append((arg.name, "tensor", ("bool", (6, 8), "half"), kwonly))
            elif arg.name in CHANNEL_ARGS:
                args.append((arg.name, "tensor", ("float32", (4,), "randn"), kwonly))
            else:
                args.append((arg.name, "tensor", ("float32", (6, 8), "randn"), kwonly))
            continue
        if bare in ("int", "SymInt"):
            value = INT_DEFAULTS.get(arg.name)
            if value is None:
                value = 2 if arg.name.endswith(("dim", "axis", "k")) else 1
            args.append((arg.name, "int", value, kwonly))
            continue
        if ("?" in atype or "Optional[" in atype) and bare in ("float", "Scalar", "number"):
            args.append((arg.name, "none", None, kwonly))
            continue
        if bare in ("float", "Scalar", "number"):
            if base.startswith(("bitwise_", "lshift", "rshift", "logical_")):
                args.append((arg.name, "int", 2 if arg.name == "other" else 1, kwonly))
            else:
                args.append((arg.name, "float",
                             FLOAT_DEFAULTS.get(arg.name, 1.0), kwonly))
            continue
        if bare == "bool":
            # An unsorted distinct-value result has no defined order, so two
            # correct answers can differ elementwise; asking for sorted keeps
            # the elementwise comparison meaningful.
            args.append((arg.name, "bool", arg.name == "sorted", kwonly))
            continue
        if bare == "str":
            value = STR_DEFAULTS.get(arg.name, "sum")
            if arg.name == "side":
                value = "left"
            if arg.name == "mode":
                # Each family names its modes differently: decompositions take
                # reduced/complete/none, the samplers take nearest/linear/...
                if "qr" in base or "svd" in base or "eig" in base or "cholesky" in base:
                    value = "reduced" if "eig" not in base else "none"
                elif "fold" in base or "unfold" in base or "pad" in base or "interpolate" in base:
                    value = "constant"
                else:
                    value = "nearest"
            args.append((arg.name, "str", value, kwonly))
            continue
        if arg.name == "target" and base.endswith("_loss"):
            args.append((arg.name, "tensor", ("int64", (4,), "index"), kwonly))
            continue
        if bare.startswith("List["):
            inner = bare[5:-1]
            shaped = int_list_for(arg.name, base)
            if shaped is not None and inner in ("int", "SymInt", "bool"):
                args.append((arg.name, "bool_list" if inner == "bool" else "int_list",
                             shaped, kwonly))
                continue
            if inner.startswith("Tensor"):
                args.append((arg.name, "tensor_list", ("float32", (4, 5)), kwonly))
            elif inner == "bool":
                args.append((arg.name, "bool_list", [True, True, True], kwonly))
            elif inner in ("float", "double", "Scalar", "number"):
                count = 3 if base.startswith("_foreach_") else 2
                args.append((arg.name, "float_list", [0.5, 1.5, 2.5][:count], kwonly))
            else:
                args.append((arg.name, "int_list", [0, 1], kwonly))
            continue
        fixed = re.match(r"(SymInt|int|float|bool)\[(\d+)\]", bare)
        if fixed:
            count = int(fixed.group(2))
            inner = fixed.group(1)
            shaped = int_list_for(arg.name, base)
            if shaped is not None:
                args.append((arg.name, "int_list", shaped[:count] or [1] * count, kwonly))
            elif inner in ("float",):
                args.append((arg.name, "float_list", [0.5] * count, kwonly))
            elif inner == "bool":
                args.append((arg.name, "bool_list", [True] * count, kwonly))
            elif arg.name == "output_size":
                args.append((arg.name, "int_list", [4] * count, kwonly))
            elif arg.name in ("kernel_size",):
                args.append((arg.name, "int_list", [2] * count, kwonly))
            elif arg.name in ("padding", "pad"):
                args.append((arg.name, "int_list", [0] * count, kwonly))
            elif arg.name in ("dim", "dims"):
                args.append((arg.name, "int_list", list(range(count)), kwonly))
            else:
                args.append((arg.name, "int_list", [1] * count, kwonly))
            continue
        if bare in ("int[]", "SymInt[]", "float[]", "bool[]"):
            shaped = int_list_for(arg.name, base)
            if shaped is not None:
                args.append((arg.name, "int_list", shaped, kwonly))
            elif bare == "float[]":
                args.append((arg.name, "float_list", [0.5, 1.5], kwonly))
            elif bare == "bool[]":
                args.append((arg.name, "bool_list", [True, True, True], kwonly))
            elif arg.name == "dims":
                args.append((arg.name, "int_list", [0, 1], kwonly))
            else:
                args.append((arg.name, "int_list", [0, 1], kwonly))
            continue
        if arg.default_value is not None:
            if isinstance(arg.default_value, (list, tuple)) and not arg.default_value:
                args.append((arg.name, "int_list", [0, 1], kwonly))
            else:
                args.append((arg.name, "default", arg.default_value, kwonly))
            continue
        args.append((arg.name, "none", None, kwonly))
    # Leaving a keyword at its own default and leaving it out mean the same
    # thing, and the binding only takes the arguments it declares, so a value
    # that already equals the default is dropped.
    if not trim:
        return args
    declared = {arg.name: arg.default_value for arg in schema.arguments}
    kept = []
    for entry in args:
        name, _, value, kwonly = entry
        if kwonly and name in declared:
            default = declared[name]
            same = value is None and default is None
            if not same and default is not None and not isinstance(default, (list, tuple)):
                try:
                    same = bool(value == default)
                except Exception:
                    same = False
            if same:
                continue
        kept.append(entry)
    # A trailing argument left at its default is also left out: the call reads
    # the same, and the binding need not declare it.
    while kept and not kept[-1][3] and kept[-1][0] in declared:
        name, _, value, _ = kept[-1]
        default = declared[name]
        if value is None and default is None:
            kept.pop()
            continue
        if default is None or isinstance(default, (list, tuple)):
            break
        try:
            if value == default:
                kept.pop()
                continue
        except Exception:
            pass
        break
    return kept


def _fill(spec):
    if len(spec) == 2:
        dtype, shape = spec
        fill = "randn"
    else:
        dtype, shape, fill = spec
    if fill == "sorted":
        return np.arange(int(np.prod(shape)), dtype=dtype).reshape(shape)
    if fill == "index":
        arr = np.zeros(shape, dtype=np.int32 if dtype == "int32" else np.int64)
        if arr.ndim >= 2:
            lim = max(1, shape[-2])
            arr[:] = np.arange(int(np.prod(shape))).reshape(shape) % lim
        else:
            arr[:] = np.arange(int(np.prod(shape))) % max(1, shape[0])
        return arr
    if fill == "half":
        arr = np.zeros(shape, dtype=np.bool_)
        arr.reshape(-1)[::2] = True
        return arr
    if fill == "triu":
        return np.triu(np.ones(shape, dtype=np.bool_), 1)
    if fill == "tril":
        return np.tril(np.ones(shape, dtype=np.bool_))
    if dtype == "bool":
        # A boolean operand is built as one: the operators that read flags
        # take the flag type, not a numeric stand-in.
        arr = np.zeros(shape, dtype=np.bool_)
        arr.reshape(-1)[::2] = True
        return arr
    return np.random.default_rng(0).standard_normal(shape).astype(dtype)


# These take their operands as separate positional arguments rather than as a
# list, so one synthesised list is spread over the call.
SPREAD_OPERANDS = ("block_diag", "broadcast_tensors", "cartesian_prod")


def materialise(plan, device, side, base=""):
    positional, keyword = [], {}
    for argname, kind, value, kwonly in plan:
        if kind == "tensor_list" and base in SPREAD_OPERANDS:
            entries = []
            for _ in range(3):
                arr = _fill(value)
                if side == "tp":
                    entry = tp.tensor(arr)
                    entries.append(entry if device == "cpu" else entry.to("npu"))
                else:
                    entry = torch.from_numpy(arr)
                    entries.append(entry if device == "cpu" else entry.npu())
            positional.extend(entries)
            continue
        if kind == "tensor":
            arr = _fill(value)
            if side == "tp":
                item = tp.tensor(arr)
                item = item if device == "cpu" else item.to("npu")
            else:
                item = torch.from_numpy(arr)
                item = item if device == "cpu" else item.npu()
        elif kind == "tensor_list":
            item = []
            for _ in range(3):
                arr = _fill(value)
                if side == "tp":
                    entry = tp.tensor(arr)
                    item.append(entry if device == "cpu" else entry.to("npu"))
                else:
                    entry = torch.from_numpy(arr)
                    item.append(entry if device == "cpu" else entry.npu())
        else:
            item = value
        if kwonly:
            keyword[argname] = item
        else:
            positional.append(item)
    return positional, keyword


_RUNTIME = None


def sync(device):
    if device == "cpu":
        return
    if _RUNTIME is not None:
        _RUNTIME.synchronize()
    # The side under test may run without the reference library loaded; its
    # auto-loading is disabled so the two backends do not collide on the
    # device name, which leaves ``torch.npu`` absent.
    npu = getattr(torch, "npu", None)
    if npu is not None:
        npu.synchronize()


def host_array(value):
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided:
            value = value.to_dense()
        return value.numpy(force=True)
    if isinstance(value, tp.Tensor):
        value = value.detach().cpu()
        if value.layout != tp.strided:
            value = value.to_dense()
        return value.numpy()
    return np.asarray(value)


def snapshot(value):
    """A host copy of a result, taken before the timing loop can overwrite it.

    A writing operator returns one of its own operands, so the tensor a single
    call produced is rewritten by every repetition that follows; the parity
    verdict has to be read off a copy made at that point.
    """
    if isinstance(value, (list, tuple)):
        return [snapshot(item) for item in value]
    if isinstance(value, (torch.Tensor, tp.Tensor)):
        return host_array(value).copy()
    return value


def observed_result(op, result, args, kwargs):
    """Include input tensors written by operators such as the in-place foreach."""
    arguments = op._schema.arguments
    written = [arg.name for arg in arguments if arg.alias_info and arg.alias_info.is_write]
    if not written:
        return result
    passed = {arg.name: value for arg, value in zip(arguments, args)}
    passed.update(kwargs)
    observed = list(result) if isinstance(result, (list, tuple)) else [result]
    for name in written:
        if name in passed:
            value = passed[name]
            observed.extend(value if isinstance(value, (list, tuple)) else [value])
    return observed


def time_calls(fn, args, kwargs, device, warmup, iters, samples):
    def once():
        fn(*args, **kwargs)

    for _ in range(warmup):
        once()
    sync(device)
    readings = []
    for _ in range(samples):
        start = time.perf_counter()
        for _ in range(iters):
            once()
        sync(device)
        readings.append((time.perf_counter() - start) * 1e3 / iters)
    return statistics.median(readings)


def parity(torch_out, tp_out):
    def as_list(value):
        return list(value) if isinstance(value, (list, tuple)) else [value]

    t_list, p_list = as_list(torch_out), as_list(tp_out)
    if len(t_list) != len(p_list):
        return False, f"{len(t_list)} outputs vs {len(p_list)}"
    for t, p in zip(t_list, p_list):
        if isinstance(t, torch.Tensor):
            t_np, p_np = host_array(t), host_array(p)
            if t_np.shape != p_np.shape:
                return False, f"shape {tuple(t_np.shape)} vs {tuple(p_np.shape)}"
            if t_np.dtype != p_np.dtype:
                return False, f"dtype {t_np.dtype} vs {p_np.dtype}"
            if t_np.dtype.kind in "iub":
                if not np.array_equal(t_np, p_np):
                    return False, "integer mismatch"
            elif not np.allclose(t_np, p_np, rtol=2e-3, atol=1e-3, equal_nan=True):
                diff = float(np.nanmax(np.abs(t_np - p_np)))
                return False, f"max|diff|={diff:.3g}"
        elif t is None or p is None:
            if t is not None or p is not None:
                return False, "one output is None"
        elif isinstance(t, (list, tuple)):
            ok, detail = parity(t, p)
            if not ok:
                return False, detail
        elif t != p:
            return False, f"value {t!r} vs {p!r}"
    return True, ""


def plan_variants(plan, plan_name=""):
    """The base plan, then single-axis retries for arguments the reference rejects.

    A synthetic argument list cannot know every operator's coupling rules, so a
    rejection is answered by changing one axis at a time instead of giving up.
    """
    yield plan

    def retype(dtype):
        return [(argname,
                 "tensor", (dtype, value[1], value[2]), kwonly)
                if kind == "tensor" and value[2] not in ("index", "half")
                else ((argname, "tensor_list", (dtype, value[1]), kwonly)
                      if kind == "tensor_list" else (argname, kind, value, kwonly))
                for argname, kind, value, kwonly in plan]

    def reshape(shape):
        return [(argname,
                 "tensor", (value[0], shape, value[2]), kwonly)
                if kind == "tensor"
                else ((argname, "tensor_list", (value[0], shape), kwonly)
                      if kind == "tensor_list" else (argname, kind, value, kwonly))
                for argname, kind, value, kwonly in plan]

    def lists(values):
        return [(argname, kind, values, kwonly)
                if kind in ("int_list", "bool_list") else (argname, kind, value, kwonly)
                for argname, kind, value, kwonly in plan]

    if "_like" not in plan_name:
        yield retype("int64")
        yield retype("bool")
        yield reshape((1, 3, 8, 8))
        yield reshape((8,))
        yield reshape((6, 8, 1))
        yield lists([0])
        yield lists([1, 1, 1, 1])


# Realistic shapes for the operators on the inference and training hot path.
# The generic walk above deliberately builds tiny operands, which says nothing
# about the cost of the work these operators do at the shapes a transformer
# feeds them.  Each entry names the operator, the operands (type, shape, fill)
# and the arguments that carry the mode; every other argument keeps the value
# the schema walk chose.
# An argument the binding does not declare at all is left out of the call.
OMIT = object()

LLM_CASES = [
    # attention
    ("sdpa fp16 1x32x2048x128", "scaled_dot_product_attention",
     {"query": ("float16", (1, 32, 2048, 128)),
      "key": ("float16", (1, 32, 2048, 128)),
      "value": ("float16", (1, 32, 2048, 128)),
      "attn_mask": None},
     {"dropout_p": 0.0, "is_causal": False}),
    ("sdpa causal fp16 1x32x2048x128", "scaled_dot_product_attention",
     {"query": ("float16", (1, 32, 2048, 128)),
      "key": ("float16", (1, 32, 2048, 128)),
      "value": ("float16", (1, 32, 2048, 128)),
      "attn_mask": None},
     {"dropout_p": 0.0, "is_causal": True}),
    ("sdpa fp32 4x16x1024x64", "scaled_dot_product_attention",
     {"query": ("float32", (4, 16, 1024, 64)),
      "key": ("float32", (4, 16, 1024, 64)),
      "value": ("float32", (4, 16, 1024, 64)),
      "attn_mask": None},
     {"dropout_p": 0.0, "is_causal": False}),
    ("sdpa mask fp16 1x32x2048x128", "scaled_dot_product_attention",
     {"query": ("float16", (1, 32, 2048, 128)),
      "key": ("float16", (1, 32, 2048, 128)),
      "value": ("float16", (1, 32, 2048, 128)),
      "attn_mask": ("bool", (2048, 2048), "tril")},
     {"dropout_p": 0.0, "is_causal": False}),
    # matrix products
    ("mm fp16 8192x4096x4096", "mm",
     {"self": ("float16", (8192, 4096)), "mat2": ("float16", (4096, 4096))}, {}),
    ("addmm fp16 8192x4096x4096", "addmm",
     {"self": ("float16", (4096,)), "mat1": ("float16", (8192, 4096)),
      "mat2": ("float16", (4096, 4096))}, {}),
    ("matmul fp16 8192x4096x4096", "matmul",
     {"self": ("float16", (8192, 4096)), "other": ("float16", (4096, 4096))}, {}),
    ("linear fp16 8192x4096x4096", "linear",
     {"input": ("float16", (8192, 4096)), "weight": ("float16", (4096, 4096)),
      "bias": ("float16", (4096,))}, {}),
    ("bmm fp16 32x1024x1024x64", "bmm",
     {"self": ("float16", (32, 1024, 64)),
      "mat2": ("float16", (32, 64, 1024))}, {}),
    ("baddbmm fp16 32x1024x1024x64", "baddbmm",
     {"self": ("float16", (32, 1024, 1024)),
      "batch1": ("float16", (32, 1024, 64)),
      "batch2": ("float16", (32, 64, 1024))}, {}),
    ("dot fp16 4096", "dot",
     {"self": ("float16", (4096,)), "tensor": ("float16", (4096,))}, {}),
    ("mv fp16 4096x4096", "mv",
     {"self": ("float16", (4096, 4096)), "vec": ("float16", (4096,))}, {}),
    ("outer fp16 4096", "outer",
     {"self": ("float16", (4096,)), "vec2": ("float16", (4096,))}, {}),
    # row-wise reductions and normalizations
    ("softmax fp16 8192x4096", "softmax",
     {"self": ("float16", (8192, 4096))}, {"dim": -1}),
    ("_softmax fp16 8192x4096", "_softmax",
     {"self": ("float16", (8192, 4096))}, {"dim": -1}),
    ("log_softmax fp16 8192x4096", "log_softmax",
     {"self": ("float16", (8192, 4096))}, {"dim": -1}),
    ("layer_norm fp16 8192x4096", "layer_norm",
     {"input": ("float16", (8192, 4096)),
      "weight": ("float16", (4096,)), "bias": ("float16", (4096,))},
     {"normalized_shape": [4096], "eps": 1e-05, "cudnn_enable": OMIT}),
    ("native_layer_norm fp16 8192x4096", "native_layer_norm",
     {"input": ("float16", (8192, 4096)),
      "weight": ("float16", (4096,)), "bias": ("float16", (4096,))},
     {"normalized_shape": [4096], "eps": 1e-05}),
    ("rms_norm fp16 8192x4096", "rms_norm",
     {"input": ("float16", (8192, 4096)), "weight": ("float16", (4096,))},
     {"normalized_shape": [4096]}),
    ("group_norm fp16 4x32x64x64", "group_norm",
     {"input": ("float16", (4, 32, 64, 64)),
      "weight": ("float16", (32,)), "bias": ("float16", (32,))},
     {"num_groups": 32, "eps": 1e-05, "cudnn_enabled": OMIT}),
    # lookup and losses
    ("embedding fp16 8192x4096", "embedding",
     {"weight": ("float16", (32000, 4096)),
      "indices": ("int64", (8192,), "index")}, {"padding_idx": -1}),
    ("embedding_dense_backward fp16 8192x4096", "embedding_dense_backward",
     {"grad_output": ("float16", (8192, 4096)),
      "indices": ("int64", (8192,), "index")},
     {"num_weights": 32000, "padding_idx": -1, "scale_grad_by_freq": False}),
    ("cross_entropy_loss fp16 4096x32000", "cross_entropy_loss",
     {"self": ("float16", (4096, 32000)),
      "target": ("int64", (4096,), "index")},
     {"weight": None, "reduction": 1, "ignore_index": -100, "label_smoothing": 0.0}),
    ("nll_loss fp16 4096x32000", "nll_loss",
     {"self": ("float16", (4096, 32000)),
      "target": ("int64", (4096,), "index")},
     {"weight": None, "reduction": 1, "ignore_index": -100}),
    ("mse_loss fp16 8192x4096", "mse_loss",
     {"self": ("float16", (8192, 4096)), "target": ("float16", (8192, 4096))},
     {"reduction": 1}),
    ("l1_loss fp16 8192x4096", "l1_loss",
     {"self": ("float16", (8192, 4096)), "target": ("float16", (8192, 4096))},
     {"reduction": 1}),
    # activations and fused forms
    ("silu fp16 8192x4096", "silu",
     {"self": ("float16", (8192, 4096))}, {}),
    ("gelu fp16 8192x4096", "gelu",
     {"self": ("float16", (8192, 4096))}, {}),
    ("add fp16 8192x4096", "add.Tensor",
     {"self": ("float16", (8192, 4096)), "other": ("float16", (8192, 4096))}, {}),
    ("mul fp16 8192x4096", "mul.Tensor",
     {"self": ("float16", (8192, 4096)), "other": ("float16", (8192, 4096))}, {}),
    # decoding
    ("argmax fp16 8192x32000", "argmax",
     {"self": ("float16", (8192, 32000))}, {"dim": -1}),
    ("topk fp16 8192x32000", "topk",
     {"self": ("float16", (8192, 32000))}, {"k": 5, "dim": -1, "largest": True,
                                           "sorted": True}),
]

LLM_BY_LABEL = {case[0]: case for case in LLM_CASES}


def llm_adjust(plan, tensors, values):
    """Replace the synthesised operands and modes with the realistic ones."""
    adjusted = []
    for argname, kind, value, kwonly in plan:
        if argname in tensors:
            spec = tensors[argname]
            if spec is None:
                adjusted.append((argname, "none", None, kwonly))
            elif kind == "tensor_list":
                adjusted.append((argname, "tensor_list", spec, kwonly))
            else:
                adjusted.append((argname, "tensor", spec, kwonly))
            continue
        if argname in values:
            given = values[argname]
            if given is OMIT:
                continue
            if given is None:
                adjusted.append((argname, "none", None, kwonly))
            else:
                adjusted.append((argname, kind, given, kwonly))
            continue
        adjusted.append((argname, kind, value, kwonly))
    return adjusted


def evaluate(family, name, device, options):
    record = {"family": family, "name": name}
    case = LLM_BY_LABEL.get(name) if options.profile == "llm" else None
    aten_name = case[1] if case else name
    op = resolve(aten_name)
    if op is None:
        record.update(status="no reference", reason="aten name has no callable entry")
        return record
    if aten_name.endswith(".out"):
        record.update(status="no reference",
                      reason="out variant, covered by its functional form")
        return record
    try:
        base_plan = build_plan(op, aten_name, trim=case is None)
        if case:
            base_plan = llm_adjust(base_plan, case[2], case[3])
    except Exception as exc:
        record.update(status="bad inputs",
                      reason=f"schema walk: {type(exc).__name__}: {exc}"[:200])
        return record
    # The argument list is proven on the host.  A device implementation of this
    # side launches faster until the other backend's kernels have run in the
    # same process, so the TP-only pass never touches them and the host result
    # doubles as the numerics reference.
    validation_device = "cpu" if options.side == "tp" else device
    reason = ""
    base = aten_name.partition(".")[0]
    variants = [base_plan] if case else plan_variants(base_plan, aten_name)
    if case:
        # The realistic profile has exactly one argument list, so it is
        # proven by the run itself rather than on the host first.
        plan = base_plan
        record["variant"] = 0
    else:
        for index, plan in enumerate(variants):
            try:
                torch_args, torch_kwargs = materialise(plan, validation_device, "torch", base)
                torch_out = op(*torch_args, **torch_kwargs)
                if validation_device != "cpu":
                    sync(device)
            except Exception as exc:
                if not reason:
                    reason = f"{type(exc).__name__}: {exc}"[:200]
                continue
            record["variant"] = index
            break
        else:
            record.update(status="bad inputs", reason=reason)
            return record
    if options.reference_only:
        record.update(status="reference ok", reason="")
        return record
    if options.side == "torch":
        try:
            t_args, t_kwargs = materialise(plan, device, "torch", base)
            ref_ms = time_calls(op, t_args, t_kwargs, device, options.warmup,
                                options.iters, options.samples)
        except Exception as exc:
            record.update(status="bad inputs", reason=f"timing: {exc}"[:200])
            return record
        record.update(status="torch measured", torch_ms=ref_ms)
        return record
    base = aten_name.partition(".")[0]
    tp_fn = getattr(tp, base, None) or getattr(tp._C, base, None)
    if options.side == "tp":
        if tp_fn is None:
            record.update(status="no reference", reason="no binding on this side")
            return record
        try:
            p_args, p_kwargs = materialise(plan, device, "tp", base)
            tp_out = tp_fn(*p_args, **p_kwargs)
            sync(device)
        except Exception as exc:
            record.update(status="tp failed", reason=f"{type(exc).__name__}: {exc}"[:200])
            return record
        # ``time_calls`` repeats the call on the same operands, so a writing
        # operator has applied itself once per repetition by the time the loop
        # ends.  The verdict is taken now, from this one call.
        verdict_out = snapshot(observed_result(op, tp_out, p_args, p_kwargs))
        stays = getattr(tp_out, "device", None)
        if device == "npu" and stays is not None and not stays.is_privateuse1():
            record.update(status="host fallback",
                          reason="result left the device; the call ran on the host")
            return record
        try:
            tp_ms = time_calls(tp_fn, p_args, p_kwargs, device, options.warmup,
                               options.iters, options.samples)
        except Exception as exc:
            record.update(status="tp failed", reason=f"timing: {exc}"[:200])
            return record
        if case:
            # The reference runs only now: kernels of the other backend slow
            # this side's launches once they have run in the same process.
            import torch_npu  # noqa: F401
            try:
                torch_args, torch_kwargs = materialise(plan, device, "torch", base)
                torch_out = op(*torch_args, **torch_kwargs)
                sync(device)
            except Exception as exc:
                record.update(status="tp measured", tp_ms=tp_ms,
                              parity=f"reference: {type(exc).__name__}: {exc}"[:150])
                return record
        ok, detail = parity(observed_result(op, torch_out, torch_args, torch_kwargs), verdict_out)
        record.update(status="tp measured", tp_ms=tp_ms,
                      parity="pass" if ok else f"fail: {detail}")
        return record
    if tp_fn is None:
        record.update(status="no reference", reason="no binding on this side")
        return record
    try:
        tp_args, tp_kwargs = materialise(plan, device, "tp", base)
        tp_out = tp_fn(*tp_args, **tp_kwargs)
        sync(device)
    except Exception as exc:
        record.update(status="tp failed", reason=f"{type(exc).__name__}: {exc}"[:200])
        return record
    stays = getattr(tp_out, "device", None)
    if device == "npu" and stays is not None and not stays.is_privateuse1():
        record.update(status="host fallback",
                      reason="result left the device; the call ran on the host")
        return record
    if case:
        torch_args, torch_kwargs = materialise(plan, device, "torch", base)
        torch_out = op(*torch_args, **torch_kwargs)
        sync(device)
    ok, detail = parity(observed_result(op, torch_out, torch_args, torch_kwargs),
                        observed_result(op, tp_out, tp_args, tp_kwargs))
    if options.validate_only:
        record.update(status="validated" if ok else "tp mismatch", reason=detail)
        return record
    t_args, t_kwargs = materialise(plan, device, "torch", base)
    p_args, p_kwargs = materialise(plan, device, "tp", base)
    try:
        ref_ms = time_calls(op, t_args, t_kwargs, device, options.warmup,
                            options.iters, options.samples)
        tp_ms = time_calls(tp_fn, p_args, p_kwargs, device, options.warmup,
                           options.iters, options.samples)
    except Exception as exc:
        record.update(status="tp failed",
                      reason=f"timing: {type(exc).__name__}: {exc}"[:200])
        return record
    record.update(status="measured" if ok else "tp mismatch", tp_ms=tp_ms,
                  torch_ms=ref_ms,
                  speedup=(ref_ms / tp_ms) if tp_ms > 0 else float("inf"),
                  parity="pass" if ok else f"fail: {detail}")
    return record


def evaluate_isolated(family, name, device, options):
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        try:
            record = evaluate(family, name, device, options)
        except Exception as exc:  # pragma: no cover - defensive
            record = {"family": family, "name": name, "status": "tp failed",
                      "reason": f"{type(exc).__name__}: {exc}"[:200]}
        try:
            os.write(write_fd, json.dumps(record).encode())
        finally:
            os._exit(0)
    os.close(write_fd)
    chunks = []
    while True:
        chunk = os.read(read_fd, 65536)
        if not chunk:
            break
        chunks.append(chunk)
    os.close(read_fd)
    _, status = os.waitpid(pid, 0)
    if not chunks:
        signal = status & 0x7F
        kind = "reference crashed" if device == "cpu" else "tp failed"
        return {"family": family, "name": name, "status": kind,
                "reason": f"process faulted (signal {signal})"}
    return json.loads(b"".join(chunks))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=os.environ.get("TP_NPU_ROOT", "."))
    parser.add_argument("--device", default="npu")
    parser.add_argument("--out", default="/tmp/opencode/perf_full")
    parser.add_argument("--iters", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", default="", help="comma separated operator names")
    parser.add_argument("--family", default="")
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--no-fork", action="store_true")
    parser.add_argument("--side", default="both", choices=("both", "tp", "torch"))
    parser.add_argument("--profile", default="aten", choices=("aten", "llm"),
                        help="operand shapes: the generic walk, or realistic ones")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trace-file", default="")
    options = parser.parse_args()

    if options.device == "npu":
        global _RUNTIME
        if options.side == "torch":
            # Only the reference library loads: a process that has run this
            # side's kernels launches the other side three times slower.
            import torch_npu  # noqa: F401
        else:
            import tensorplay_npu

            tensorplay_npu.load()
            _RUNTIME = tensorplay_npu.runtime

    table = registrations(options.root)
    if options.profile == "llm":
        table = [("LLM", case[0]) for case in LLM_CASES]
    if options.family:
        table = [row for row in table if row[0] == options.family]

    if options.only:
        wanted = {name.strip() for name in options.only.split(",") if name.strip()}
        table = [row for row in table if row[1] in wanted]
    if options.limit:
        table = table[: options.limit]

    journal_path = options.out + ".jsonl"
    done = set()
    if options.resume and os.path.exists(journal_path):
        for line in open(journal_path):
            line = line.strip()
            if line:
                done.add(json.loads(line)["name"])
    journal = open(journal_path, "a")

    rows = []
    for family, name in table:
        if name in done:
            continue
        if options.trace_file:
            with open(options.trace_file, "w") as trace:
                trace.write(name)
        if os.environ.get("TP_BENCH_TRACE"):
            print("op", name, flush=True)
        if options.no_fork:
            row = evaluate(family, name, options.device, options)
        else:
            row = evaluate_isolated(family, name, options.device, options)
        rows.append(row)
        journal.write(json.dumps(row) + "\n")
        journal.flush()

    if options.resume and os.path.exists(journal_path):
        rows = [json.loads(line) for line in open(journal_path) if line.strip()]
    journal.close()

    buckets = {}
    for row in rows:
        buckets[row["status"]] = buckets.get(row["status"], 0) + 1
    live = [row for row in rows if row["status"] == "measured"]
    clean = [row for row in live if row["parity"] == "pass"]
    geo = statistics.geometric_mean([row["speedup"] for row in live]) if live else 0.0
    wins = sum(1 for row in live if row["speedup"] > 1.0)

    print(json.dumps(buckets, indent=2, sort_keys=True))
    print(f"measured {len(live)} (parity pass {len(clean)}), ahead {wins}, "
          f"geomean {geo:.2f}x")

    os.makedirs(os.path.dirname(options.out) or ".", exist_ok=True)
    with open(options.out + ".json", "w") as fh:
        json.dump(rows, fh, indent=1)
    lines = ["# Full-coverage benchmark", "",
             f"- measured: {len(live)} (parity pass {len(clean)})",
             f"- ahead of the reference: {wins}",
             f"- geometric mean: {geo:.2f}x"]
    for status, count in sorted(buckets.items()):
        lines.append(f"- {status}: {count}")
    lines += ["", "| operator | family | status | TP ms | reference ms | ratio | parity |",
              "| --- | --- | --- | ---: | ---: | ---: | --- |"]
    for row in sorted(rows, key=lambda r: (r["status"] != "measured", r["name"])):
        if row["status"] == "measured":
            lines.append(f"| {row['name']} | {row['family']} | measured | "
                         f"{row['tp_ms']:.4f} | {row['torch_ms']:.4f} | "
                         f"{row['speedup']:.2f}x | {row['parity']} |")
        else:
            lines.append(f"| {row['name']} | {row['family']} | {row['status']} | | | | "
                         f"{row.get('reason', '').replace('|', '/')} |")
    with open(options.out + ".md", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("written", options.out + ".md / .json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
