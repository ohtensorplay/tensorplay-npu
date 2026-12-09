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
                  "momentum": 0.1, "threshold": 0.5, "min": -1.0, "max": 1.0, "p": 1.0,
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
    if base.endswith("1d") or base.endswith("1d_backward"):
        return 1
    if base.endswith("3d") or base.endswith("3d_backward"):
        return 3
    return 2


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
    if base.startswith(("conv", "_conv")):
        plan.update(input=data, weight=kernel, bias=channel)
    elif base.startswith(("max_pool", "avg_pool", "adaptive_", "upsample",
                          "grid_sampler", "fractional_max_pool")):
        plan.update(input=data, self=data, grid=(1, 8, 8, 2))
        if base.startswith("upsample"):
            plan["input"] = data
            plan["self"] = data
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
    elif base.startswith(("prelu", "_prelu")):
        plan.update(self=(2, 4, 5, 5), input=(2, 4, 5, 5), weight=(4,),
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


def build_plan(op, name):
    """One argument list: (argument name, kind, value, keyword-only)."""
    schema = op._schema
    base = name.partition(".")[0]
    tensor_plan = shape_plan(base)
    args = []
    for arg in schema.arguments:
        atype = str(arg.type)
        kwonly = bool(getattr(arg, "kwarg_only", False))
        bare = re.sub(r"\([^)]*\)", "", atype).replace("?", "")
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
                if base.startswith("logical_"):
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
    return args


def _fill(spec):
    if len(spec) == 2:
        dtype, shape = spec
        fill = "randn"
    else:
        dtype, shape, fill = spec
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
    if dtype == "bool":
        # A boolean operand is built as one: the operators that read flags
        # take the flag type, not a numeric stand-in.
        arr = np.zeros(shape, dtype=np.bool_)
        arr.reshape(-1)[::2] = True
        return arr
    return np.random.default_rng(0).standard_normal(shape).astype(dtype)


def materialise(plan, device, side):
    positional, keyword = [], {}
    for argname, kind, value, kwonly in plan:
        if kind == "tensor":
            arr = _fill(value)
            if side == "tp":
                item = tp.tensor(arr)
                item = item if device == "cpu" else item.to("npu")
            else:
                item = torch.from_numpy(np.ascontiguousarray(arr))
                item = item if device == "cpu" else item.npu()
        elif kind == "tensor_list":
            item = []
            for _ in range(3):
                arr = _fill(value)
                if side == "tp":
                    entry = tp.tensor(arr)
                    item.append(entry if device == "cpu" else entry.to("npu"))
                else:
                    entry = torch.from_numpy(np.ascontiguousarray(arr))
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
            if t.layout != torch.strided:
                # A sparse result has no plain buffer; compare its dense form.
                t = t.to_dense()
                if hasattr(p, "to_dense"):
                    p = p.to_dense()
            t_np = t.detach().cpu().numpy()
            p_np = np.asarray(p.cpu().numpy() if hasattr(p, "cpu") else p)
            if t_np.shape != p_np.shape:
                return False, f"shape {tuple(t_np.shape)} vs {tuple(p_np.shape)}"
            if t_np.dtype.kind in "iub":
                if not np.array_equal(t_np, p_np):
                    return False, "integer mismatch"
            elif not np.allclose(t_np, p_np, rtol=2e-3, atol=1e-3, equal_nan=True):
                diff = float(np.nanmax(np.abs(t_np.astype(np.float64) -
                                            p_np.astype(np.float64))))
                return False, f"max|diff|={diff:.3g}"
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


def evaluate(family, name, device, options):
    record = {"family": family, "name": name}
    op = resolve(name)
    if op is None:
        record.update(status="no reference", reason="aten name has no callable entry")
        return record
    if name.endswith(".out"):
        record.update(status="no reference",
                      reason="out variant, covered by its functional form")
        return record
    try:
        base_plan = build_plan(op, name)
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
    for index, plan in enumerate(plan_variants(base_plan, name)):
        try:
            torch_args, torch_kwargs = materialise(plan, validation_device, "torch")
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
            t_args, t_kwargs = materialise(plan, device, "torch")
            ref_ms = time_calls(op, t_args, t_kwargs, device, options.warmup,
                                options.iters, options.samples)
        except Exception as exc:
            record.update(status="bad inputs", reason=f"timing: {exc}"[:200])
            return record
        record.update(status="torch measured", torch_ms=ref_ms)
        return record
    base = name.partition(".")[0]
    tp_fn = getattr(tp, base, None) or getattr(tp._C, base, None)
    if options.side == "tp":
        if tp_fn is None:
            record.update(status="no reference", reason="no binding on this side")
            return record
        try:
            p_args, p_kwargs = materialise(plan, device, "tp")
            tp_out = tp_fn(*p_args, **p_kwargs)
            sync(device)
        except Exception as exc:
            record.update(status="tp failed", reason=f"{type(exc).__name__}: {exc}"[:200])
            return record
        stays = getattr(tp_out, "device", None)
        if device == "npu" and stays is not None and not stays.is_privateuse1():
            record.update(status="host fallback",
                          reason="result left the device; the call ran on the host")
            return record
        ok, detail = parity(torch_out, tp_out)
        try:
            tp_ms = time_calls(tp_fn, p_args, p_kwargs, device, options.warmup,
                               options.iters, options.samples)
        except Exception as exc:
            record.update(status="tp failed", reason=f"timing: {exc}"[:200])
            return record
        record.update(status="tp measured", tp_ms=tp_ms,
                      parity="pass" if ok else f"fail: {detail}")
        return record
    if tp_fn is None:
        record.update(status="no reference", reason="no binding on this side")
        return record
    try:
        tp_args, tp_kwargs = materialise(plan, device, "tp")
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
    ok, detail = parity(torch_out, tp_out)
    if options.validate_only:
        record.update(status="validated" if ok else "tp mismatch", reason=detail)
        return record
    t_args, t_kwargs = materialise(plan, device, "torch")
    p_args, p_kwargs = materialise(plan, device, "tp")
    try:
        torch_out = op(*t_args, **t_kwargs)
        tp_out = tp_fn(*p_args, **p_kwargs)
        sync(device)
        ref_ms = time_calls(op, t_args, t_kwargs, device, options.warmup,
                            options.iters, options.samples)
        tp_ms = time_calls(tp_fn, p_args, p_kwargs, device, options.warmup,
                           options.iters, options.samples)
    except Exception as exc:
        record.update(status="tp failed",
                      reason=f"timing: {type(exc).__name__}: {exc}"[:200])
        return record
    ok, detail = parity(torch_out, tp_out)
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
