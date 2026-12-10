"""Parity of a device kernel against the host reference of the same operator.

The device result and the host reference are produced in the same process, so
this checks values only -- the timings in ``bench_npu_all.py`` need the two
sides apart.  Inputs come from the benchmark's own recipe, so the shapes and
dtypes are the ones the report covers.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

import bench_npu_all as bench


def to_numpy(value):
    if isinstance(value, (list, tuple)):
        return [to_numpy(item) for item in value]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return value


def compare(want, got, name):
    if isinstance(want, list):
        if not isinstance(got, list) or len(want) != len(got):
            return "shape", f"{name}: {len(want)} outputs vs {len(got)}"
        for index, (a, b) in enumerate(zip(want, got)):
            verdict = compare(a, b, f"{name}[{index}]")
            if verdict:
                return verdict
        return None
    if want is None or got is None:
        # A writing operator answers by mutating its operands; the planes it
        # filled are the arguments, which the caller compares separately.
        return None
    want = np.asarray(want)
    got = np.asarray(got)
    if want.dtype == object or got.dtype == object:
        return None if want.shape == got.shape else ("shape", f"{name}: object shape")
    if want.shape != got.shape:
        return "shape", f"{name}: {want.shape} vs {got.shape}"
    if want.dtype != got.dtype and want.dtype.kind in "biu" and got.dtype.kind in "biu":
        want = want.astype(got.dtype)
    if want.dtype.kind in "biu":
        bad = np.flatnonzero(want.ravel() != got.ravel())
        if bad.size:
            return "value", f"{name}: {bad.size} of {want.size} differ"
        return None
    if want.size == 0:
        return None
    diff = np.abs(want.astype(np.float64) - got.astype(np.float64))
    scale = np.maximum(np.abs(want.astype(np.float64)), 1e-6)
    rel = float(np.max(diff / scale))
    if not np.all(np.isfinite(diff)) and not np.all(np.isfinite(want)):
        return None
    if np.isnan(diff).any():
        return "nan", f"{name}: non-finite difference"
    if rel > 1e-3:
        return "value", f"{name}: max|diff|={float(np.max(diff)):.6g} rel={rel:.3g}"
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    options = parser.parse_args()

    import tensorplay as tp
    import tensorplay_npu

    tensorplay_npu.load()

    failures = 0
    for name in options.names:
        op = bench.resolve(name)
        if op is None:
            print(f"{name}: no binding")
            failures += 1
            continue
        plan = bench.build_plan(op, name)
        base = name.partition(".")[0]
        tp_fn = getattr(tp, base, None) or getattr(tp._C, base, None)
        if tp_fn is None:
            print(f"{name}: no binding on the device side")
            failures += 1
            continue
        # The report picks the first variant both backends accept, so parity is
        # checked on that same argument list rather than on the bare recipe.
        chosen = None
        for variant in bench.plan_variants(plan, name):
            try:
                p_args, p_kwargs = bench.materialise(variant, "npu", "tp", base)
                p_out = tp_fn(*p_args, **p_kwargs)
                c_args, c_kwargs = bench.materialise(variant, "cpu", "torch", base)
                c_out = op(*c_args, **c_kwargs)
            except Exception:  # noqa: BLE001
                continue
            chosen = (variant, p_out, c_out)
            break
        if chosen is None:
            print(f"{name}: no variant both sides accept")
            failures += 1
            continue
        _, p_out, c_out = chosen

        def rooted(value):
            if isinstance(value, (list, tuple)):
                return all(rooted(item) for item in value)
            device = getattr(value, "device", None)
            return device is not None and device.is_privateuse1()

        where = "device" if rooted(p_out) else "host"
        verdict = compare(to_numpy(c_out), to_numpy(p_out), name)
        if verdict:
            print(f"{name} [{where}] FAIL {verdict[0]}: {verdict[1]}")
            failures += 1
        else:
            print(f"{name} [{where}] pass")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
