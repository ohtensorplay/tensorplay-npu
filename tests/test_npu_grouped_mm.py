"""Tests for the grouped matrix product and the principal square root.

Needs an NPU and the toolkit.
"""

import os

import pytest

tp = pytest.importorskip("tensorplay")
tensorplay_npu = pytest.importorskip("tensorplay_npu")

if not os.path.isfile(os.path.join(tensorplay_npu.ascend_home(), "include", "acl", "acl.h")):
    pytest.skip("CANN toolkit not installed", allow_module_level=True)
tensorplay_npu.load()
if not tp.npu.is_available():
    pytest.skip("no NPU device", allow_module_level=True)


def close(actual, expected, tol=1e-4, name="value"):
    assert actual.device.type == "npu", actual.device
    got = actual.cpu().to(tp.float64)
    want = expected.cpu().to(tp.float64)
    assert tuple(got.shape) == tuple(want.shape), (name, tuple(got.shape), tuple(want.shape))
    if got.numel() == 0:
        return
    err = (got - want).abs().max().item()
    scale = want.abs().max().item()
    assert err <= tol or (scale > 0 and err / scale <= tol), (
        f"{name}: max error {err} on scale {scale} (tolerance {tol})")


def rand(*shape, seed=0):
    tp.manual_seed(seed)
    return tp.randn(*shape).to(tp.float32)


@pytest.mark.parametrize("offs_dtype", [tp.int32, tp.int64])
def test_grouped_mm(offs_dtype):
    rows, groups, k, n = 7, 3, 4, 5
    a = rand(rows, k, seed=1)
    b = rand(groups, k, n, seed=2)
    offs = tp.tensor([3, 3, rows], dtype=offs_dtype)
    got = tp.grouped_mm(a.to("npu"), b.to("npu"), offs.to("npu"))
    try:
        want = tp.grouped_mm(a, b, offs)
    except NotImplementedError:
        want = tp.zeros((rows, n), dtype=tp.float32)
        start = 0
        for g, end in enumerate(offs.tolist()):
            end = int(end)
            if end > start:
                want[start:end] = a[start:end] @ b[g]
            start = end
    close(got, want, 1e-4, f"grouped_mm offs={offs_dtype}")


@pytest.mark.parametrize("batch", [0, 3])
def test_linalg_matrix_sqrth(batch):
    tp.manual_seed(3)
    d = 5
    b = tp.randn(batch, d, d) if batch else tp.randn(d, d)
    a = b @ b.transpose(-2, -1) + tp.eye(d).to(tp.float32) * 2.0
    got = tp.linalg_matrix_sqrth(a.to("npu"))
    want = tp.linalg_matrix_sqrth(a)
    close(got, want, 1e-3, f"linalg_matrix_sqrth batch={batch}")
