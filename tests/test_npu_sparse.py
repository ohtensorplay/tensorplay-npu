"""Tests for the sparse operator family.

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


def close_sparse(actual, expected, tol=1e-4, name="value"):
    assert actual.is_sparse, name
    close(actual.to_dense(), expected.to_dense(), tol, name)


def seeded(shape, seed=0, holes=0):
    """A dense tensor with ``holes`` zeroed so it converts to a sparse tensor."""
    tp.manual_seed(seed)
    x = tp.randn(*shape).to(tp.float32) * 0.3
    if holes:
        x = x * (tp.rand(*shape) > 0.4).to(tp.float32)
    return x


def coo_from_dense(x, device):
    return tp.to_sparse(x.to(device))


def test_to_sparse_round_trip():
    dense = seeded((6, 5), seed=1, holes=8)
    sparse = coo_from_dense(dense, "npu")
    assert sparse.is_sparse
    plain = coo_from_dense(dense, "cpu")
    assert tp._nnz(sparse) == tp._nnz(plain)
    close(tp.to_dense(sparse), plain.to_dense(), 0.0, "to_sparse/to_dense")


def test_coalesce_folds_duplicates():
    indices = tp.tensor([[0, 0, 1, 1], [0, 0, 1, 2]], dtype=tp.int64)
    values = tp.tensor([1.0, 2.0, 3.0, 4.0], dtype=tp.float32)
    dense = tp.zeros((2, 3), dtype=tp.float32)
    dense[0, 0] = 3.0
    dense[1, 1] = 3.0
    dense[1, 2] = 4.0

    def call(device):
        sp = tp.sparse_coo_tensor(indices.to(device), values.to(device), (2, 3))
        out = sp.coalesce()
        assert out.is_coalesced
        return out

    got = call("npu")
    want = call("cpu")
    assert tp._nnz(got) == 3 and tp._nnz(want) == 3
    close(tp.to_dense(got), dense, 1e-6, "coalesce")


def test_to_sparse_csr_and_back():
    dense = seeded((5, 4), seed=2, holes=6)

    def call(device):
        x = dense.to(device)
        return tp.to_dense(tp.to_sparse_csr(x)), tp.to_dense(tp.to_sparse(tp.to_sparse_csr(x)))

    got_csr, got_coo = call("npu")
    want_csr, want_coo = call("cpu")
    close(got_csr, want_csr, 0.0, "to_sparse_csr")
    close(got_coo, want_coo, 0.0, "to_sparse(csr)")


def test_to_sparse_csc():
    dense = seeded((4, 5), seed=3, holes=5)

    def call(device):
        x = dense.to(device)
        return tp.to_dense(tp.to_sparse_csc(x))

    close(call("npu"), call("cpu"), 0.0, "to_sparse_csc")


@pytest.mark.parametrize("name,block", [("to_sparse_bsr", (2, 2)), ("to_sparse_bsc", (2, 2))])
def test_to_sparse_blocked(name, block):
    dense = seeded((4, 4), seed=4, holes=4)

    def call(device):
        x = dense.to(device)
        return tp.to_dense(getattr(tp, name)(x, block))

    close(call("npu"), call("cpu"), 0.0, name)


def test_sparse_mm():
    dense = seeded((5, 3), seed=5)
    left = seeded((4, 5), seed=6, holes=5)

    def call(device):
        sp = coo_from_dense(left, device)
        return tp.sparse_mm(sp, dense.to(device))

    close(call("npu"), call("cpu"), 1e-4, "sparse_mm")


def test_sparse_sum():
    dense = seeded((4, 5), seed=7, holes=7)

    def call(device):
        sp = coo_from_dense(dense, device)
        return tp.sparse_sum(sp), tp.sparse_sum(sp, dim=[0]), tp.sparse_sum(sp, dim=[1])

    got = call("npu")
    want = call("cpu")
    close(got[0], want[0], 1e-5, "sparse_sum")
    close_sparse(got[1], want[1], 1e-5, "sparse_sum dim 0")
    close_sparse(got[2], want[2], 1e-5, "sparse_sum dim 1")


def test_sparse_add_and_mul():
    a = seeded((4, 4), seed=8, holes=6)
    b = seeded((4, 4), seed=9, holes=6)

    def call(device):
        left = coo_from_dense(a, device)
        right = coo_from_dense(b, device)
        return tp.sparse_add(left, right), tp.sparse_mul(left, right)

    got = call("npu")
    want = call("cpu")
    close_sparse(got[0], want[0], 1e-6, "sparse_add")
    close_sparse(got[1], want[1], 1e-6, "sparse_mul")


def test_sampled_addmm():
    pattern = seeded((4, 4), seed=10, holes=4)
    pattern = (pattern != 0).to(tp.float32)
    mat1 = seeded((4, 3), seed=11)
    mat2 = seeded((3, 4), seed=12)

    def call(device):
        sp = tp.to_sparse_csr(pattern.to(device))
        return tp.sparse_sampled_addmm(sp, mat1.to(device), mat2.to(device))

    got = call("npu")
    want = call("cpu")
    close(tp.to_dense(got), tp.to_dense(want), 1e-4, "sampled_addmm")


def test_sparse_mask():
    dense = seeded((4, 5), seed=13)
    mask = seeded((4, 5), seed=14, holes=8)

    def call(device):
        return dense.to(device).sparse_mask(mask=coo_from_dense(mask, device))

    got = call("npu")
    want = call("cpu")
    close(tp.to_dense(got), tp.to_dense(want), 0.0, "sparse_mask")


def test_spdiags():
    diagonals = seeded((3, 5), seed=15)
    offsets = tp.tensor([-1, 0, 1], dtype=tp.int64)

    def call(device):
        return tp.to_dense(tp.spdiags(diagonals.to(device), offsets.to(device), (5, 5)))

    close(call("npu"), call("cpu"), 1e-6, "spdiags")


def test_sparse_sum_backward():
    dense = seeded((4, 5), seed=16, holes=7)
    grad = seeded((4, 5), seed=17)

    def call(device):
        sp = coo_from_dense(dense, device)
        out = tp.sparse_sum(sp)
        return tp.autograd.grad(out, sp, grad.to(device))[0]

    got = call("npu")
    want = call("cpu")
    close_sparse(got, want, 1e-5, "sparse_sum backward")
