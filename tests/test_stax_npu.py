"""Stax lowering on the NPU device, against the host.

Each check compiles a small graph with the Stax backend and runs it on the
device, then recomputes the same expression on the host: the comparison is the
operator contract rather than a second device run.  The module is skipped when
Triton for Ascend is not installed, because there is no device code path to
check in that case.
"""

import os
import sys

import pytest

tp = pytest.importorskip("tensorplay")
tensorplay_npu = pytest.importorskip("tensorplay_npu")

if not os.path.isfile(
    os.path.join(tensorplay_npu.ascend_home(), "include", "acl", "acl.h")
):
    pytest.skip("CANN toolkit not installed", allow_module_level=True)

tensorplay_npu.load()
if not tp.npu.is_available():
    pytest.skip("no NPU device", allow_module_level=True)

from tensorplay_npu import _stax_npu  # noqa: E402

F = tp.nn.functional

if not _stax_npu.is_triton_npu_available():
    pytest.skip("Triton for Ascend not installed", allow_module_level=True)


def compile_graph(fn, **kwargs):
    return tp.compile(
        fn, backend="stax", fullgraph=True, strict_native=True, **kwargs
    )


def close(actual, expected, tol=1e-4, name="value"):
    assert actual.device.type == "npu", actual.device
    got = actual.cpu().to(tp.float64)
    want = expected.cpu().to(tp.float64)
    assert tuple(got.shape) == tuple(want.shape), (
        name,
        tuple(got.shape),
        tuple(want.shape),
    )
    if got.numel() == 0:
        return
    err = (got - want).abs().max().item()
    scale = want.abs().max().item()
    assert err <= tol or (scale > 0 and err / scale <= tol), (
        f"{name}: max error {err} on scale {scale} (tolerance {tol})"
    )


def run(fn, *args, tol=1e-4, dtype=None):
    compiled = compile_graph(fn)
    out = compiled(*args)
    expected = fn(*args)
    tp.npu.synchronize()
    if isinstance(out, tuple):
        for index, (value, want) in enumerate(zip(out, expected)):
            close(value, want, tol=tol, name=f"output {index}")
    else:
        close(out, expected, tol=tol)


def test_pointwise_chain():
    x = tp.randn(8, 32, device="npu")
    y = tp.randn(8, 32, device="npu")
    run(lambda a, b: (a * 2.0 + b).relu().sigmoid(), x, y)


def test_broadcast_with_device_math():
    x = tp.randn(8, 32, device="npu")
    y = tp.randn(1, 32, device="npu")
    run(lambda a, b: a + b.tanh(), x, y, tol=1e-5)


def test_reduction_sum_and_max():
    x = tp.randn(16, 64, device="npu")
    run(lambda a: a.sum(dim=1), x, tol=1e-4)
    run(lambda a: a.amax(dim=1), x, tol=1e-5)


def test_softmax_middle_dimension():
    x = tp.randn(2, 4, 8, device="npu")
    run(lambda a: a.softmax(dim=-1), x, tol=1e-5)


def test_gelu_and_log_softmax():
    x = tp.randn(8, 32, device="npu")
    run(lambda a: F.log_softmax(F.gelu(a), dim=-1), x, tol=1e-4)


def test_matmul():
    x = tp.randn(8, 16, device="npu")
    y = tp.randn(16, 32, device="npu")
    run(lambda a, b: a @ b, x, y, tol=1e-4)


def test_two_results_from_one_region():
    x = tp.randn(8, 32, device="npu")
    run(lambda a: (a.sum(dim=-1), a.amax(dim=-1)), x, tol=1e-4)


@pytest.mark.parametrize(
    "dtype,tol",
    [(tp.float16, 4e-3), (tp.bfloat16, 3e-2)],
)
def test_pointwise_low_precision(dtype, tol):
    x = tp.randn(8, 32, device="npu", dtype=dtype)
    y = tp.randn(8, 32, device="npu", dtype=dtype)
    run(lambda a, b: (a * 2.0 + b).relu(), x, y, tol=tol)


def test_pointwise_integer():
    x = tp.randint(0, 10, (8, 32), device="npu", dtype=tp.int32)
    y = tp.randint(0, 10, (8, 32), device="npu", dtype=tp.int32)
    run(lambda a, b: a + b * 2, x, y)


def test_backward_graph():
    def fn(w, x):
        return (x @ w).relu().sum()

    compiled = compile_graph(fn)
    x = tp.randn(8, 16, device="npu")
    weight = tp.randn(16, 32, device="npu")
    weight.requires_grad_(True)
    reference = weight.detach().clone()
    reference.requires_grad_(True)

    loss = compiled(weight, x)
    loss.backward()
    expected = fn(reference, x)
    expected.backward()
    tp.npu.synchronize()
    close(loss, expected, tol=1e-5, name="loss")
    close(weight.grad, reference.grad, tol=1e-5, name="grad")


def test_strided_input():
    base = tp.randn(16, 64, device="npu")
    x = base.transpose(0, 1)
    run(lambda a: a.sin(), x, tol=1e-6)


def test_dynamic_shapes_share_one_region():
    compiled = compile_graph(lambda x: (x * 2 + 1).relu(), dynamic_shapes=True)
    for shape in ((4, 8), (16, 32), (7, 13)):
        x = tp.randn(*shape, device="npu")
        out = compiled(x)
        tp.npu.synchronize()
        close(out, (x * 2 + 1).relu(), tol=1e-6, name=f"shape {shape}")


def test_compiles_without_another_tensor_stack():
    if "torch" in sys.modules:
        pytest.skip("another tensor stack is already loaded in this process")
    x = tp.randn(4, 8, device="npu")
    compiled = compile_graph(lambda a: a.cos())
    out = compiled(x)
    tp.npu.synchronize()
    close(out, x.cos(), tol=1e-6)
    assert "torch" not in sys.modules