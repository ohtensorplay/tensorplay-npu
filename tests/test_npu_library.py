"""Python-level custom operators for the NPU backend."""

from __future__ import annotations

import pytest

try:
    import tensorplay as tp
except Exception:  # noqa: BLE001 - a checkout without the runtime built
    pytest.skip("tensorplay runtime not importable", allow_module_level=True)

from tensorplay_npu import library


def _npu_device_available() -> bool:
    """Whether a tensor can actually be placed on the NPU right now."""
    if not hasattr(tp, "npu"):
        return False
    try:
        if not tp.npu.is_available():
            return False
        tp.ones(1, device="npu")
        return True
    except Exception:  # noqa: BLE001 - no backend, no driver or no toolkit
        return False


requires_npu = pytest.mark.skipif(
    not _npu_device_available(), reason="no NPU device")


def test_device_spellings_and_normalisation():
    assert library.is_npu_device("npu")
    assert library.is_npu_device("npu:1")
    assert library.is_npu_device("PrivateUse1")
    assert not library.is_npu_device("cpu")
    assert library.normalize_device_types("npu") == "PrivateUse1"
    assert library.normalize_device_types("privateuseone") == "PrivateUse1"
    assert library.normalize_device_types("cpu") == "cpu"
    assert library.normalize_device_types(["npu", "cpu"]) == ["PrivateUse1", "cpu"]


@requires_npu
def test_kernel_defaults_to_the_npu_slot():
    @library.custom_op("tpnpu_test::plus_one", mutates_args=())
    def plus_one(x: tp.Tensor) -> tp.Tensor:
        return x + 1

    seen = []

    @library.register_kernel(plus_one)
    def _npu(x):
        seen.append(x.device.type)
        return x + 10

    assert float(plus_one(tp.ones(1, device="npu")).sum().item()) == 11.0
    assert seen == ["npu"]


@requires_npu
def test_npu_op_is_device_only():
    @library.npu_op("tpnpu_test::npu_only", mutates_args=())
    def npu_only(x: tp.Tensor) -> tp.Tensor:
        return x + 1

    assert float(npu_only(tp.ones(2, device="npu")).sum().item()) == 4.0
    with pytest.raises(NotImplementedError):
        npu_only(tp.ones(2))
