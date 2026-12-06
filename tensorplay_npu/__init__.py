"""Huawei Ascend NPU device backend for TensorPlay.

The backend fills TensorPlay's out-of-tree device slot: memory comes from
the Ascend runtime through a caching allocator, kernels run as Ascend
operator calls, and every operator without an NPU kernel runs on the host
through the generic fallback.  The device is named ``"npu"``::

    import tensorplay as tp
    import tensorplay_npu  # or let the tensorplay.backends entry point load it

    x = tp.randn(64, 64, device="npu")
    y = (x @ x).relu().sum()

The native part is compiled against the installed CANN toolkit the first
time it is loaded (``$ASCEND_TOOLKIT_HOME``, default
``/usr/local/Ascend/cann-8.5.0``) and cached under
``~/.cache/tensorplay_extensions``.

New operators are built, not loaded by hand: :mod:`tensorplay_npu.utils.cpp_extension`
compiles host C++ and AscendC ``.asc`` sources with ``bisheng``, while
:func:`load_custom_ops` registers a pre-built CANN custom-op package.
"""

from __future__ import annotations

import ctypes
import os
import threading

from . import _build as _builder
from . import utils
from .utils import AscendExtension, BuildExtension, resolve_symbol

__all__ = [
    "AscendExtension",
    "BuildExtension",
    "ascend_home",
    "is_loaded",
    "library",
    "load",
    "load_custom_ops",
    "resolve_symbol",
    "utils",
]

_HERE = os.path.dirname(os.path.abspath(__file__))
_LOCK = threading.RLock()
_LIB: ctypes.CDLL | None = None


def ascend_home() -> str:
    """Root of the CANN toolkit the backend builds against."""
    return _builder.ascend_home()


def is_loaded() -> bool:
    return _LIB is not None


def _library() -> ctypes.CDLL:
    if _LIB is None:
        raise RuntimeError("the NPU backend is not loaded; call tensorplay_npu.load()")
    return _LIB


def _build(verbose: bool) -> ctypes.CDLL:
    return _builder.build(verbose=verbose)


def _tensor_record_stream(self, stream) -> None:
    """Marks the tensor's storage as in use on ``stream``.

    The caching allocator reuses a freed block for allocations running on the
    stream the block was allocated on.  When a tensor is handed to work on
    another stream, mark it first so the allocator defers reuse of the block
    until that stream's recorded work has drained.
    """
    from . import runtime

    runtime.record_stream(self, stream)


def load(verbose: bool = False) -> None:
    """Build (once) and load the native backend, then name the device."""
    global _LIB
    with _LOCK:
        if _LIB is not None:
            return
        import tensorplay as tp

        lib = _build(verbose)
        lib.tp_npu_init.restype = ctypes.c_int
        if lib.tp_npu_init() != 0:
            raise RuntimeError("registering the NPU host fallbacks failed")
        lib.tp_npu_device_count.restype = ctypes.c_int
        lib.tp_npu_memory_stats.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
        lib.tp_npu_memory_stat_count.restype = ctypes.c_int
        lib.tp_npu_reset_peak_memory_stats.argtypes = [ctypes.c_int]
        lib.tp_npu_reset_accumulated_memory_stats.argtypes = [ctypes.c_int]
        lib.tp_npu_empty_pinned_cache.restype = None
        lib.tp_npu_record_stream.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.tp_npu_is_pinned_ptr.argtypes = [ctypes.c_void_p]
        lib.tp_npu_is_pinned_ptr.restype = ctypes.c_int
        lib.tp_npu_current_stream.argtypes = [ctypes.c_int]
        lib.tp_npu_current_stream.restype = ctypes.c_uint64
        lib.tp_npu_default_stream.argtypes = [ctypes.c_int]
        lib.tp_npu_default_stream.restype = ctypes.c_uint64
        lib.tp_npu_stream_create.argtypes = [ctypes.c_int]
        lib.tp_npu_stream_create.restype = ctypes.c_uint64
        lib.tp_npu_stream_destroy.argtypes = [ctypes.c_uint64, ctypes.c_int]
        lib.tp_npu_set_current_stream.argtypes = [ctypes.c_int, ctypes.c_uint64]
        lib.tp_npu_stream_synchronize.argtypes = [ctypes.c_uint64, ctypes.c_int]
        lib.tp_npu_stream_query.argtypes = [ctypes.c_uint64, ctypes.c_int]
        lib.tp_npu_stream_query.restype = ctypes.c_int
        lib.tp_npu_stream_wait_event.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int
        ]
        lib.tp_npu_device_name.restype = ctypes.c_char_p
        lib.tp_npu_event_create.argtypes = [ctypes.c_int]
        lib.tp_npu_event_create.restype = ctypes.c_uint64
        lib.tp_npu_event_record.argtypes = [ctypes.c_uint64, ctypes.c_int]
        lib.tp_npu_event_record_on_stream.argtypes = [
            ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64
        ]
        lib.tp_npu_event_synchronize.argtypes = [ctypes.c_uint64]
        lib.tp_npu_event_query.argtypes = [ctypes.c_uint64]
        lib.tp_npu_event_query.restype = ctypes.c_int
        lib.tp_npu_event_elapsed_ms.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        lib.tp_npu_event_elapsed_ms.restype = ctypes.c_double
        lib.tp_npu_event_destroy.argtypes = [ctypes.c_uint64]
        _LIB = lib

        tp.utils.rename_privateuse1_backend("npu")
        tp.utils.generate_methods_for_privateuse1_backend()
        from . import runtime

        tp._register_device_module("npu", runtime)
        if not hasattr(tp.Tensor, "record_stream"):
            tp.Tensor.record_stream = _tensor_record_stream

        custom = os.environ.get("TENSORPLAY_NPU_CUSTOM_OPS")
        if custom:
            load_custom_ops(
                *(path for path in custom.split(":") if path), verbose=verbose
            )

        # The compiler writes Triton programs for this device when the Ascend
        # build of Triton is installed; without it the device keeps the graph
        # executor and this registration is skipped.
        from . import _stax_npu

        _stax_npu.register_stax_npu_backend()


def _autoload() -> None:
    """``tensorplay.backends`` entry point: load when the toolkit is present."""
    if os.path.isfile(os.path.join(ascend_home(), "include", "acl", "acl.h")):
        load()


def _resolve_custom_path(spec: str) -> str:
    """Absolute path for a custom-op library, searching vendor install dirs."""
    if os.path.sep in spec or spec.startswith("."):
        path = os.path.abspath(spec)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"custom operator library not found: {spec}")
        return path
    search = [
        *_builder.custom_op_dirs(),
        os.path.join(ascend_home(), "lib64"),
        os.path.join(ascend_home(), "lib"),
    ]
    for directory in search:
        candidate = os.path.join(directory, spec)
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        f"custom operator library {spec!r} not found; searched "
        + ", ".join(search)
    )


def load_custom_ops(*paths: str, verbose: bool = False) -> list[str]:
    """Register Ascend C custom operator libraries, making their aclnn entry
    points reachable like the toolkit operators.

    Each path is a shared library built with the CANN custom-op project
    (``libcust_ops.so`` style); a bare name is searched in the toolkit and in
    ``opp/vendors/*/op_api/lib``, where the custom-op project installs it.
    After loading, call the op through ``tensorplay``'s dispatch or a kernel
    wrapper that names ``aclnn<Op>``.
    """
    if not paths:
        raise ValueError("load_custom_ops() needs at least one library path")
    lib = _library()
    entry = getattr(lib, "tp_npu_load_custom_ops", None)
    if entry is None:  # a backend built before custom-op support
        raise RuntimeError("the loaded NPU backend does not support custom operators")
    resolved = [_resolve_custom_path(path) for path in paths]
    if verbose:
        for path in resolved:
            print(f"loading custom operators from {path}")
    entry.argtypes = [ctypes.c_char_p]
    entry.restype = ctypes.c_int
    if entry(":".join(resolved)) != 0:
        raise RuntimeError(
            f"loading the custom operator libraries failed: {', '.join(resolved)}"
        )
    return resolved


def __getattr__(name: str):
    # Keep ``import tensorplay_npu`` cheap: the custom-op helpers import
    # ``tensorplay.library`` only when the caller reaches for them.
    if name == "library":
        import importlib

        module = importlib.import_module(f"{__name__}.library")
        globals()["library"] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
