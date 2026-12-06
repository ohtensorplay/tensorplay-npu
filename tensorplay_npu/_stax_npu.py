"""Triton-on-Ascend registration for the Stax compiler backend.

The compiler writes pointwise, reduction and normalization work as Triton
programs.  Which device it writes them for is read from the values it is
handed, and everything device-specific -- the stream a launch goes to, how a
device is made current, what a kernel is compiled for -- is asked of the
registrations below rather than assumed to be a CUDA device.

This module plugs the Ascend device into those extension points when the
backend is loaded:

* :class:`NpuInterface` answers the device questions for ``"npu"``.
* :class:`NpuDeviceOpOverrides` spells the guard, stream and synchronize calls
  a generated wrapper uses.
* ``"npu"`` is named as a kernel-running device so scheduling and codegen take
  the Triton path, and its scheduling/wrapper are registered.

The Triton Ascend runtime is built on the device partition of another stack:
it allocates workspace, workspace locks and launch tasks through that stack's
allocator and command queue.  This backend has its own allocator and stream,
so a small runtime strategy replaces those hooks with direct runtime calls
and the compiler's helper library is built without that stack's headers.  The
kernels themselves, their launch protocol and the stream they run on are
unchanged.

Everything here is optional: a host without the Triton Ascend backend keeps
the graph executor and never imports this module's dependencies.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sysconfig
import tempfile
import threading
import types
from typing import Any

_INIT_LOCK = threading.Lock()
_REGISTERED = False

_STRATEGY = "tensorplay"


def _ascend_triton_backend() -> Any:
    """The Ascend backend Triton was installed with, or ``None``.

    Triton's backend registry names it ``ascend`` while the target it compiles
    for reports ``npu``.  Only the registry entry is inspected here: asking the
    driver for its current target would load the runtime helper library, which
    a host without a usable device does not need to pay for.
    """

    try:
        import triton
        import triton.backends
    except Exception:
        return None
    return getattr(triton.backends, "backends", {}).get("ascend")


def _target_arch() -> str:
    """Architecture string the Ascend compiler is asked to build for.

    The vendor reports the SoC name, and the compiler accepts that same string
    as its architecture, so the device is asked rather than a number guessed
    from it.  An explicit ``TRITON_ASCEND_ARCH`` wins, as it does for the
    compiler's own driver.
    """

    import tensorplay as tp

    requested = os.environ.get("TRITON_ASCEND_ARCH", "").strip()
    if requested:
        return requested
    try:
        return tp.npu.get_device_name()
    except Exception:
        return ""


def _standalone_npu_utils_source() -> str:
    """Source of the compiler's helper library, without the other stack.

    The vendor helper is a Python extension that registers and loads a kernel
    binary through the runtime, and it conditionally compiles in a few
    allocation hooks for the stack it is usually paired with.  Those hooks are
    replaced here by the same operations on this backend's own runtime: a
    device buffer per size, reused across launches, and a launch that runs the
    already-built command instead of enqueueing it on another stack's queue.
    """

    from triton.backends.ascend import driver as ascend_driver

    vendor_source = os.path.join(os.path.dirname(ascend_driver.__file__), "npu_utils.cpp")
    with open(vendor_source, "r", encoding="utf-8") as handle:
        source = handle.read()

    companion = r"""

#include <acl/acl.h>
#include <functional>
#include <mutex>
#include <unordered_map>

namespace {

std::mutex g_buffer_lock;
std::unordered_map<uint64_t, void*> g_workspaces;
std::unordered_map<uint64_t, void*> g_sync_locks;

void* device_buffer(std::unordered_map<uint64_t, void*>& pool, uint64_t size) {
  std::lock_guard<std::mutex> guard(g_buffer_lock);
  auto found = pool.find(size);
  if (found != pool.end()) return found->second;
  void* buffer = nullptr;
  if (aclrtMalloc(&buffer, size, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
    return nullptr;
  }
  pool.emplace(size, buffer);
  return buffer;
}

}  // namespace

extern "C" void* triton_allocate_workspace_legacy(uint64_t size) {
  return device_buffer(g_workspaces, size);
}

extern "C" void* triton_allocate_sync_block_lock(uint64_t size, void* stream,
                                                 void** handle) {
  if (handle == nullptr) return nullptr;
  void* buffer = device_buffer(g_sync_locks, size);
  *handle = buffer;
  return buffer;
}

extern "C" void triton_release_retained_tensor(void* handle) {
  // Buffers are pooled and reused; the runtime waits for the stream after
  // every launch, so a buffer is free once the launch that used it returns.
  (void)handle;
}

extern "C" void triton_async_launch(void* func_obj, const char* name) {
  (void)name;
  (*static_cast<std::function<rtError_t()>*>(func_obj))();
}
"""

    return source + companion


def _standalone_npu_utils_path() -> str:
    """Build (once) and return the helper library for this interpreter."""

    from triton.backends.ascend.utils import _build_npu_ext

    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    source = _standalone_npu_utils_source()
    key = hashlib.sha256(
        f"{source}\0{suffix}\0{_STRATEGY}".encode("utf-8")
    ).hexdigest()[:24]
    cache_dir = os.environ.get("TP_NPU_TRITON_CACHE") or os.path.join(
        os.path.expanduser("~"), ".cache", "tensorplay_npu", "triton_ascend"
    )
    target = os.path.join(cache_dir, f"npu_utils_{key}{suffix}")
    if os.path.isfile(target):
        return target

    os.makedirs(cache_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir) as staging:
        source_path = os.path.join(staging, "npu_utils.cpp")
        with open(source_path, "w", encoding="utf-8") as handle:
            handle.write(source)
        built = _build_npu_ext("npu_utils", source_path)
        # Two processes may build the same library at once; the rename makes
        # whichever finishes last identical to the first.
        shutil.move(built, target)
    return target


def _install_runtime_strategy() -> None:
    """Answer the compiler runtime's allocation and device questions."""

    import numpy as np
    import tensorplay as tp

    from triton.backends.ascend import utils as ascend_utils
    from triton.backends.ascend.backend_register import backend_strategy_registry

    register = backend_strategy_registry.register

    @register(_STRATEGY, "cxx_abi")
    def _cxx_abi() -> int:
        # The helper libraries are compiled by this backend with the host
        # compiler's default ABI, which is the one to link the launch stub
        # against as well.
        return 1

    @register(_STRATEGY, "version_hash")
    def _version_hash() -> list[str]:
        import tensorplay.version

        return [
            "tensorplay",
            str(getattr(tensorplay.version, "git_version", "") or ""),
        ]

    @register(_STRATEGY, "type_convert")
    def _type_convert() -> dict[Any, Any]:
        return {
            tp.float32: np.float32,
            tp.float64: np.float64,
            tp.float16: np.float16,
            tp.int8: np.int8,
            tp.uint8: np.uint8,
            tp.int16: np.int16,
            tp.int32: np.int32,
            tp.int64: np.int64,
            tp.bool: np.bool_,
            tp.complex64: np.complex64,
            tp.complex128: np.complex128,
        }

    @register(_STRATEGY, "get_device_interface")
    def _device_interface() -> Any:
        return tp.npu

    @register(_STRATEGY, "get_empty_tensor")
    def _empty_tensor(size: int) -> Any:
        return tp.empty(size, dtype=tp.int32, device="npu")

    @register(_STRATEGY, "get_tensor_params_shape")
    def _tensor_params_shape(*args: Any) -> list[list[int]]:
        return [
            [int(extent) for extent in value.shape]
            for value in args
            if isinstance(value, tp.Tensor)
        ]

    @register(_STRATEGY, "get_current_device")
    def _current_device() -> int:
        return int(tp.npu.current_device())

    @register(_STRATEGY, "set_current_device")
    def _set_current_device(device_id: int) -> None:
        tp.npu.set_device(int(device_id))

    @register(_STRATEGY, "get_current_stream")
    def _current_stream(device: Any = None) -> int:
        return int(tp.npu.current_stream(device))

    @register(_STRATEGY, "get_cc_cmd")
    def _cc_cmd() -> list[str]:
        return ["-D_GLIBCXX_USE_CXX11_ABI=1", "-ldl"]

    @register(_STRATEGY, "get_cc_cmd_npu_utils")
    def _cc_cmd_npu_utils() -> list[str]:
        return ["-D_GLIBCXX_USE_CXX11_ABI=1"]

    @register(_STRATEGY, "header_file")
    def _header_file(enable_taskqueue: bool) -> str:
        return "#include <dlfcn.h>\n#include <functional>"

    @register(_STRATEGY, "pre_launch")
    def _pre_launch(first_call: bool) -> str:
        return ""

    @register(_STRATEGY, "allocate_memory")
    def _allocate_memory(size: str, stream: str) -> str:
        return (
            "init_npu_utils();\n"
            "if (!g_allocate_workspace_legacy) {\n"
            '  fprintf(stderr, "Error: triton_allocate_workspace_legacy is unavailable\\n");\n'
            "  workspace_addr_ptr = nullptr;\n"
            "} else {\n"
            f"  workspace_addr_ptr = g_allocate_workspace_legacy({size});\n"
            "}"
        )

    @register(_STRATEGY, "allocate_sync_block_lock")
    def _allocate_sync_block_lock(size: str, stream: str) -> str:
        return (
            "init_npu_utils();\n"
            "if (!g_allocate_sync_block_lock) {\n"
            '  fprintf(stderr, "Error: triton_allocate_sync_block_lock is unavailable\\n");\n'
            "  syncBlockLock_ptr = nullptr;\n"
            "} else {\n"
            f"  syncBlockLock_ptr = g_allocate_sync_block_lock({size}, {stream}, &syncBlockLock_handle);\n"
            "}"
        )

    @register(_STRATEGY, "async_launch")
    def _async_launch(func: str) -> str:
        return (
            "init_npu_utils();\n"
            "if (!g_async_launch) {\n"
            '  fprintf(stderr, "Error: triton_async_launch is unavailable\\n");\n'
            "  return;\n"
            "}\n"
            f"g_async_launch(static_cast<void*>(&{func}), name.c_str());"
        )

    ascend_utils.backend_policy = _STRATEGY


def _patch_helper_library() -> None:
    """Build the launch helper from this backend's runtime strategy."""

    from triton.backends.ascend import driver as ascend_driver

    def get_so_path(self: Any) -> str:
        if self._cache_path is None:
            self._cache_path = _standalone_npu_utils_path()
        return self._cache_path

    # Triton discovers a backend by loading its driver file under the backend's
    # own module name, so the class the active driver was built from is a
    # second object with the same name.  The live one is what launches go
    # through, and it is patched as such; the module in the package is patched
    # too, for any path that reaches it directly.
    classes: list[type] = []
    try:
        from triton.runtime import driver as runtime_driver

        classes.append(type(runtime_driver.active.utils))
    except Exception:
        pass
    canonical = getattr(ascend_driver, "NPUUtils", None)
    if isinstance(canonical, type) and canonical not in classes:
        classes.append(canonical)

    for helper in classes:
        if getattr(helper, "_tensorplay_runtime", False):
            continue
        helper.get_so_path = get_so_path
        helper._tensorplay_runtime = True


def is_triton_npu_available() -> bool:
    import tensorplay as tp

    if _ascend_triton_backend() is None:
        return False
    try:
        return bool(tp.npu.is_available())
    except Exception:
        return False


def get_raw_stream(device_idx: int = 0) -> int:
    """Raw ``aclrtStream`` handle the generated wrapper launches on.

    The backend's own kernels, copies and allocator reuse all go to this
    stream, so a Triton program handed the same handle stays in program order
    with them.
    """

    from . import _library

    return int(_library().tp_npu_current_stream(int(device_idx)))


class _NpuDeviceGuard:
    """Makes one device current for the length of a generated wrapper block."""

    __slots__ = ("_idx", "_prev")

    def __init__(self, device_idx: int) -> None:
        self._idx = int(device_idx)
        self._prev: int | None = None

    def __enter__(self) -> "_NpuDeviceGuard":
        import tensorplay as tp

        current = int(tp.npu.current_device())
        if self._idx >= 0 and current != self._idx:
            self._prev = current
            tp.npu.set_device(self._idx)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._prev is not None:
            import tensorplay as tp

            tp.npu.set_device(self._prev)
            self._prev = None


def _isolate_ascend_runtime_package() -> None:
    """Keep the compiler's optional runtime package from loading its autotuner.

    The Ascend compiler imports one module from a package whose package-level
    initializer imports another tensor stack and rewrites the global
    ``triton.autotune``.  Only that one module -- a table of compiler options
    -- is used here, and this backend has its own tuner, so the package is
    given the shape of a package without running its initializer.
    """

    import sys

    import triton.backends.ascend as ascend_package

    name = "triton.backends.ascend.runtime"
    if name in sys.modules:
        return
    package_dir = os.path.join(
        os.path.dirname(os.path.abspath(ascend_package.__file__)), "runtime"
    )
    package = types.ModuleType(name)
    package.__path__ = [package_dir]
    package.__package__ = name
    sys.modules[name] = package


def _install_triton_key() -> None:
    """Derive the kernel cache key from sources instead of by importing them.

    The cache key of a compiled kernel includes the runtime's own source
    files.  The stock derivation walks the package tree, which imports every
    module it finds to reach its file; on this backend that pulls in an
    optional tuner package that imports another tensor stack, for a cache key
    that only needs file contents.  The files are hashed directly instead, in
    the same order, so a kernel is keyed by what it was built from.
    """

    import functools

    from triton.compiler import compiler as triton_compiler

    if getattr(triton_compiler.triton_key, "_tensorplay_runtime", False):
        return

    def module_files(directory: str) -> list[str]:
        found: list[str] = []
        for root, dirs, names in os.walk(directory):
            dirs.sort()
            for name in sorted(names):
                if name.endswith(".py"):
                    found.append(os.path.join(root, name))
        return found

    def file_digest(path: str) -> str:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()

    @functools.lru_cache()
    def triton_key() -> str:
        root = os.path.dirname(
            os.path.dirname(os.path.abspath(triton_compiler.__file__))
        )
        contents = [file_digest(triton_compiler.__file__)]
        for sub in ("compiler", "backends"):
            directory = os.path.join(root, sub)
            for path in module_files(directory):
                contents.append(file_digest(path))
        contents.append(file_digest(os.path.join(root, "_C", "libtriton.so")))
        for path in module_files(os.path.join(root, "language")):
            contents.append(file_digest(path))
        return f"{triton_compiler.__version__}" + "-".join(contents)

    triton_key._tensorplay_runtime = True
    triton_compiler.triton_key = triton_key


def _install_libdevice() -> None:
    """Point generated kernels at the device library this runtime provides.

    The generic name for the device library resolves to a declaration-only
    module on this runtime, whose functions have no body; the runtime ships
    the callable one under its own vendor name.  Generated kernels import the
    name from the helper module, so that name is bound to the callable module
    and transcendental arithmetic in a kernel resolves to a real device call.
    """

    try:
        from triton.language.extra import cann
    except ImportError:
        return

    libdevice = getattr(cann, "libdevice", None)
    if libdevice is None:
        return

    from tensorplay.compiler.backends.stax.runtime import triton_compat
    from tensorplay.compiler.backends.stax.runtime import triton_helpers

    for module in (triton_compat, triton_helpers):
        if getattr(module, "libdevice", None) is libdevice:
            continue
        module.libdevice = libdevice


def _install_attrs_descriptor() -> None:
    """Describe parameter properties in the form this runtime accepts.

    A Triton backend may carry its compile-time parameter properties in a
    descriptor with fixed fields.  The common wrapper is written for the
    variant that also carries a pointer-range field; a variant without it
    would fail on that field alone, so the two common properties are written
    and the one this variant does not have is left unstated.
    """

    from tensorplay.compiler.backends.stax.codegen import (
        triton_utils as stax_triton_utils,
    )
    from tensorplay.compiler.backends.stax.runtime import hints as stax_hints

    try:
        from triton.backends.compiler import AttrsDescriptor
    except ImportError:
        return

    slots = set(getattr(AttrsDescriptor, "__slots__", ()))
    if "divisibility_16" not in slots or "pointer_range_32" in slots:
        return

    def attrs_descriptor(
        divisible_by_16=None, equal_to_1=None, pointer_range_32=None
    ) -> Any:
        descriptor = AttrsDescriptor()
        if divisible_by_16 is not None:
            descriptor.divisibility_16 = divisible_by_16
        if equal_to_1 is not None:
            descriptor.equal_to_1 = equal_to_1
        return descriptor

    stax_hints.AttrsDescriptorWrapper = attrs_descriptor
    stax_triton_utils.AttrsDescriptorWrapper = attrs_descriptor


def _device_interface() -> Any:
    """The device interface class over the NPU device module."""

    import tensorplay as tp

    from tensorplay.compiler.backends.stax.runtime import (
        device_interface as di_module,
    )

    target_arch: list[str] = []

    def _arch() -> str:
        if not target_arch:
            target_arch.append(_target_arch())
        return target_arch[0]

    def _device_properties(device: Any = None) -> Any:
        import triton.runtime.driver

        if device is None:
            device = tp.npu.current_device()
        index = device.index if isinstance(device, tp.device) else device
        if index is None or index < 0:
            index = tp.npu.current_device()
        props = triton.runtime.driver.active.utils.get_device_properties(index)
        # The compiler reads the properties it needs by attribute.  An AI core
        # is the unit work is spread over; the per-core register and thread
        # figures have no Ascend counterpart, and are left absent rather than
        # invented.
        return types.SimpleNamespace(
            multi_processor_count=int(props.get("num_aicore", 1)),
            major=None,
            minor=None,
            regs_per_multiprocessor=None,
            max_threads_per_multi_processor=None,
            warp_size=None,
        )

    class NpuInterface(di_module.DeviceInterface):
        def __init__(self, module: Any) -> None:
            self._module = module

        def __getattr__(self, name: str) -> Any:
            return getattr(self._module, name)

        @staticmethod
        def is_available() -> bool:
            return bool(tp.npu.is_available())

        @staticmethod
        def current_device() -> int:
            return int(tp.npu.current_device())

        @staticmethod
        def get_raw_stream(device_idx: Any) -> int:
            index = 0 if device_idx is None else int(device_idx)
            return get_raw_stream(index)

        @staticmethod
        def exchange_device(device_idx: int) -> int:
            previous = int(tp.npu.current_device())
            if device_idx >= 0 and device_idx != previous:
                tp.npu.set_device(device_idx)
            return previous

        @staticmethod
        def maybe_exchange_device(device_idx: int) -> int:
            if device_idx < 0:
                return -1
            return NpuInterface.exchange_device(device_idx)

        @staticmethod
        def get_compute_capability(device: Any = None) -> Any:
            # What a kernel is compiled for is the SoC name, which is the
            # string the Ascend compiler's own driver reports as the target
            # and expects back as the architecture.
            arch = _arch()
            if arch:
                return arch
            return tp.npu.get_device_name(device)

        @staticmethod
        def synchronize(device: Any = None) -> None:
            tp.npu.synchronize(device)

        @classmethod
        def get_device_properties(cls, device: Any = None) -> Any:
            return _device_properties(device)

        @staticmethod
        def raise_if_triton_unavailable(device: Any = None) -> None:
            if not is_triton_npu_available():
                raise RuntimeError("Triton for Ascend is not available on this host")

    return NpuInterface


def register_stax_npu_backend() -> bool:
    """Plug Ascend into the Stax compiler's device extension points.

    Returns whether Triton for Ascend is present and registered.  A host
    without it has no way to run a Triton program on the device, and keeps the
    graph executor instead of pretending otherwise.
    """

    global _REGISTERED
    with _INIT_LOCK:
        if _REGISTERED:
            return True
        if not is_triton_npu_available():
            return False

        # Kernel launches are issued directly and waited on: the helper
        # library below keeps its buffers alive across a launch, so a launch
        # has to have returned before the next one reuses them.
        os.environ["TRITON_ENABLE_TASKQUEUE"] = "0"

        _install_runtime_strategy()
        _patch_helper_library()
        _isolate_ascend_runtime_package()
        _install_triton_key()
        _install_libdevice()
        from tensorplay.compiler.backends.stax import config as stax_config
        from tensorplay.compiler.backends.stax import ir as stax_ir
        from tensorplay.compiler.backends.stax import utils as stax_utils
        from tensorplay.compiler.backends.stax.codegen import triton as stax_triton
        from tensorplay.compiler.backends.stax.codegen import wrapper as stax_wrapper
        from tensorplay.compiler.backends.stax.codegen.common import (
            DeviceOpOverrides,
            get_device_op_overrides,
            init_backend_registration,
            register_backend_for_device,
            register_device_op_overrides,
        )
        from tensorplay.compiler.backends.stax.runtime import (
            benchmarking as bench_module,
        )
        from tensorplay.compiler.backends.stax.runtime import (
            triton_heuristics,
        )

        stax_config.compile_threads = 1
        _install_attrs_descriptor()

        # 1. The device questions a measurement and a launch both ask.
        from tensorplay.compiler.backends.stax.runtime import (
            device_interface as di_module,
        )

        di_module.INTERFACES["npu"] = _device_interface()

        # 2. Name the device as one that runs kernels, in every registry the
        #    scheduler, template choice and codegen consult.
        if "npu" not in bench_module.GPU_BENCHMARK_DEVICE_TYPES:
            bench_module.GPU_BENCHMARK_DEVICE_TYPES = (
                *bench_module.GPU_BENCHMARK_DEVICE_TYPES,
                "npu",
            )
        if "npu" not in stax_utils.GPU_TYPES:
            stax_utils.GPU_TYPES.append("npu")

        original_ir_is_gpu = stax_ir.is_gpu

        def _npu_aware_ir_is_gpu(device: Any) -> bool:
            if device == "npu":
                return True
            if getattr(device, "type", None) == "npu":
                return True
            return original_ir_is_gpu(device)

        stax_ir.is_gpu = _npu_aware_ir_is_gpu

        if isinstance(triton_heuristics.GPU_KERNEL_BIN_EXTS, dict):
            triton_heuristics.GPU_KERNEL_BIN_EXTS["npu"] = ".npubin"

        # 3. The words a generated wrapper is written in.
        class NpuDeviceOpOverrides(DeviceOpOverrides):
            def import_get_raw_stream_as(self, name: str) -> str:
                return f"from tensorplay_npu._stax_npu import get_raw_stream as {name}"

            def set_device(self, device_idx: Any) -> str:
                return f"tp.npu.set_device({device_idx})"

            def synchronize(self) -> str:
                return "tp.npu.synchronize()"

            def device_guard(self, device_idx: Any) -> str:
                return f"tp.npu.device({device_idx})"

            def current_device_idx_expr(self) -> str:
                return "tp.npu.current_device()"

            def current_stream(self) -> str:
                return "tp.npu.current_stream().npu_stream"

            def kernel_header(self) -> str:
                return "import triton"

            def kernel_driver(self) -> str:
                return "import triton"

        get_device_op_overrides("cpu")
        register_device_op_overrides("npu", NpuDeviceOpOverrides())

        # 4. What the device's work is scheduled and printed through.  The
        #    scheduling is registered as a class, because a caller asking
        #    whether work is written as a device program is answered by asking
        #    what the class is derived from.
        class NpuScheduling(stax_triton.TritonScheduling):
            """Work written as Triton programs for the NPU device."""

        init_backend_registration()
        register_backend_for_device(
            "npu",
            NpuScheduling,
            stax_wrapper.PythonWrapperCodegen,
        )

        _REGISTERED = True
        return True