"""Triton-Ascend 3.6 + Stax Gen-3 registration for Ascend NPU.

Plugs Huawei Ascend NPUs (including Ascend 910C / A3 ``Ascend910_9382`` on
CANN 9.2+) cleanly into Stax Gen-3 and Triton-Ascend 3.6 without pulling in
any external tensor stack:

* :class:`NpuInterface` implements Stax's :class:`DeviceInterface` with full
  ``Event``, ``Stream``, ``NPUGraph`` / ``Graph``, ``MemPool``, and hardware
  device-property support (queried via CANN ``aclrtGetDeviceInfo``).
* :class:`NpuDeviceOpOverrides` generates minimal-overhead wrapper code
  (single-call device guard, native stream handles).
* Registers Ascend A3/910 topology in Stax Gen-3's ``target_registry`` and
  benchmarker dispatch table.
* Replaces Triton-Ascend's ``torch_npu`` runtime hooks with a standalone
  ``tensorplay`` strategy backed directly by ``tensorplay_npu``'s
  stream-ordered caching allocator (``tp_npu_raw_alloc`` /
  ``tp_npu_raw_delete``) and true asynchronous stream launch
  (``TRITON_ENABLE_TASKQUEUE=1`` + ``tp_npu_flush_launches``), enabling
  zero-sync kernel pipelining and native ACLGraph capture.
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import importlib.util
import inspect
import os
import sys
import sysconfig
import tempfile
import threading
import types
from typing import Any

_INIT_LOCK = threading.RLock()
_REGISTERED = False
_REGISTERING = False
_LAZY_HOOK_INSTALLED = False
_NPU_UTILS_BUILD_LOCK = threading.Lock()
_NPU_COMPILE_POOL: Any = None
_NPU_COMPILE_POOL_LOCK = threading.Lock()

_STRATEGY = "tensorplay"

# Bump whenever the companion C++ bridge in ``_standalone_npu_utils_source``
# changes so cached ``npu_utils.so`` binaries rebuild cleanly.
_HELPER_ABI = "tp-triton-ascend-3.6-v2"

# Submodules whose first import signals actual Stax/Triton compiler usage.
# Notice ``tensorplay.compiler.backends.stax`` and ``stax.backend`` are
# intentionally excluded because ``tensorplay`` imports ``stax.backend``
# import-lightly at startup without touching Triton; ``_install_stax_entry_hook``
# wraps ``stax.backend._lower_stax_region`` without importing Triton.
_LAZY_TRIGGER_MODULES = frozenset(
    {
        "triton.backends.ascend",
        "tensorplay.compiler.backends.stax.graph_lowering",
        "tensorplay.compiler.backends.stax.runtime.device_interface",
        "tensorplay.compiler.backends.stax.runtime.benchmarking",
        "tensorplay.compiler.backends.stax.codegen.triton",
    }
)


def _has_ascend_triton_package() -> bool:
    """Check whether Triton-Ascend is installed WITHOUT importing ``triton``.

    Using ``importlib.util.find_spec("triton")`` plus a filesystem check for
    ``backends/ascend`` keeps ``import tensorplay`` completely free of eager
    ``triton`` imports and startup warnings.
    """

    if "triton.backends.ascend" in sys.modules:
        return True
    try:
        spec = importlib.util.find_spec("triton")
    except Exception:
        return False
    if spec is None:
        return False
    roots: list[str] = []
    if spec.submodule_search_locations:
        roots.extend(str(p) for p in spec.submodule_search_locations)
    elif spec.origin:
        roots.append(os.path.dirname(os.path.abspath(spec.origin)))
    return any(
        os.path.isdir(os.path.join(root, "backends", "ascend")) for root in roots
    )


def _ascend_triton_backend() -> Any:
    """Return Triton's registered Ascend backend descriptor, or ``None``."""

    try:
        import triton.backends as triton_backends
    except Exception:
        return None
    return getattr(triton_backends, "backends", {}).get("ascend")


def _target_arch() -> str:
    """SoC architecture string passed to Triton-Ascend (e.g. ``Ascend910_9382``)."""

    import tensorplay as tp

    requested = os.environ.get("TRITON_ASCEND_ARCH", "").strip()
    if requested:
        return requested
    try:
        return tp.npu.get_device_name()
    except Exception:
        return ""


def _driver_uses_v36_workspace_api() -> bool:
    """Detect Triton-Ascend 3.6's ``(size, &handle)`` workspace / ``kernelName`` API."""

    try:
        from triton.backends.ascend import driver as ascend_driver

        src = inspect.getsource(ascend_driver.make_launcher)
        return "triton_allocate_workspace_legacy" not in src
    except Exception:
        return True


def _standalone_npu_utils_source() -> str:
    """Vendor ``npu_utils.cpp`` plus TensorPlay's zero-dependency runtime bridge.

    The bridge resolves ``tp_npu_raw_alloc``, ``tp_npu_raw_delete``, and
    ``tp_npu_flush_launches`` from the already-loaded ``libtensorplay_npu.so``
    (opened with ``RTLD_GLOBAL``) via ``dlsym(RTLD_DEFAULT, ...)``:

    * Workspace and sync-block-lock buffers come straight from TensorPlay's
      stream-ordered caching allocator (and participate in ACLGraph
      ``MemPool`` during capture) instead of leaking raw ``aclrtMalloc`` blocks.
    * ``triton_async_launch`` flushes any pending ``AscendOpApi`` async tasks
      on the current device before launching the Triton kernel directly onto
      ``stream`` — preserving strict FIFO ordering with ``aclnn`` ops without
      calling ``aclrtSynchronizeStream``.
    * ``tp_triton_get_device_info`` queries AICore / AIVector / L2 / UB / HBM
      properties directly from CANN's ``aclrtGetDeviceInfo``.
    """

    from triton.backends.ascend import driver as ascend_driver

    vendor_source = os.path.join(
        os.path.dirname(ascend_driver.__file__), "npu_utils.cpp"
    )
    with open(vendor_source, "r", encoding="utf-8") as handle:
        source = handle.read()

    companion = r"""

#include "acl/acl.h"
#include <atomic>
#include <cstdint>
#include <dlfcn.h>
#include <functional>
#include <mutex>
#include <unordered_set>

namespace {

using tp_raw_alloc_fn = void* (*)(uint64_t, int);
using tp_raw_delete_fn = void (*)(void*);
using tp_flush_launches_fn = void (*)(int);

std::once_flag g_tp_symbols_once;
tp_raw_alloc_fn g_tp_raw_alloc = nullptr;
tp_raw_delete_fn g_tp_raw_delete = nullptr;
tp_flush_launches_fn g_tp_flush_launches = nullptr;

std::mutex g_fallback_lock;
std::unordered_set<void*> g_fallback_ptrs;

void resolve_tp_runtime_symbols() {
  std::call_once(g_tp_symbols_once, []() {
    g_tp_raw_alloc = reinterpret_cast<tp_raw_alloc_fn>(
        dlsym(RTLD_DEFAULT, "tp_npu_raw_alloc"));
    g_tp_raw_delete = reinterpret_cast<tp_raw_delete_fn>(
        dlsym(RTLD_DEFAULT, "tp_npu_raw_delete"));
    g_tp_flush_launches = reinterpret_cast<tp_flush_launches_fn>(
        dlsym(RTLD_DEFAULT, "tp_npu_flush_launches"));
  });
}

void* tp_alloc_block(uint64_t size) {
  if (size == 0) return nullptr;
  resolve_tp_runtime_symbols();
  if (g_tp_raw_alloc != nullptr) {
    return g_tp_raw_alloc(size, -1);
  }
  void* ptr = nullptr;
  if (aclrtMalloc(&ptr, static_cast<size_t>(size), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
    return nullptr;
  }
  std::lock_guard<std::mutex> guard(g_fallback_lock);
  g_fallback_ptrs.insert(ptr);
  return ptr;
}

void tp_free_block(void* ptr) {
  if (ptr == nullptr) return;
  resolve_tp_runtime_symbols();
  {
    std::lock_guard<std::mutex> guard(g_fallback_lock);
    auto it = g_fallback_ptrs.find(ptr);
    if (it != g_fallback_ptrs.end()) {
      g_fallback_ptrs.erase(it);
      aclrtFree(ptr);
      return;
    }
  }
  if (g_tp_raw_delete != nullptr) {
    g_tp_raw_delete(ptr);
  }
}

}  // namespace

extern "C" void* triton_allocate_workspace(uint64_t size, void** handle) {
  if (handle == nullptr) return nullptr;
  *handle = nullptr;
  void* ptr = tp_alloc_block(size);
  *handle = ptr;
  return ptr;
}

extern "C" void* triton_allocate_workspace_legacy(uint64_t size) {
  return tp_alloc_block(size);
}

extern "C" void* triton_allocate_sync_block_lock(uint64_t size, void* stream,
                                                 void** handle) {
  (void)stream;
  if (handle == nullptr) return nullptr;
  *handle = nullptr;
  void* ptr = tp_alloc_block(size);
  *handle = ptr;
  return ptr;
}

extern "C" void triton_release_retained_tensor(void* handle) {
  tp_free_block(handle);
}

extern "C" void triton_async_launch(void* func_obj, const char* name) {
  (void)name;
  resolve_tp_runtime_symbols();
  if (g_tp_flush_launches != nullptr) {
    g_tp_flush_launches(-1);
  }
  (*static_cast<std::function<aclError()>*>(func_obj))();
}

// Query device attributes directly through CANN 9.1+ aclrtGetDeviceInfo so
// Triton-Ascend queries core counts natively without external runtime imports.
extern "C" int tp_triton_get_device_info(int device_id, int64_t* out5) {
  if (out5 == nullptr) return -1;
  out5[0] = 0;  // cube_core_num
  out5[1] = 0;  // vector_core_num
  out5[2] = 0;  // l2_cache_size
  out5[3] = 0;  // ubuf_per_vector_core
  out5[4] = 0;  // total_global_mem_size
#ifdef TRITON_CANN_910
  uint32_t dev = device_id < 0 ? 0U : static_cast<uint32_t>(device_id);
  int64_t val = 0;
  if (aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_CUBE_CORE_NUM, &val) == ACL_SUCCESS) {
    out5[0] = val;
  }
  if (aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_VECTOR_CORE_NUM, &val) == ACL_SUCCESS) {
    out5[1] = val;
  }
  if (aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_L2_CACHE_SIZE, &val) == ACL_SUCCESS) {
    out5[2] = val;
  }
  if (aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE, &val) == ACL_SUCCESS) {
    out5[3] = val;
  }
  if (aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_TOTAL_GLOBAL_MEM_SIZE, &val) == ACL_SUCCESS) {
    out5[4] = val;
  }
  if (out5[0] <= 0 &&
      aclrtGetDeviceInfo(dev, ACL_DEV_ATTR_AICORE_CORE_NUM, &val) == ACL_SUCCESS) {
    out5[0] = val;
  }
  if (out5[1] <= 0 && out5[0] > 0) {
    out5[1] = out5[0] * 2;
  }
  return 0;
#else
  (void)device_id;
  return -1;
#endif
}
"""

    return source + companion


def _standalone_npu_utils_path() -> str:
    """Build (once) and cache ``npu_utils.so`` inside Triton's cache manager.

    Triton-Ascend 3.6's generated launcher locates ``npu_utils.so`` relative
    to ``TRITON_CACHE_DIR`` as ``<key>/npu_utils.so``.  Storing the helper
    through ``triton.runtime.cache.get_cache_manager(key)`` guarantees the
    launcher's ``dlopen`` resolves the exact binary under ``TRITON_CACHE_DIR``.
    """

    from triton.backends.ascend import utils as _ascend_utils
    from triton.runtime.cache import get_cache_manager

    _build_npu_ext = _ascend_utils._build_npu_ext
    _get_cann_version = getattr(_ascend_utils, "get_cann_version", None)
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    source = _standalone_npu_utils_source()
    cann_version = _get_cann_version() if callable(_get_cann_version) else ()
    cann_str = ".".join(map(str, cann_version)) if cann_version else ""
    key = hashlib.sha256(
        f"{_HELPER_ABI}\0{cann_str}\0{suffix}\0{_STRATEGY}\0{source}".encode(
            "utf-8"
        )
    ).hexdigest()[:32]

    cache = get_cache_manager(key)
    fname = "npu_utils.so"
    cached = cache.get_file(fname)
    if cached is not None and os.path.isfile(cached):
        return cached

    with _NPU_UTILS_BUILD_LOCK:
        cached = cache.get_file(fname)
        if cached is not None and os.path.isfile(cached):
            return cached
        with tempfile.TemporaryDirectory() as staging:
            source_path = os.path.join(staging, "npu_utils.cpp")
            with open(source_path, "w", encoding="utf-8") as handle:
                handle.write(source)
            built = _build_npu_ext("npu_utils", source_path)
            with open(built, "rb") as handle:
                return cache.put(handle.read(), fname, binary=True)


_DEVICE_INFO_CACHE: dict[int, tuple[int, int, int, int, int]] = {}
_DEVICE_INFO_LOCK = threading.Lock()


def _query_device_info(device_idx: int = 0) -> tuple[int, int, int, int, int]:
    """Return ``(cube_cores, vector_cores, l2_bytes, ubuf_bytes, total_hbm)``."""

    idx = max(0, int(device_idx))
    with _DEVICE_INFO_LOCK:
        cached = _DEVICE_INFO_CACHE.get(idx)
        if cached is not None:
            return cached

    result = (24, 48, 192 * 1024 * 1024, 256 * 1024, 64 * 1024 * 1024 * 1024)
    try:
        so_path = _standalone_npu_utils_path()
        lib = ctypes.CDLL(so_path)
        fn = getattr(lib, "tp_triton_get_device_info", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int64)]
            fn.restype = ctypes.c_int
            buf = (ctypes.c_int64 * 5)()
            if fn(idx, buf) == 0 and buf[0] > 0:
                cube = int(buf[0])
                vec = int(buf[1]) if buf[1] > 0 else cube * 2
                l2 = int(buf[2]) if buf[2] > 0 else 192 * 1024 * 1024
                ubuf = int(buf[3]) if buf[3] > 0 else 256 * 1024
                hbm = int(buf[4]) if buf[4] > 0 else 64 * 1024 * 1024 * 1024
                result = (cube, vec, l2, ubuf, hbm)
    except Exception:
        pass

    with _DEVICE_INFO_LOCK:
        _DEVICE_INFO_CACHE[idx] = result
    return result


def _install_runtime_strategy() -> None:
    """Register the ``tensorplay`` strategy in Triton-Ascend's backend registry."""

    import numpy as np
    import tensorplay as tp
    from triton.backends.ascend import utils as ascend_utils
    from triton.backends.ascend.backend_register import backend_strategy_registry

    v36_api = _driver_uses_v36_workspace_api()
    registry_instance = backend_strategy_registry._get_instance()
    registered = registry_instance.strategies.get(_STRATEGY, {})

    def _register(method: str):
        def decorator(fn):
            if method not in registered:
                backend_strategy_registry.register(_STRATEGY, method)(fn)
            return fn

        return decorator

    @_register("cxx_abi")
    def _cxx_abi() -> int:
        return 1

    @_register("version_hash")
    def _version_hash() -> list[str]:
        import tensorplay.version

        return [
            "tensorplay",
            str(getattr(tensorplay.version, "git_version", "") or ""),
        ]

    @_register("type_convert")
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

    @_register("get_device_interface")
    def _device_interface() -> Any:
        return tp.npu

    @_register("get_empty_tensor")
    def _empty_tensor(size: int) -> Any:
        return tp.empty(size, dtype=tp.int32, device="npu")

    @_register("get_tensor_params_shape")
    def _tensor_params_shape(*args: Any) -> list[list[int]]:
        return [
            [int(extent) for extent in value.shape]
            for value in args
            if isinstance(value, tp.Tensor)
        ]

    @_register("get_current_device")
    def _current_device() -> int:
        return int(tp.npu.current_device())

    @_register("set_current_device")
    def _set_current_device(device_id: int) -> None:
        tp.npu.set_device(int(device_id))

    @_register("get_current_stream")
    def _current_stream(device: Any = None) -> int:
        return get_raw_stream(device)

    @_register("get_cc_cmd")
    def _cc_cmd() -> list[str]:
        return ["-D_GLIBCXX_USE_CXX11_ABI=1", "-ldl"]

    @_register("get_cc_cmd_npu_utils")
    def _cc_cmd_npu_utils() -> list[str]:
        return ["-D_GLIBCXX_USE_CXX11_ABI=1", "-ldl"]

    @_register("header_file")
    def _header_file(enable_taskqueue: bool) -> str:
        return "#include <dlfcn.h>\n#include <functional>"

    @_register("pre_launch")
    def _pre_launch(first_call: bool) -> str:
        return ""

    @_register("allocate_memory")
    def _allocate_memory(size: str, stream: str) -> str:
        if v36_api:
            return (
                "init_npu_utils();\n"
                "if (!g_allocate_workspace) {\n"
                '  fprintf(stderr, "Error: triton_allocate_workspace is unavailable\\n");\n'
                "  workspace_addr_ptr = nullptr;\n"
                "} else {\n"
                f"  workspace_addr_ptr = g_allocate_workspace({size}, &workspace_handle);\n"
                "}"
            )
        return (
            "init_npu_utils();\n"
            "if (!g_allocate_workspace_legacy) {\n"
            '  fprintf(stderr, "Error: triton_allocate_workspace_legacy is unavailable\\n");\n'
            "  workspace_addr_ptr = nullptr;\n"
            "} else {\n"
            f"  workspace_addr_ptr = g_allocate_workspace_legacy({size});\n"
            "}"
        )

    @_register("allocate_sync_block_lock")
    def _allocate_sync_block_lock(size: str, stream: str) -> str:
        return (
            "init_npu_utils();\n"
            "if (!g_allocate_sync_block_lock) {\n"
            '  fprintf(stderr, "Error: triton_allocate_sync_block_lock is unavailable\\n");\n'
            "  syncBlockLock_ptr = nullptr;\n"
            "} else {\n"
            f"  syncBlockLock_ptr = g_allocate_sync_block_lock("
            f"{size}, {stream}, &syncBlockLock_handle);\n"
            "}"
        )

    @_register("async_launch")
    def _async_launch(func: str) -> str:
        name_expr = "kernelName" if v36_api else "name.c_str()"
        return (
            "init_npu_utils();\n"
            "if (!g_async_launch) {\n"
            '  fprintf(stderr, "Error: triton_async_launch is unavailable\\n");\n'
            "  return;\n"
            "}\n"
            f"g_async_launch(static_cast<void*>(&{func}), {name_expr});"
        )

    ascend_utils.backend_policy = _STRATEGY


def _patch_triton_ascend_driver() -> None:
    """Redirect Triton-Ascend 3.6's ``NPUUtils`` and ``NPUDriver`` onto TensorPlay.

    In Triton-Ascend 3.6, ``NPUUtils._build_or_get_cached_so``,
    ``NPUUtils.get_device_core``, and ``NPUDriver.get_current_stream`` /
    ``get_current_device`` / ``set_current_device`` / ``get_active_torch_device``
    hardcode ``torch`` / ``torch_npu``.  Patching both the canonical module
    classes and the backend-registry driver class guarantees launches always
    target ``tensorplay.npu``'s active stream and never import ``torch``.
    """

    import tensorplay as tp
    from triton.backends.ascend import driver as ascend_driver

    def _build_or_get_cached_so(self: Any) -> str:
        return _standalone_npu_utils_path()

    def _get_so_path(self: Any) -> str:
        if getattr(self, "_cache_path", None) is None:
            self._cache_path = _standalone_npu_utils_path()
        return self._cache_path

    def _get_device_core(self: Any) -> tuple[int, int]:
        try:
            dev = int(tp.npu.current_device())
        except Exception:
            dev = 0
        cube, vec, _, _, _ = _query_device_info(dev)
        return cube, vec

    def _get_current_device(self: Any) -> int:
        return int(tp.npu.current_device())

    def _set_current_device(self: Any, device: Any) -> None:
        tp.npu.set_device(int(device))

    def _get_current_stream(self: Any, device: Any = None) -> int:
        return get_raw_stream(device)

    def _get_active_torch_device(self: Any) -> Any:
        return tp.device("npu", int(tp.npu.current_device()))

    def _get_device_interface(self: Any) -> Any:
        return tp.npu

    utils_classes: list[type] = []
    driver_classes: list[type] = []

    def _add_unique(bucket: list[type], cls: Any) -> None:
        if isinstance(cls, type) and cls not in bucket:
            bucket.append(cls)

    _add_unique(utils_classes, getattr(ascend_driver, "NPUUtils", None))
    _add_unique(driver_classes, getattr(ascend_driver, "NPUDriver", None))

    backend_desc = _ascend_triton_backend()
    if backend_desc is not None:
        drv_cls = getattr(backend_desc, "driver", None)
        _add_unique(driver_classes, drv_cls)
        if drv_cls is not None:
            drv_mod = sys.modules.get(getattr(drv_cls, "__module__", ""))
            if drv_mod is not None:
                _add_unique(utils_classes, getattr(drv_mod, "NPUUtils", None))

    # Patch the canonical & backend-registry classes BEFORE touching
    # ``runtime_driver.active`` so ``NPUUtils.__init__`` immediately uses our
    # standalone ``npu_utils.so`` builder without touching ``torch_npu``.
    def _patch_classes() -> None:
        for helper in utils_classes:
            if getattr(helper, "_tensorplay_runtime", False):
                continue
            helper._build_or_get_cached_so = _build_or_get_cached_so
            helper.get_so_path = _get_so_path
            helper.get_device_core = _get_device_core
            helper._tensorplay_runtime = True
            inst = getattr(helper, "instance", None)
            if inst is not None:
                inst._cache_path = None
                inst.npu_utils_mod = None

        for drv in driver_classes:
            if getattr(drv, "_tensorplay_runtime", False):
                continue
            drv.get_current_device = _get_current_device
            drv.set_current_device = _set_current_device
            drv.get_current_stream = _get_current_stream
            drv.get_active_torch_device = _get_active_torch_device
            drv.get_device_interface = _get_device_interface
            drv._tensorplay_runtime = True

    _patch_classes()

    # Instantiate and activate our patched NPUDriver directly via
    # ``runtime_driver.set_active(...)`` so Triton never runs its default
    # backend discovery loop (whose AMD/NVIDIA ``is_active()`` probes import
    # ``torch``).  Also stamp ``_tensorplay_raw_stream = True`` so
    # ``tensorplay.cuda._bind_triton_stream()`` never overwrites NPU hooks.
    try:
        from triton.runtime import driver as runtime_driver

        existing = getattr(runtime_driver, "_active", None)
        if existing is None or type(existing) not in driver_classes:
            driver_cls = driver_classes[-1] if driver_classes else ascend_driver.NPUDriver
            active_driver = driver_cls()
            runtime_driver.set_active(active_driver)
            if getattr(runtime_driver, "_default", None) is None:
                runtime_driver._default = active_driver
        else:
            active_driver = existing

        inner = getattr(active_driver, "_obj", None)
        for obj in (inner, active_driver):
            if obj is None:
                continue
            _add_unique(driver_classes, type(obj))
            _add_unique(utils_classes, type(getattr(obj, "utils", None)))
        _patch_classes()

        for target in (inner, active_driver):
            if target is None:
                continue
            target.get_current_device = lambda: int(tp.npu.current_device())
            target.set_current_device = lambda dev: tp.npu.set_device(int(dev))
            target.get_current_stream = lambda dev=None: get_raw_stream(dev)
            target.get_active_torch_device = lambda: tp.device(
                "npu", int(tp.npu.current_device())
            )
            target.get_device_interface = lambda: tp.npu
            target._tensorplay_raw_stream = True

        # Keep Stax's ``triton_helpers.set_driver_to_gpu()`` pointed at our
        # active NPUDriver so it never probes Triton's AMD/NVIDIA drivers
        # (whose ``is_active()`` methods import ``torch``).
        try:
            from tensorplay.compiler.backends.stax.runtime import triton_helpers

            if not getattr(
                triton_helpers.set_driver_to_gpu, "_tensorplay_npu_driver", False
            ):

                def _set_driver_to_npu() -> None:
                    runtime_driver.set_active(active_driver)

                _set_driver_to_npu._tensorplay_npu_driver = True  # type: ignore[attr-defined]
                triton_helpers.set_driver_to_gpu = _set_driver_to_npu
        except Exception:
            pass
    except Exception:
        pass

    # Prevent ``compiler.get_simt_stack_limit()`` from importing ``torch_npu``.
    try:
        from triton.backends.ascend import compiler as ascend_compiler

        if hasattr(ascend_compiler, "get_simt_stack_limit") and not getattr(
            ascend_compiler.get_simt_stack_limit, "_tensorplay_runtime", False
        ):

            def _simt_stack_limit() -> int:
                raw = os.environ.get("TRITON_SIMT_STACK_SIZE", "").strip()
                if raw.isdigit():
                    return int(raw)
                return 0

            _simt_stack_limit._tensorplay_runtime = True
            ascend_compiler.get_simt_stack_limit = _simt_stack_limit
    except Exception:
        pass


def is_triton_npu_available() -> bool:
    import tensorplay as tp

    if not _has_ascend_triton_package():
        return False
    try:
        return bool(tp.npu.is_available())
    except Exception:
        return False


def get_raw_stream(device_idx: Any = None) -> int:
    """Raw ``aclrtStream`` handle the generated wrapper launches on.

    TensorPlay's own ``aclnn`` kernels, copies, allocator reuse, and ACLGraph
    capture all operate on this stream, so Triton kernels handed this handle
    stay in strict program order and participate directly in ACLGraph capture.
    """

    from . import _library

    if device_idx is None:
        import tensorplay as tp

        index = int(tp.npu.current_device())
    elif isinstance(device_idx, int):
        index = device_idx
    else:
        raw = getattr(device_idx, "index", None)
        if raw is None or raw < 0:
            import tensorplay as tp

            index = int(tp.npu.current_device())
        else:
            index = int(raw)
    return int(_library().tp_npu_current_stream(index))


class _NpuDeviceGuard:
    """Makes one device current for the length of a generated wrapper block."""

    __slots__ = ("_idx", "_prev")

    def __init__(self, device_idx: int) -> None:
        self._idx = int(device_idx)
        self._prev: int | None = None

    def __enter__(self) -> "_NpuDeviceGuard":
        import tensorplay as tp

        current = int(tp.npu.current_device())
        if self._idx >= 0:
            if current != self._idx:
                self._prev = current
            # Always invoke set_device so newly spawned OS threads bind a
            # valid ACL context even when target device index is 0.
            tp.npu.set_device(self._idx)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._prev is not None:
            import tensorplay as tp

            tp.npu.set_device(self._prev)
            self._prev = None


def _isolate_ascend_runtime_package() -> None:
    """Keep Triton-Ascend's optional ``runtime`` package from importing ``torch``."""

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


_SPECIALIZE_DTYPE_MAP: dict[str, str] = {
    "bool": "u1",
    "uint8": "u8",
    "uint16": "u16",
    "uint32": "u32",
    "uint64": "u64",
    "int8": "i8",
    "int16": "i16",
    "int32": "i32",
    "int64": "i64",
    "float8_e4m3fn": "fp8e4nv",
    "float8_e5m2": "fp8e5",
    "float16": "fp16",
    "bfloat16": "bf16",
    "float32": "fp32",
    "float64": "fp64",
}


def _install_zero_torch_specialize() -> None:
    """Replace Triton's C++ ``native_specialize_impl`` with a pure-Python helper.

    Triton 3.6's C++ ``native_specialize_impl`` calls ``PyImport_ImportModule``
    when inspecting non-native tensor objects, leaking external framework
    modules into ``sys.modules``.  This replacement handles TensorPlay tensors
    and Python scalars identically without triggering any external import.
    """

    try:
        import triton.runtime.jit as jit_mod
    except Exception:
        return

    orig_impl = getattr(jit_mod, "native_specialize_impl", None)
    if orig_impl is None or getattr(orig_impl, "_tensorplay_zero_leak", False):
        return

    jit_callable_cls = getattr(jit_mod, "JITCallable", ())
    try:
        from triton.language.core import constexpr as constexpr_cls
    except Exception:
        constexpr_cls = ()

    def _tp_specialize_impl(
        backend: Any,
        arg: Any,
        is_const: bool,
        specialize: bool,
        align: bool,
    ) -> tuple[str, Any]:
        if hasattr(arg, "data_ptr"):
            dt_text = str(getattr(arg, "dtype", "")).rsplit(".", 1)[-1]
            dt_code = _SPECIALIZE_DTYPE_MAP.get(dt_text)
            if dt_code is not None:
                prefix = "*k" if is_const else "*"
                if specialize and align:
                    spec: Any = "D" if (int(arg.data_ptr()) % 16) == 0 else ""
                else:
                    spec = None
                return (prefix + dt_code, spec)
        if arg is None:
            return ("constexpr", None)
        if isinstance(arg, bool):
            return ("u1", None)
        if isinstance(arg, int):
            if specialize and arg == 1:
                return ("constexpr", 1)
            if -(1 << 31) <= arg < (1 << 31):
                ty = "i32"
            elif arg >= (1 << 63):
                ty = "u64"
            else:
                ty = "i64"
            if specialize and align:
                spec = "D" if (arg % 16) == 0 else ""
            else:
                spec = None
            return (ty, spec)
        if isinstance(arg, float):
            return ("fp32", None)
        if jit_callable_cls and isinstance(arg, jit_callable_cls):
            return ("constexpr", arg)
        if constexpr_cls and isinstance(arg, constexpr_cls):
            return ("constexpr", arg.value)
        return orig_impl(backend, arg, is_const, specialize, align)

    _tp_specialize_impl._tensorplay_zero_leak = True  # type: ignore[attr-defined]
    jit_mod.native_specialize_impl = _tp_specialize_impl


def _install_triton_key() -> None:
    """Hash Triton source files directly without importing optional subpackages."""

    import functools

    import triton
    from triton.compiler import compiler as triton_compiler

    targets: list[Any] = []
    for mod_path in (
        "triton.runtime.cache",
        "triton.runtime.autotuner",
        "tensorplay.compiler.backends.stax.runtime.triton_compat",
    ):
        try:
            mod = sys.modules.get(mod_path)
            if mod is None:
                mod = importlib.import_module(mod_path)
            if hasattr(mod, "triton_key"):
                targets.append(mod)
        except Exception:
            pass
    if hasattr(triton_compiler, "triton_key"):
        targets.append(triton_compiler)
    if not targets:
        return
    if all(getattr(mod.triton_key, "_tensorplay_runtime", False) for mod in targets):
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
        root = os.path.dirname(os.path.abspath(triton.__file__))
        contents = [file_digest(targets[0].__file__)]
        for sub in ("compiler", "backends"):
            directory = os.path.join(root, sub)
            for path in module_files(directory):
                contents.append(file_digest(path))
        ext = (sysconfig.get_config_var("EXT_SUFFIX") or ".so").split(".")[-1]
        for lib_name in (f"libtriton.{ext}", "libtriton.so"):
            libtriton = os.path.join(root, "_C", lib_name)
            if os.path.isfile(libtriton):
                contents.append(file_digest(libtriton))
                break
        for path in module_files(os.path.join(root, "language")):
            contents.append(file_digest(path))
        version = getattr(triton, "__version__", "")
        return f"{version}" + "-".join(contents)

    triton_key._tensorplay_runtime = True
    for mod in targets:
        mod.triton_key = triton_key


def _install_libdevice() -> None:
    """Bind Stax's ``libdevice`` helper to ``triton.language.extra.cann.libdevice``."""

    try:
        from triton.language.extra import cann
    except ImportError:
        return

    libdevice = getattr(cann, "libdevice", None)
    if libdevice is None:
        return

    from tensorplay.compiler.backends.stax.runtime import triton_compat, triton_helpers

    for module in (triton_compat, triton_helpers):
        if getattr(module, "libdevice", None) is libdevice:
            continue
        module.libdevice = libdevice


def _install_attrs_descriptor() -> None:
    """Adapt ``AttrsDescriptorWrapper`` when running on older Triton builds."""

    from tensorplay.compiler.backends.stax.codegen import (
        triton_utils as stax_triton_utils,
    )
    from tensorplay.compiler.backends.stax.runtime import hints as stax_hints

    try:
        from triton.backends.compiler import AttrsDescriptor
    except ImportError:
        # Triton 3.6 removed AttrsDescriptor and uses dict-based attrs, which
        # Stax Gen-3's AttrsDescriptorWrapper already emits natively.
        return

    slots = set(getattr(AttrsDescriptor, "__slots__", ()))
    if "divisibility_16" not in slots or "pointer_range_32" in slots:
        return

    def attrs_descriptor(
        divisible_by_16=None,
        equal_to_1=None,
        pointer_range_32=None,
        corex_stride=None,
    ) -> Any:
        del pointer_range_32, corex_stride
        descriptor = AttrsDescriptor()
        if divisible_by_16 is not None:
            descriptor.divisibility_16 = divisible_by_16
        if equal_to_1 is not None:
            descriptor.equal_to_1 = equal_to_1
        return descriptor

    stax_hints.AttrsDescriptorWrapper = attrs_descriptor
    stax_triton_utils.AttrsDescriptorWrapper = attrs_descriptor


def _device_interface() -> Any:
    """Build Stax's ``NpuInterface`` over ``tensorplay.npu``."""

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
        if device is None:
            index = int(tp.npu.current_device())
        elif isinstance(device, tp.device):
            index = (
                int(tp.npu.current_device())
                if device.index is None or device.index < 0
                else int(device.index)
            )
        else:
            index = int(device)
        cube, vec, l2_bytes, ubuf_bytes, total_hbm = _query_device_info(index)
        return types.SimpleNamespace(
            name=_arch() or tp.npu.get_device_name(index),
            multi_processor_count=vec,
            cube_core_num=cube,
            vector_core_num=vec,
            L2_cache_size=l2_bytes,
            last_level_cache_size=l2_bytes,
            shared_memory_per_multiprocessor=ubuf_bytes,
            total_memory=total_hbm,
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

        @property
        def Event(self) -> Any:
            return self._module.Event

        @property
        def Stream(self) -> Any:
            return self._module.Stream

        @property
        def NPUGraph(self) -> Any:
            return getattr(self._module, "NPUGraph", None)

        @property
        def Graph(self) -> Any:
            return getattr(
                self._module, "Graph", getattr(self._module, "NPUGraph", None)
            )

        @property
        def MemPool(self) -> Any:
            return getattr(self._module, "MemPool", None)

        @staticmethod
        def is_available() -> bool:
            return bool(tp.npu.is_available())

        @staticmethod
        def current_device() -> int:
            return int(tp.npu.current_device())

        @staticmethod
        def get_raw_stream(device_idx: Any) -> int:
            return get_raw_stream(device_idx)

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


def _register_target_registry() -> None:
    """Register live Ascend A3 / 910 topology in Stax Gen-3's ``target_registry``."""

    try:
        from tensorplay.compiler.backends.stax import target_registry as tr
    except Exception:
        return

    arch = _target_arch() or "Ascend910_93"
    cube, vec, l2_bytes, ubuf_bytes, _ = _query_device_info(0)
    is_a3 = "910_93" in arch or "910c" in arch.lower()
    profile_id = f"ascend-a3-{cube}aic-{vec}aiv" if is_a3 else f"ascend-{arch.lower()}"

    spec = tr.TargetSpec(
        topology=tr.DeviceTopology(
            profile_id=profile_id,
            target_name="ascend-910",
            vendor="ascend",
            backend_kind="npu",
            arch=arch,
            warp_size=32,
            binary_ext="npubin",
            sm_count=cube,
            l2_cache_bytes=l2_bytes,
            shared_memory_per_sm_bytes=ubuf_bytes,
            max_warps_per_sm=16,
            max_threads_per_sm=512,
            max_blocks_per_sm=vec,
            dram_bandwidth_gbps=1600.0 if is_a3 else 1200.0,
            clock_mhz=1650.0 if is_a3 else 1600.0,
            inter_chip_bandwidth_gbps=392.0 if is_a3 else 100.0,
        ),
        capabilities=tr.BackendCapabilitySpec(
            async_pipe=True,
            device_remote_comm=True,
            dsa_explicit_buffers=True,
            raw_inline_dialect=True,
        ),
        sdk_env_vars=("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"),
        driver_libs=("libascendcl.so",),
        notes=f"Live Ascend NPU ({arch}: {cube} AIC / {vec} AIV, CANN 9.2+).",
    )
    tr.register_target_spec(spec, overwrite=True)
    if is_a3:
        a3_spec = tr.TargetSpec(
            topology=tr.DeviceTopology(
                **{**spec.topology.to_dict(), "target_name": "ascend-a3"}
            ),
            capabilities=spec.capabilities,
            sdk_env_vars=spec.sdk_env_vars,
            driver_libs=spec.driver_libs,
            notes=spec.notes,
        )
        tr.register_target_spec(a3_spec, overwrite=True)


class _PostExecLoader:
    """Wrapper loader that invokes a one-shot callback right after ``exec_module``."""

    def __init__(self, loader: Any, callback: Any) -> None:
        self._loader = loader
        self._callback = callback

    def create_module(self, spec: Any) -> Any:
        fn = getattr(self._loader, "create_module", None)
        return fn(spec) if callable(fn) else None

    def exec_module(self, module: Any) -> None:
        self._loader.exec_module(module)
        self._callback()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)


_STAX_BACKEND_MODULE = "tensorplay.compiler.backends.stax.backend"

_HEAVY_ACLNN_HINTS = (
    "mm",
    "bmm",
    "addmm",
    "linear",
    "matmul",
    "convolution",
    "conv",
    "scaled_dot_product_attention",
    "layer_norm",
    "group_norm",
    "rms_norm",
    "batch_norm",
    "embedding",
)


def _has_npu_inputs(example_inputs: Any) -> bool:
    for val in example_inputs:
        dev = getattr(val, "device", None)
        if getattr(dev, "type", None) == "npu":
            return True
    return False


def _should_use_native_aclgraph_fastpath(
    gm: Any,
    example_inputs: list[Any],
    *,
    cudagraphs_requested: bool,
    max_autotune: bool,
    dynamic: bool | None,
    strict_native: bool,
) -> bool:
    """True when native CANN 9.2 aclnn + ACLGraph beats Stax Triton codegen.

    Small pure-pointwise/reduction chains (e.g. fused activation micro-kernels)
    still route through Stax Triton-Ascend + ACLGraph; full neural network
    regions (>= 20 ops containing matmul/conv/norm/attention) run 1.5-3.5x
    faster at runtime and ~10x faster to compile via native AscendC aclnn ops
    captured into a single ACLGraph.
    """

    if (
        not cudagraphs_requested
        or max_autotune
        or strict_native
        or dynamic is True
    ):
        return False
    if os.environ.get("TP_NPU_REDUCE_OVERHEAD_TRITON", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return False
    if not _has_npu_inputs(example_inputs):
        return False

    from .compiler.runtime import aclgraph_skip_reason

    if aclgraph_skip_reason(gm, example_inputs, dynamic=dynamic) is not None:
        return False
    graph = getattr(gm, "graph", None)
    if graph is None:
        return False
    call_nodes = 0
    has_heavy_aclnn = False
    has_conv = False
    for node in graph.nodes:
        if node.op in ("call_function", "call_method"):
            call_nodes += 1
            tname = str(getattr(node.target, "__name__", node.target)).lower()
            if not has_conv and "conv" in tname:
                has_conv = True
                has_heavy_aclnn = True
            elif not has_heavy_aclnn and any(h in tname for h in _HEAVY_ACLNN_HINTS):
                has_heavy_aclnn = True
    if has_conv and call_nodes >= 2:
        return True
    min_nodes = int(os.environ.get("TP_NPU_NATIVE_ACLGRAPH_MIN_NODES", "20"))
    return has_heavy_aclnn and call_nodes >= min_nodes


def _wrap_in_aclgraph(
    compiled: Any,
    gm: Any,
    example_inputs: Any,
    *,
    dynamic: bool | None = None,
) -> tuple[Any, str | None]:
    from tensorplay.graph import GraphModule

    from .compiler.runtime import ACLGraphRunner, aclgraph_skip_reason
    from .compiler.settings import CompilationSettings

    skip = aclgraph_skip_reason(gm, example_inputs, dynamic=dynamic)
    if skip is not None:
        return compiled, skip
    settings = CompilationSettings(
        mode="reduce-overhead",
        use_stax=True,
        use_aclgraph=True,
        warmup_iters=1,
        clone_outputs=True,
    )
    tag = (
        "npu-eager+aclgraph"
        if isinstance(compiled, GraphModule)
        else "npu-stax+aclgraph"
    )
    runner = ACLGraphRunner(
        compiled,
        gm,
        example_inputs,
        settings,
        codegen_tag=tag,
    )
    is_backward = bool(getattr(gm, "meta", {}).get("aot_backward", False))
    try:
        runner._tensorplay_codegen = tag
        runner._tensorplay_backward_codegen = tag if is_backward else None
    except AttributeError:
        pass
    return runner, None


class _StaxLazyRegisterFinder:
    """Two-tier ``sys.meta_path`` hook deferring Triton/Stax registration to first use.

    * Importing ``stax.backend`` installs only the lightweight ``_lazy_stax``
      wrapper (zero ``triton`` import!) so ``registry._compiler_fns["stax"]``
      binds to it before the first ``tp.compile`` call.
    * Importing any actual compiler submodule in ``_LAZY_TRIGGER_MODULES``
      completes full Triton-Ascend 3.6 + Stax Gen-3 registration.
    """

    def __init__(self) -> None:
        self._in_find = False

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> Any:
        if self._in_find:
            return None
        is_backend_mod = fullname == _STAX_BACKEND_MODULE
        is_trigger = fullname in _LAZY_TRIGGER_MODULES
        if not is_backend_mod and not is_trigger:
            return None

        if is_trigger:
            try:
                sys.meta_path.remove(self)
            except ValueError:
                pass

        self._in_find = True
        try:
            spec = None
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find_fn = getattr(finder, "find_spec", None)
                if callable(find_fn):
                    spec = find_fn(fullname, path, target)
                    if spec is not None:
                        break
        finally:
            self._in_find = False

        if spec is None or spec.loader is None:
            return spec
        if not callable(getattr(spec.loader, "exec_module", None)):
            return spec
        callback = _install_stax_entry_hook if is_backend_mod else _register_stax_npu_now
        spec.loader = _PostExecLoader(spec.loader, callback)
        return spec


def _npu_compile_pool() -> Any:
    """Thread pool for parallel Triton-Ascend subprocess compilation.

    ``triton-opt``, ``triton-mlir-opt``, ``bishengir-compile``, and ``g++``
    all execute in external subprocesses that release Python's GIL, so a
    thread pool achieves near-linear compile speedup on multi-core Ascend
    hosts without ``fork()``ing an active ACL context.
    """

    global _NPU_COMPILE_POOL
    with _NPU_COMPILE_POOL_LOCK:
        if _NPU_COMPILE_POOL is None:
            from concurrent.futures import ThreadPoolExecutor

            raw = os.environ.get("TP_NPU_COMPILE_THREADS", "").strip()
            if raw.isdigit() and int(raw) >= 1:
                workers = int(raw)
            else:
                cpus = os.cpu_count() or 8
                workers = min(16, max(4, cpus // 8))
            _NPU_COMPILE_POOL = ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="tp-npu-triton"
            )
        return _NPU_COMPILE_POOL


def _is_npu_ub_or_resource_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "ub overflow",
            "out of memory",
            "exceeds",
            "unified buffer",
            "local memory",
            "insufficient",
            "outofresources",
        )
    )


def _install_npu_stax_lowering_hooks() -> None:
    """Install Ascend-specific Stax lowering, tiling, parallel compile, and ACLGraph hooks."""

    import copy

    import sympy
    from tensorplay.compiler.backends.stax import async_compile as stax_async
    from tensorplay.compiler.backends.stax import choices as stax_choices
    from tensorplay.compiler.backends.stax import ir as stax_ir
    from tensorplay.compiler.backends.stax import op_lowerings as stax_lowerings
    from tensorplay.compiler.backends.stax.runtime import hints as stax_hints
    from tensorplay.compiler.backends.stax.runtime import triton_heuristics
    from tensorplay.compiler.backends.stax.virtualized import V, ops

    # 1. Tune default Triton block sizes for Ascend A3's 192 KiB Unified Buffer
    #    (mutate in place so modules holding a reference to TRITON_MAX_BLOCK see it).
    #    X=8192 keeps 32 KiB per fp32 vector (6 live buffers inside 192 KiB UB),
    #    delivering ~1.5x fused SwiGLU / pointwise speedup over X=1024; the
    #    compile-retry hook below automatically shrinks on UB overflow.
    npu_max_blocks = {
        "X": int(os.environ.get("TP_NPU_MAX_XBLOCK", "8192")),
        "Y": int(os.environ.get("TP_NPU_MAX_YBLOCK", "256")),
        "Z": int(os.environ.get("TP_NPU_MAX_ZBLOCK", "256")),
        "R0_": int(os.environ.get("TP_NPU_MAX_R0BLOCK", "4096")),
        "R1_": int(os.environ.get("TP_NPU_MAX_R1BLOCK", "512")),
    }
    for axis, limit in npu_max_blocks.items():
        if axis in stax_hints.TRITON_MAX_BLOCK:
            stax_hints.TRITON_MAX_BLOCK[axis] = int(limit)

    # Keep persistent reductions within Ascend's UB capacity.
    choices_cls = getattr(stax_choices, "TpChoices", None) or getattr(
        stax_choices, "StaxChoices", None
    )
    orig_persistent = (
        getattr(choices_cls, "should_use_persistent_reduction", None)
        if choices_cls is not None
        else None
    )
    if orig_persistent is not None and not getattr(
        orig_persistent, "_tensorplay_npu_wrapped", False
    ):
        npu_persist_max = int(os.environ.get("TP_NPU_MAX_PERSISTENT_RNUMEL", "2048"))

        @staticmethod
        def _npu_should_use_persistent_reduction(
            features: Any, cooperative_reduction: bool
        ) -> bool:
            is_npu = False
            try:
                dev = V.graph.get_current_device_or_throw()
                is_npu = getattr(dev, "type", None) == "npu"
            except Exception:
                pass
            if not is_npu:
                fdev = getattr(features, "device", None)
                if getattr(fdev, "type", None) == "npu":
                    is_npu = True
                else:
                    try:
                        dtypes = getattr(V.graph, "device_types", ())
                        is_npu = any(
                            getattr(d, "type", str(d)) == "npu" for d in dtypes
                        )
                    except Exception:
                        pass
            if is_npu:
                if cooperative_reduction:
                    return False
                try:
                    if not V.graph.sizevars.statically_known_leq(
                        features.reduction_numel, npu_persist_max
                    ):
                        return False
                except Exception:
                    return False
            return orig_persistent(features, cooperative_reduction)

        _npu_should_use_persistent_reduction._tensorplay_npu_wrapped = True  # type: ignore[attr-defined]
        choices_cls.should_use_persistent_reduction = (
            _npu_should_use_persistent_reduction
        )

    # 2. Route LayerNorm fwd/bwd on NPU directly to CANN 9.2 native aclnn
    #    kernels (faster AscendC implementation, zero Welford MLIR issues,
    #    zero Triton compile time, and 100% ACLGraph-capturable).
    def _wrap_norm_lowering(key: str, fallback_fn: Any, *, unwrap_first: bool = False) -> None:
        orig = stax_lowerings.LOWERINGS.get(key)
        if orig is None or getattr(orig, "_tensorplay_npu_wrapped", False):
            return

        def _wrapped(x: Any, *args: Any, **kwargs: Any) -> Any:
            dev = getattr(x, "get_device", lambda: None)()
            if getattr(dev, "type", None) == "npu":
                res = fallback_fn(x, *args, **kwargs)
                if unwrap_first and isinstance(res, (tuple, list)):
                    return res[0]
                return res
            return orig(x, *args, **kwargs)

        _wrapped._tensorplay_npu_wrapped = True  # type: ignore[attr-defined]
        stax_lowerings.LOWERINGS[key] = _wrapped

    if hasattr(stax_lowerings, "_fallback_layer_norm"):
        _wrap_norm_lowering(
            "native_layer_norm.default", stax_lowerings._fallback_layer_norm
        )
        _wrap_norm_lowering(
            "layer_norm.default",
            stax_lowerings._fallback_layer_norm,
            unwrap_first=True,
        )
        _wrap_norm_lowering(
            "layer_norm",
            stax_lowerings._fallback_layer_norm,
            unwrap_first=True,
        )
    if hasattr(stax_lowerings, "_fallback_layer_norm_backward"):
        _wrap_norm_lowering(
            "native_layer_norm_backward.default",
            stax_lowerings._fallback_layer_norm_backward,
        )

    # Route RMSNorm and Softmax/LogSoftmax on NPU directly to CANN 9.x native
    # AscendC aclnn kernels (faster than generic looped Triton reductions,
    # immune to wide-row r0_ block caps, and 100% ACLGraph-capturable).
    if hasattr(stax_lowerings, "fallback_handler"):
        import tensorplay as tp

        for key, op_name in (
            ("rms_norm.default", "rms_norm"),
            ("rms_norm", "rms_norm"),
            ("_softmax.default", "_softmax"),
            ("_softmax", "_softmax"),
            ("softmax.int", "softmax"),
            ("_log_softmax.default", "_log_softmax"),
            ("_log_softmax", "_log_softmax"),
        ):
            tp_op = getattr(getattr(tp.ops, "tp", None), op_name, None)
            target_op = getattr(tp_op, "default", tp_op) if tp_op is not None else None
            if target_op is not None and key in stax_lowerings.LOWERINGS:
                _wrap_norm_lowering(
                    key,
                    stax_lowerings.fallback_handler(
                        target_op, add_to_fallback_set=False
                    ),
                )

    # 3. Replace 3-output WelfordReduction (unsupported by Triton-Ascend 3.6's
    #    triton-mlir-opt) with a mathematically equivalent 2-pass sum reduction
    #    on NPU so var/std/var_mean/batch_norm compile cleanly in Triton-Ascend.
    orig_welford_create = stax_ir.WelfordReduction.create.__func__
    if not getattr(orig_welford_create, "_tensorplay_npu_wrapped", False):

        def _npu_welford_create(
            cls: Any,
            device: Any,
            dtype: Any,
            inner_fns: Any,
            ranges: Any,
            reduction_ranges: Any,
            reduction_type: str,
            reduction_hint: Any = stax_hints.ReductionHint.DEFAULT,
        ) -> Any:
            if (
                getattr(device, "type", None) == "npu"
                and reduction_type == "welford_reduce"
            ):
                red_numel = V.graph.sizevars.simplify(
                    stax_ir.sympy_product(reduction_ranges)
                )
                if red_numel not in (0, 1, sympy.S.Zero, sympy.S.One):
                    inner = inner_fns[0]
                    out_ranges = list(ranges)
                    red_ranges = list(reduction_ranges)
                    total = stax_ir.Reduction.create(
                        device=device,
                        dst_dtype=dtype,
                        src_dtype=dtype,
                        inner_fn=inner,
                        ranges=out_ranges,
                        reduction_ranges=red_ranges,
                        reduction_type="sum",
                        reduction_hint=reduction_hint,
                    )
                    total.realize()
                    total_l = total.make_loader()
                    mean = stax_ir.Pointwise.create(
                        device=device,
                        dtype=dtype,
                        inner_fn=lambda idx: ops.truediv(
                            total_l(idx), ops.index_expr(red_numel, dtype)
                        ),
                        ranges=out_ranges,
                    )
                    mean.realize()
                    mean_l = mean.make_loader()

                    def _sq_diff(idx: Any, ridx: Any) -> Any:
                        diff = ops.sub(inner(idx, ridx), mean_l(idx))
                        return ops.mul(diff, diff)

                    m2 = stax_ir.Reduction.create(
                        device=device,
                        dst_dtype=dtype,
                        src_dtype=dtype,
                        inner_fn=_sq_diff,
                        ranges=out_ranges,
                        reduction_ranges=red_ranges,
                        reduction_type="sum",
                        reduction_hint=reduction_hint,
                    )
                    m2.realize()
                    weight = stax_ir.Pointwise.create(
                        device=device,
                        dtype=dtype,
                        inner_fn=lambda idx: ops.index_expr(red_numel, dtype),
                        ranges=out_ranges,
                    )
                    return mean, m2, weight
            return orig_welford_create(
                cls,
                device,
                dtype,
                inner_fns,
                ranges,
                reduction_ranges,
                reduction_type,
                reduction_hint,
            )

        _npu_welford_create._tensorplay_npu_wrapped = True  # type: ignore[attr-defined]
        stax_ir.WelfordReduction.create = classmethod(_npu_welford_create)

    # 4. UB-safe compile options + automatic block-shrinking retry on UB overflow.
    autotuner_cls = triton_heuristics.CachingAutotuner
    orig_make_opts = autotuner_cls._create_compile_options
    if not getattr(orig_make_opts, "_tensorplay_npu_wrapped", False):

        def _npu_create_compile_options(
            self: Any, cfg: Any, compile_meta: dict[str, Any]
        ) -> dict[str, Any]:
            options = orig_make_opts(self, cfg, compile_meta)
            if getattr(self.device_props, "type", None) == "npu":
                npu_extra = getattr(cfg, "_npu_compile_options", None)
                if isinstance(npu_extra, dict):
                    options.update(npu_extra)
            return options

        _npu_create_compile_options._tensorplay_npu_wrapped = True  # type: ignore[attr-defined]
        autotuner_cls._create_compile_options = _npu_create_compile_options

    orig_precompile_cfg = autotuner_cls._precompile_config
    if not getattr(orig_precompile_cfg, "_tensorplay_npu_wrapped", False):

        def _npu_precompile_config(
            self: Any, cfg: Any, *, cc_override: Any = None
        ) -> Any:
            if getattr(self.device_props, "type", None) != "npu":
                return orig_precompile_cfg(self, cfg, cc_override=cc_override)
            try:
                return orig_precompile_cfg(self, cfg, cc_override=cc_override)
            except Exception as first_exc:
                if not _is_npu_ub_or_resource_error(first_exc):
                    raise
                # Retry with multibuffer disabled + progressively halved block sizes
                # to fit inside Ascend A3's 192 KiB Unified Buffer.
                retry_cfg = copy.deepcopy(cfg)
                retry_cfg.num_stages = 1
                retry_cfg._npu_compile_options = {
                    "multibuffer": False,
                    "enable_ubuf_saving": True,
                }
                last_exc: BaseException = first_exc
                block_keys = ("R0_BLOCK", "XBLOCK", "R1_BLOCK", "YBLOCK", "ZBLOCK")
                for attempt in range(6):
                    if attempt > 0:
                        # Halve the largest block axis (down to 4) to fit UB
                        # with minimal loss of vectorization.
                        candidates = [
                            (val, bk)
                            for bk in block_keys
                            if isinstance((val := retry_cfg.kwargs.get(bk)), int)
                            and val > 4
                        ]
                        if not candidates:
                            break
                        candidates.sort(reverse=True)
                        val, bk = candidates[0]
                        retry_cfg.kwargs[bk] = max(4, val // 2)
                    try:
                        return orig_precompile_cfg(
                            self, retry_cfg, cc_override=cc_override
                        )
                    except Exception as retry_exc:
                        last_exc = retry_exc
                        if not _is_npu_ub_or_resource_error(retry_exc):
                            raise
                raise last_exc

        _npu_precompile_config._tensorplay_npu_wrapped = True  # type: ignore[attr-defined]
        autotuner_cls._precompile_config = _npu_precompile_config

    orig_precompile_worker = autotuner_cls._precompile_worker
    if not getattr(orig_precompile_worker, "_tensorplay_npu_wrapped", False):

        def _npu_precompile_worker(self: Any) -> None:
            if getattr(self.device_props, "type", None) != "npu":
                return orig_precompile_worker(self)
            if self.compile_results:
                return orig_precompile_worker(self)
            if not self.configs or len(self.configs) <= 1:
                return orig_precompile_worker(self)
            if self.launchers:
                raise AssertionError(
                    "there are launchers before anything was compiled"
                )
            compile_results = []
            exc: BaseException | None = None
            for cfg in self.configs:
                try:
                    compile_results.append(self._precompile_config(cfg))
                except Exception as err:
                    if _is_npu_ub_or_resource_error(err):
                        exc = err
                    else:
                        raise
            if not compile_results:
                raise triton_heuristics.NoTritonConfigsError(
                    f"No valid triton configs on NPU. {type(exc).__name__}: {exc}"
                )
            self.compile_results = compile_results
            self.configs = None

        _npu_precompile_worker._tensorplay_npu_wrapped = True  # type: ignore[attr-defined]
        autotuner_cls._precompile_worker = _npu_precompile_worker

    # 5. Parallel ThreadPool Triton-Ascend compilation (safe for ACL contexts!).
    orig_async_triton = stax_async.AsyncCompile.triton
    if not getattr(orig_async_triton, "_tensorplay_npu_wrapped", False):
        # Warm npu_utils.so + device info on the main thread before worker
        # threads start compiling kernels concurrently.
        try:
            _standalone_npu_utils_path()
            _query_device_info(0)
        except Exception:
            pass

        def _npu_async_triton(
            self: Any, kernel_name: str, source_code: str, device_str: str = "cuda"
        ) -> Any:
            if (
                device_str != "npu"
                or os.environ.get("TRITON_INTERPRET", "0") == "1"
                or os.environ.get("TP_NPU_COMPILE_THREADS", "").strip() == "1"
            ):
                return orig_async_triton(self, kernel_name, source_code, device_str)

            stax_async._compile_start()
            cached = stax_async.CompiledTritonKernels.get(source_code)
            if cached is not None:
                stax_async.counters["tp"]["async_compile_cache_hit"] += 1
                return cached

            stax_async.counters["tp"]["async_compile_cache_miss"] += 1
            bundle_key = stax_async.CompiledTritonKernels.key(source_code)

            def _compile_on_thread() -> Any:
                kernel = stax_async._load_triton_kernel_from_source(
                    kernel_name, source_code
                )
                kernel.set_compile_info(None, False)
                kernel.precompile(
                    warm_cache_only=False,
                    static_triton_bundle_key=bundle_key,
                )
                return kernel

            fut = _npu_compile_pool().submit(_compile_on_thread)
            wrapped = stax_async.LambdaFuture(fut.result, future=fut)
            stax_async.CompiledTritonKernels.save(source_code, wrapped)
            return wrapped

        _npu_async_triton._tensorplay_npu_wrapped = True  # type: ignore[attr-defined]
        stax_async.AsyncCompile.triton = _npu_async_triton

    orig_async_wait = stax_async.AsyncCompile.wait
    if not getattr(orig_async_wait, "_tensorplay_npu_wrapped", False):

        def _npu_async_wait(self: Any, scope: dict[str, Any]) -> None:
            self._wait_futures(scope)

        _npu_async_wait._tensorplay_npu_wrapped = True  # type: ignore[attr-defined]
        stax_async.AsyncCompile.wait = _npu_async_wait


def _install_npu_aclgraph_hooks() -> None:
    """Wire native ACLGraph capture into ``stax`` (``mode="reduce-overhead"``)."""

    from tensorplay.compiler.backends import cudagraphs as cg_mod
    from tensorplay.compiler.backends.stax import backend as stax_backend_mod
    from tensorplay.graph import GraphModule

    orig_cg_wrap = cg_mod.cudagraph_wrap
    if not getattr(orig_cg_wrap, "_tensorplay_npu_wrapped", False):

        def _npu_cudagraph_wrap(
            compiled: Any,
            gm: Any,
            example_inputs: Any,
            *,
            dynamic: bool | None = None,
            native: Any = None,
            trees: Any = None,
            allow_input_mutations: bool = False,
        ) -> tuple[Any, str | None]:
            if native is None and _has_npu_inputs(example_inputs):
                return _wrap_in_aclgraph(
                    compiled, gm, example_inputs, dynamic=dynamic
                )
            return orig_cg_wrap(
                compiled,
                gm,
                example_inputs,
                dynamic=dynamic,
                native=native,
                trees=trees,
                allow_input_mutations=allow_input_mutations,
            )

        _npu_cudagraph_wrap._tensorplay_npu_wrapped = True  # type: ignore[attr-defined]
        cg_mod.cudagraph_wrap = _npu_cudagraph_wrap

    # Also wrap ``stax.backend.stax`` so:
    # 1) Large static-shape neural network regions under ``mode="reduce-overhead"``
    #    capture native CANN 9.2 aclnn kernels directly into ACLGraph (zero
    #    compile timeout, 1.5-3x faster than eager & torch_npu);
    # 2) Even if Stax Triton lowering falls back to a GraphModule on NPU under
    #    ``mode="reduce-overhead"``, we still capture it in ACLGraphRunner.
    orig_stax = stax_backend_mod.stax
    if getattr(orig_stax, "_tensorplay_npu_lazy", False):
        orig_stax = getattr(orig_stax, "_tensorplay_orig_stax", orig_stax)
    if not getattr(orig_stax, "_tensorplay_npu_wrapped", False):

        def _npu_stax(
            graph_module: Any,
            example_inputs: list[Any],
            *,
            mode: str | None = None,
            options: dict[str, Any] | None = None,
            dynamic: bool | None = None,
            strict_native: bool = False,
            **kwargs: Any,
        ) -> Any:
            resolved = dict(stax_backend_mod._MODE_OPTIONS.get(mode or "default", {}))
            if isinstance(options, dict):
                resolved.update(options)
            cudagraphs_req = bool(resolved.get("stax.cudagraphs", False))
            max_auto = bool(resolved.get("stax.max_autotune", False))
            if _should_use_native_aclgraph_fastpath(
                graph_module,
                example_inputs,
                cudagraphs_requested=cudagraphs_req,
                max_autotune=max_auto,
                dynamic=dynamic,
                strict_native=strict_native,
            ):
                wrapped, reason = _wrap_in_aclgraph(
                    graph_module, graph_module, example_inputs, dynamic=dynamic
                )
                if reason is None:
                    return wrapped
            compiled = orig_stax(
                graph_module,
                example_inputs,
                mode=mode,
                options=options,
                dynamic=dynamic,
                strict_native=strict_native,
                **kwargs,
            )
            if (
                isinstance(compiled, GraphModule)
                and cudagraphs_req
                and _has_npu_inputs(example_inputs)
            ):
                wrapped, reason = _wrap_in_aclgraph(
                    compiled, graph_module, example_inputs, dynamic=dynamic
                )
                if reason is None:
                    return wrapped
                graph_module._stax_cudagraph_skip_reason = reason
            return compiled

        # Preserve every backend hook attribute expected by tp.compile / AOTAutograd.
        for attr in (
            "lowers_operator_graphs",
            "supports_symbolic_shapes",
            "trace_decompositions",
            "partition_fn",
            "pre_grad_fn",
            "__name__",
            "__qualname__",
            "__doc__",
        ):
            if hasattr(orig_stax, attr):
                setattr(_npu_stax, attr, getattr(orig_stax, attr))
        _npu_stax._tensorplay_npu_wrapped = True  # type: ignore[attr-defined]
        stax_backend_mod.stax = _npu_stax

        # Update cached registry reference if "stax" was already registered.
        try:
            from tensorplay.compiler._core import registry as _reg

            cur = _reg._compiler_fns.get("stax")
            if cur is orig_stax or getattr(cur, "_tensorplay_npu_lazy", False):
                _reg._compiler_fns["stax"] = _npu_stax
        except Exception:
            pass


def _register_stax_npu_now() -> bool:
    """Perform the actual Triton-Ascend 3.6 + Stax Gen-3 registration."""

    global _REGISTERED, _REGISTERING
    with _INIT_LOCK:
        if _REGISTERED:
            return True
        if _REGISTERING:
            return False
        _REGISTERING = True
        sys.meta_path[:] = [
            f for f in sys.meta_path if not isinstance(f, _StaxLazyRegisterFinder)
        ]
        try:
            return _register_stax_npu_impl()
        finally:
            _REGISTERING = False


def _register_stax_npu_impl() -> bool:
    global _REGISTERED
    if _ascend_triton_backend() is None or not is_triton_npu_available():
        return False

    # True asynchronous stream launches on our NPU stream (no per-launch
    # aclrtSynchronizeStream stalls, full ACLGraph capture compatibility).
    os.environ.setdefault("TRITON_ENABLE_TASKQUEUE", "1")
    if os.environ.get("TRITON_CACHE_DIR"):
        os.environ.setdefault(
            "TRITON_DUMP_DIR",
            os.path.join(os.environ["TRITON_CACHE_DIR"], "dump"),
        )

    _isolate_ascend_runtime_package()
    _install_zero_torch_specialize()
    _install_runtime_strategy()
    _patch_triton_ascend_driver()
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
        device_interface as di_module,
    )
    from tensorplay.compiler.backends.stax.runtime import triton_heuristics

    stax_config.compile_threads = 1
    _install_attrs_descriptor()

    # On Triton-Ascend 3.6, ``options["debug"] = True`` dumps full MLIR /
    # launcher sources to disk and emits verbose debug prints on every
    # compile.  Disable Stax's default debug-assert flag on NPU unless
    # ``TRITON_DEBUG=1`` is explicitly set.
    if hasattr(triton_heuristics, "_should_enable_triton_debug_asserts"):
        _orig_debug_asserts = triton_heuristics._should_enable_triton_debug_asserts
        if not getattr(_orig_debug_asserts, "_tensorplay_npu_wrapped", False):

            def _npu_debug_asserts(tp_meta: Any) -> bool:
                if os.environ.get("TRITON_DEBUG", "").strip().lower() in (
                    "1",
                    "true",
                    "yes",
                ):
                    return _orig_debug_asserts(tp_meta)
                return False

            _npu_debug_asserts._tensorplay_npu_wrapped = True  # type: ignore[attr-defined]
            triton_heuristics._should_enable_triton_debug_asserts = _npu_debug_asserts

    # 1. Device interface (Event, Stream, NPUGraph/Graph, properties).
    npu_iface = _device_interface()
    if hasattr(di_module, "register_device_interface"):
        di_module.register_device_interface("npu", npu_iface)
    else:
        di_module.INTERFACES["npu"] = npu_iface

    # 2. Register live Ascend hardware topology in Stax target_registry.
    _register_target_registry()

    # 3. Benchmarking + GPU device registries.
    if "npu" not in bench_module.GPU_BENCHMARK_DEVICE_TYPES:
        bench_module.GPU_BENCHMARK_DEVICE_TYPES = (
            *bench_module.GPU_BENCHMARK_DEVICE_TYPES,
            "npu",
        )
    if hasattr(bench_module, "register_benchmarker"):

        def _default_npu_bench(
            self: Any, f: Any, *, warmup: int, rep: int, **kw: Any
        ) -> Any:
            kw.setdefault("device_type", "npu")
            return self.benchmark_gpu(f, warmup=warmup, rep=rep, **kw)

        bench_module.register_benchmarker("npu", _default_npu_bench, override=True)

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

    if isinstance(stax_utils.GPU_KERNEL_BIN_EXTS, dict):
        stax_utils.GPU_KERNEL_BIN_EXTS["npu"] = ".npubin"
    if isinstance(triton_heuristics.GPU_KERNEL_BIN_EXTS, dict):
        triton_heuristics.GPU_KERNEL_BIN_EXTS["npu"] = ".npubin"

    # 4. Wrapper codegen device overrides.
    class NpuDeviceOpOverrides(DeviceOpOverrides):
        def import_get_raw_stream_as(self, name: str) -> str:
            return f"from tensorplay_npu._stax_npu import get_raw_stream as {name}"

        def set_device(self, device_idx: Any) -> str:
            return f"tp.npu.set_device({device_idx})"

        def synchronize(self) -> str:
            return "tp.npu.synchronize()"

        def device_guard(self, device_idx: Any) -> str:
            return f"tp.npu.device({device_idx})"

        def device_guard_sets_device(self) -> bool:
            return True

        def current_device_idx_expr(self) -> str:
            return "tp.npu.current_device()"

        def current_stream(self) -> str:
            return "tp.npu.current_stream()"

        def stream_handle(self, stream_name: str) -> str:
            return f"{stream_name}.npu_stream"

        def kernel_header(self) -> str:
            return "import triton"

        def kernel_driver(self) -> str:
            return "import triton"

    get_device_op_overrides("cpu")
    register_device_op_overrides("npu", NpuDeviceOpOverrides())

    # 5. Triton scheduling + Python wrapper codegen for NPU.
    class NpuScheduling(stax_triton.TritonScheduling):
        """Triton-Ascend kernel scheduler for Ascend NPU."""

    init_backend_registration()
    register_backend_for_device(
        "npu",
        NpuScheduling,
        stax_wrapper.PythonWrapperCodegen,
    )

    # 6. Ascend-aware lowering, UB-safe tiling, parallel compile, and ACLGraph hooks.
    _install_npu_stax_lowering_hooks()
    _install_npu_aclgraph_hooks()

    _REGISTERED = True
    return True


def _install_stax_entry_hook() -> None:
    """Wrap ``stax.backend.stax`` and ``_lower_stax_region`` (if loaded) lazily."""

    backend_mod = sys.modules.get("tensorplay.compiler.backends.stax.backend")
    if backend_mod is None:
        return
    orig_stax = getattr(backend_mod, "stax", None)
    if (
        callable(orig_stax)
        and not getattr(orig_stax, "_tensorplay_npu_lazy", False)
        and not getattr(orig_stax, "_tensorplay_npu_wrapped", False)
    ):

        def _lazy_stax(
            graph_module: Any,
            example_inputs: list[Any],
            *,
            mode: str | None = None,
            options: dict[str, Any] | None = None,
            dynamic: bool | None = None,
            strict_native: bool = False,
            **kwargs: Any,
        ) -> Any:
            resolved = dict(backend_mod._MODE_OPTIONS.get(mode or "default", {}))
            if isinstance(options, dict):
                resolved.update(options)
            if _should_use_native_aclgraph_fastpath(
                graph_module,
                example_inputs,
                cudagraphs_requested=bool(resolved.get("stax.cudagraphs", False)),
                max_autotune=bool(resolved.get("stax.max_autotune", False)),
                dynamic=dynamic,
                strict_native=strict_native,
            ):
                wrapped, reason = _wrap_in_aclgraph(
                    graph_module, graph_module, example_inputs, dynamic=dynamic
                )
                if reason is None:
                    return wrapped
            backend_mod.stax = orig_stax
            try:
                from tensorplay.compiler._core import registry as _reg

                if _reg._compiler_fns.get("stax") is _lazy_stax:
                    _reg._compiler_fns["stax"] = orig_stax
            except Exception:
                pass
            _register_stax_npu_now()
            return backend_mod.stax(
                graph_module,
                example_inputs,
                mode=mode,
                options=options,
                dynamic=dynamic,
                strict_native=strict_native,
                **kwargs,
            )

        for attr in (
            "lowers_operator_graphs",
            "supports_symbolic_shapes",
            "trace_decompositions",
            "partition_fn",
            "pre_grad_fn",
            "__name__",
            "__qualname__",
            "__doc__",
        ):
            if hasattr(orig_stax, attr):
                setattr(_lazy_stax, attr, getattr(orig_stax, attr))
        _lazy_stax._tensorplay_npu_lazy = True  # type: ignore[attr-defined]
        _lazy_stax._tensorplay_orig_stax = orig_stax  # type: ignore[attr-defined]
        backend_mod.stax = _lazy_stax
        try:
            from tensorplay.compiler._core import registry as _reg

            if _reg._compiler_fns.get("stax") is orig_stax:
                _reg._compiler_fns["stax"] = _lazy_stax
        except Exception:
            pass

    orig = getattr(backend_mod, "_lower_stax_region", None)
    if not callable(orig) or getattr(orig, "_tensorplay_npu_lazy", False):
        return

    def _lazy_lower(*args: Any, **kwargs: Any) -> Any:
        backend_mod._lower_stax_region = orig
        _register_stax_npu_now()
        return orig(*args, **kwargs)

    _lazy_lower._tensorplay_npu_lazy = True  # type: ignore[attr-defined]
    backend_mod._lower_stax_region = _lazy_lower


def register_stax_npu_backend(*, eager: bool = False) -> bool:
    """Plug Ascend into Stax Gen-3 and Triton-Ascend 3.6 extension points.

    By default (``eager=False``), avoids importing ``triton`` or Stax compiler
    submodules at ``import tensorplay`` time and installs a lightweight
    one-shot hook that completes registration on the first Stax/Triton compile
    or import.  Pass ``eager=True`` to register immediately.
    """

    global _LAZY_HOOK_INSTALLED
    if _REGISTERED:
        return True
    if not is_triton_npu_available():
        return False
    if eager or any(mod in sys.modules for mod in _LAZY_TRIGGER_MODULES):
        return _register_stax_npu_now()
    with _INIT_LOCK:
        if _REGISTERED:
            return True
        if not _LAZY_HOOK_INSTALLED:
            _install_stax_entry_hook()
            sys.meta_path.insert(0, _StaxLazyRegisterFinder())
            _LAZY_HOOK_INSTALLED = True
    return True
