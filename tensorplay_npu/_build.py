"""Build and load the native Ascend backend.

The backend itself is host-only: operators are calls into the CANN operator
library (``aclnn``), so no device translation unit ships with the package.
Custom AscendC kernels are a separate story handled by
:mod:`tensorplay_npu.utils.cpp_extension`, which compiles ``.asc`` sources
with ``bisheng``.

Everything path- and flag-related lives here so the backend build,
``AscendExtension`` and the JIT all resolve the toolkit the same way.
"""

from __future__ import annotations

import ctypes
import glob
import inspect
import os
import shutil
import threading
from collections.abc import Sequence

__all__ = [
    "arch",
    "ascend_home",
    "available",
    "bisheng",
    "build",
    "custom_op_dirs",
    "include_dirs",
    "library_dirs",
    "link_flags",
    "link_libraries",
]

_LOADED: dict[str, ctypes.CDLL] = {}
_LOCK = threading.Lock()

_C_SRC = os.path.dirname(os.path.abspath(__file__))
_CSRC = os.path.join(_C_SRC, "csrc")

_LIBRARIES = ("ascendcl", "nnopbase", "opapi", "p10", "dl")

_PCH_HEADERS = (
    "<algorithm>",
    "<cmath>",
    "<cstdint>",
    "<cstring>",
    "<limits>",
    "<memory>",
    "<mutex>",
    "<optional>",
    "<string>",
    "<tuple>",
    "<utility>",
    "<vector>",
    "<acl/acl.h>",
    "<aclnn/aclnn_base.h>",
    "Tensor.h",
    "Dispatcher.h",
    "tensorplay/ops/KernelSignatures.h",
    "AscendRuntime.h",
    "AscendTensor.h",
    "AscendOpApi.h",
)


def _has_acl_header(root: str) -> bool:
    return bool(root) and os.path.isfile(os.path.join(root, "include", "acl", "acl.h"))


def ascend_home() -> str:
    """Root of the CANN toolkit the backend builds against.

    Checks ``ASCEND_TOOLKIT_HOME`` and ``ASCEND_HOME_PATH`` first, then probes
    standard CANN install locations (preferring ``ascend-toolkit/latest``,
    ``/usr/local/Ascend/cann``, and newest ``/usr/local/Ascend/cann-*``).
    """
    for var in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"):
        val = os.environ.get(var)
        if val:
            return val

    candidates: list[str] = [
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/cann",
    ]
    candidates.extend(sorted(glob.glob("/usr/local/Ascend/cann-*"), reverse=True))
    for candidate in candidates:
        if _has_acl_header(candidate):
            return candidate
    for candidate in candidates:
        if os.path.isdir(candidate):
            return candidate
    return "/usr/local/Ascend/ascend-toolkit/latest"


def available() -> bool:
    return _has_acl_header(ascend_home())


def require_toolkit() -> None:
    home = ascend_home()
    if not available():
        raise RuntimeError(
            f"CANN toolkit not found under {home}: missing include/acl/acl.h. "
            "Source the toolkit environment or set ASCEND_TOOLKIT_HOME."
        )


def bisheng() -> str:
    """Locate the AscendC device compiler.

    ``BISHENG`` wins, then the toolkit's own layouts, then ``PATH``.
    """
    explicit = os.environ.get("BISHENG")
    if explicit:
        path = os.path.abspath(os.path.expanduser(explicit))
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
        raise RuntimeError(f"BISHENG={explicit!r} is not an executable file")
    for candidate in (
        os.path.join(ascend_home(), "compiler", "bisheng", "bin", "bisheng"),
        os.path.join(ascend_home(), "compiler", "ccec_compiler", "bin", "bisheng"),
        os.path.join(ascend_home(), "bin", "bisheng"),
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    found = shutil.which("bisheng")
    if found:
        return found
    raise RuntimeError(
        "cannot find bisheng; source the CANN environment, set BISHENG, "
        "or install the toolkit's compiler component"
    )


# Ordered from most specific to general so A3 / 910C (Ascend910_9382, 910_93)
# maps cleanly alongside 910B, 950, and 310P/310B.
_SOC_ARCHES = (
    ("910_93", "dav-2201"),
    ("910c", "dav-2201"),
    ("910", "dav-2201"),
    ("950", "dav-3510"),
    ("310p", "dav-2001"),
    ("310b", "dav-2001"),
)


def _arch_from_soc(value: str) -> str:
    normalized = value.strip().lower()
    for marker, target in _SOC_ARCHES:
        if marker in normalized:
            return target
    raise ValueError(
        f"cannot map SoC {value!r} to a dav architecture; "
        "set TP_NPU_ARCH explicitly (for example dav-2201)"
    )


def _detect_live_soc() -> str:
    try:
        from . import _library, is_loaded

        if is_loaded():
            raw = _library().tp_npu_device_name()
            if raw:
                return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    except Exception:
        pass
    return ""


def arch() -> str:
    """``--npu-arch`` value for the current target.

    Resolution order: ``TP_NPU_ARCH`` / ``TORCH_NPU_ARCH``, ``ASCEND_SOC_VERSION``,
    then the live device's reported SoC name (e.g. ``Ascend910_9382`` -> ``dav-2201``).
    """
    for variable in ("TP_NPU_ARCH", "TORCH_NPU_ARCH"):
        value = os.environ.get(variable)
        if value:
            value = value.strip()
            if not value.startswith("dav-"):
                raise ValueError(f"{variable} must look like 'dav-2201', got {value!r}")
            return value
    soc = os.environ.get("ASCEND_SOC_VERSION") or _detect_live_soc()
    if soc:
        return _arch_from_soc(soc)
    raise RuntimeError(
        "cannot determine the NPU architecture: set TP_NPU_ARCH=dav-2201 "
        "(or ASCEND_SOC_VERSION=Ascend910_9382) before building .asc sources"
    )


def include_dirs(extra: Sequence[str] = ()) -> list[str]:
    from tensorplay.utils import cpp_extension as tp_ext

    home = ascend_home()
    paths = [os.path.abspath(path) for path in extra]
    for path in (
        os.path.join(home, "include"),
        os.path.join(home, "include", "acl"),
        os.path.join(home, "include", "aclnnop"),
        _CSRC,
    ):
        if path not in paths:
            paths.append(path)
    for path in tp_ext.include_paths():
        if path not in paths:
            paths.append(path)
    return paths


def library_dirs(extra: Sequence[str] = ()) -> list[str]:
    from tensorplay.utils import cpp_extension as tp_ext

    home = ascend_home()
    paths = [os.path.abspath(path) for path in extra]
    for path in (os.path.join(home, "lib64"), os.path.join(home, "lib")):
        if os.path.isdir(path) and path not in paths:
            paths.append(path)
    for path in tp_ext.library_paths():
        if path not in paths:
            paths.append(path)
    return paths


def link_libraries() -> list[str]:
    return list(_LIBRARIES)


def link_flags(
    extra_libraries: Sequence[str] = (),
    extra_dirs: Sequence[str] = (),
    extra: Sequence[str] = (),
    rpath: bool = True,
) -> list[str]:
    dirs = library_dirs(extra_dirs)
    libraries = link_libraries()
    for library in extra_libraries:
        if library not in libraries:
            libraries.append(library)
    flags = [f"-L{path}" for path in dirs]
    flags.append("-Wl,--disable-new-dtags")
    if rpath:
        flags.extend(f"-Wl,-rpath,{path}" for path in dirs)
    flags.extend(f"-l{library}" for library in libraries)
    flags.extend(extra)
    return flags


def custom_op_dirs() -> list[str]:
    """Directories where an installed CANN custom-op package keeps ``aclnn``."""
    roots = [ascend_home()]
    for entry in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":"):
        if entry:
            roots.append(entry)
    dirs: list[str] = []
    for root in roots:
        for pattern in (
            os.path.join(root, "opp", "vendors", "*", "op_api", "lib"),
            os.path.join(root, "vendors", "*", "op_api", "lib"),
        ):
            for path in sorted(glob.glob(pattern)):
                if os.path.isdir(path) and path not in dirs:
                    dirs.append(path)
    return dirs


def _host_compiler() -> str:
    from tensorplay.compiler.backends.stax.cpp_builder import get_cpp_compiler

    compiler = os.environ.get("CXX") or get_cpp_compiler()
    if not compiler:
        raise RuntimeError("no C++ compiler found (set CXX or install g++/clang++)")
    return compiler


def _cache_root() -> str:
    base = os.environ.get("TENSORPLAY_EXTENSIONS_DIR")
    if base:
        return base
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    return os.path.join(cache, "tensorplay_extensions")


def _jobs() -> int:
    value = os.environ.get("MAX_JOBS")
    if value and value.isdigit() and int(value) > 0:
        return int(value)
    return max(1, min(os.cpu_count() or 1, 128))


def build(name: str = "tensorplay_npu", verbose: bool = False) -> ctypes.CDLL:
    """Compile every native source and load the backend."""
    require_toolkit()
    from .utils import cpp_extension

    sources = sorted(
        os.path.join(_CSRC, entry)
        for entry in os.listdir(_CSRC)
        if entry.endswith(".cpp")
    )
    if not sources:
        raise RuntimeError("no native sources found")

    fast_build = os.environ.get("TP_NPU_FAST_BUILD", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    opt_flag = os.environ.get("TP_NPU_OPT_LEVEL") or ("-O1" if fast_build else "-O3")
    cflags = [opt_flag, "-DNDEBUG", "-Wno-deprecated-declarations"]

    kwargs: dict = {
        "extra_cflags": cflags,
        "extra_include_paths": [_CSRC],
        "verbose": verbose,
        "is_python_module": False,
    }
    if "pch_headers" in inspect.signature(cpp_extension.load).parameters:
        kwargs["pch_headers"] = _PCH_HEADERS

    return cpp_extension.load(name, sources, **kwargs)
