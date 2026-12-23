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
import hashlib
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


def ascend_home() -> str:
    """Root of the CANN toolkit the backend builds against."""
    return (
        os.environ.get("ASCEND_TOOLKIT_HOME")
        or os.environ.get("ASCEND_HOME_PATH")
        or "/usr/local/Ascend/cann-8.5.0"
    )


def available() -> bool:
    return os.path.isfile(os.path.join(ascend_home(), "include", "acl", "acl.h"))


def require_toolkit() -> None:
    home = ascend_home()
    if not available():
        raise RuntimeError(
            f"CANN toolkit not found under {home}: missing include/acl/acl.h. "
            "Source the toolkit environment or set ASCEND_TOOLKIT_HOME."
        )


def bisheng() -> str:
    """Locate the AscendC device compiler.

    ``BISHENG`` wins, then the toolkit's own layouts, then ``PATH``.  Failing
    here is better than failing halfway through a build.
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


_SOC_ARCHES = {
    "910": "dav-2201",
    "950": "dav-3510",
}


def _arch_from_soc(value: str) -> str:
    normalized = value.lower()
    for marker, arch in _SOC_ARCHES.items():
        if marker in normalized:
            return arch
    raise ValueError(
        f"cannot map SoC {value!r} to a dav architecture; "
        "set TP_NPU_ARCH explicitly (for example dav-2201)"
    )


def arch() -> str:
    """``--npu-arch`` value for the current target.

    ``TP_NPU_ARCH`` / ``TORCH_NPU_ARCH`` (``dav-2201``) wins; otherwise the
    SoC named by ``ASCEND_SOC_VERSION`` is mapped (910 -> ``dav-2201``,
    950 -> ``dav-3510``).  There is no fat binary on Ascend, so an unknown
    target is an error, not a default.
    """
    for variable in ("TP_NPU_ARCH", "TORCH_NPU_ARCH"):
        value = os.environ.get(variable)
        if value:
            value = value.strip()
            if not value.startswith("dav-"):
                raise ValueError(f"{variable} must look like 'dav-2201', got {value!r}")
            return value
    soc = os.environ.get("ASCEND_SOC_VERSION")
    if soc:
        return _arch_from_soc(soc)
    raise RuntimeError(
        "cannot determine the NPU architecture: set TP_NPU_ARCH=dav-2201 "
        "(or ASCEND_SOC_VERSION=Ascend910B4) before building .asc sources"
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
    """Directories where an installed CANN custom-op package keeps ``aclnn``.

    The custom-op project installs under ``opp/vendors/<vendor>/op_api/lib``;
    both the toolkit root and ``ASCEND_CUSTOM_OPP_PATH`` contribute.
    """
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
    return max(1, min(os.cpu_count() or 1, 16))


def _key(sources: Sequence[str], flags: str, headers: Sequence[str]) -> str:
    digest = hashlib.sha256()
    digest.update(flags.encode())
    for path in headers:
        digest.update(path.encode())
        with open(path, "rb") as handle:
            digest.update(handle.read())
    for path in sources:
        digest.update(path.encode())
        with open(path, "rb") as handle:
            digest.update(handle.read())
    return digest.hexdigest()[:16]


def _object_key(path: str, flags: str, headers: Sequence[str]) -> str:
    digest = hashlib.sha256()
    digest.update(flags.encode())
    for header in headers:
        digest.update(header.encode())
        with open(header, "rb") as handle:
            digest.update(handle.read())
    digest.update(path.encode())
    with open(path, "rb") as handle:
        digest.update(handle.read())
    return digest.hexdigest()[:16]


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

    return cpp_extension.load(
        name,
        sources,
        extra_cflags=["-O3", "-DNDEBUG", "-Wno-deprecated-declarations"],
        extra_include_paths=[_CSRC],
        verbose=verbose,
        # The backend is a plain shared library reached through ctypes, not an
        # importable Python module, so it needs no ``PyInit_`` entry point.
        is_python_module=False,
    )
