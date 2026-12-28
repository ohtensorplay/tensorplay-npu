"""Custom C++ and AscendC (``.asc``) extensions for TensorPlay on NPU.

The NPU backend itself only consumes the CANN operator library; this module
is how a *new* operator gets built:

* :class:`AscendExtension` + :class:`BuildExtension` -- ``setup.py`` builds.
  ``.asc`` sources go through ``bisheng -x asc --npu-arch=dav-XXXX``, ``.cpp``
  through the host compiler, and the final link runs under ``bisheng`` so
  device images are registered in the shared object.
* :func:`load` / :func:`load_inline` -- JIT builds with per-object caching,
  automatic ``ccache`` / fast-linker (``mold`` / ``lld`` / ``gold``) support,
  and optional precompiled headers (``pch_headers``).  Objects rebuild only
  when the source, a header named by its depfile, the PCH, the flags or the
  compiler changed.
* :func:`resolve_symbol` -- resolve a symbol from a loaded extension,
  including ``aclnn<Op>`` entry points from custom operator packages.

Ascend has no fat binary: ``--npu-arch`` names one SoC generation
(``dav-2201`` for 910B/910C/A3 ``Ascend910_93*``, ``dav-3510`` for 950).
When ``TP_NPU_ARCH`` and ``ASCEND_SOC_VERSION`` are unset, the target is
auto-detected from the live Ascend device via ``aclrtGetSocName``.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .. import _build

try:  # setup.py builds have setuptools; a runtime-only install may not.
    from setuptools.command.build_ext import build_ext as _build_ext_base
except ImportError:  # pragma: no cover - exercised only without setuptools
    _build_ext_base = object

__all__ = [
    "AscendExtension",
    "BuildExtension",
    "NpuExtension",
    "include_paths",
    "library_paths",
    "load",
    "load_inline",
    "resolve_npu_arch",
    "resolve_symbol",
]

_DEVICE_SUFFIXES = (".asc",)
_HOST_SUFFIXES = (".cpp", ".cc", ".cxx")
_LOADED: dict[str, object] = {}
_LOCK = threading.RLock()

_LIVE_SOC_ARCH_MAP = (
    ("910_93", "dav-2201"),
    ("910c", "dav-2201"),
    ("910b", "dav-2201"),
    ("910", "dav-2201"),
    ("950", "dav-3510"),
    ("310p", "dav-2001"),
    ("310b", "dav-2201"),
)


# ---------------------------------------------------------------------------
# Architecture auto-detection & toolchain
# ---------------------------------------------------------------------------


def _env_disabled(name: str) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return raw in ("0", "false", "no", "off")


def _env_enabled(name: str) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _soc_to_dav_arch(soc: str) -> str:
    normalized = soc.strip().lower()
    for marker, dav_arch in _LIVE_SOC_ARCH_MAP:
        if marker in normalized:
            return dav_arch
    raise ValueError(
        f"cannot map Ascend SoC {soc!r} to a dav architecture; "
        "set TP_NPU_ARCH explicitly (for example dav-2201)"
    )


def _detect_live_soc_name() -> str | None:
    """Query the live Ascend SoC name without requiring manual env vars."""

    try:
        from .. import is_loaded

        if is_loaded():
            import tensorplay as tp

            if tp.npu.is_available():
                name = tp.npu.get_device_name()
                if name:
                    return str(name).strip()
    except Exception:
        pass

    candidates: list[str] = []
    home = _build.ascend_home()
    for sub in ("lib64/libascendcl.so", "lib/libascendcl.so"):
        path = os.path.join(home, sub)
        if os.path.isfile(path):
            candidates.append(path)
    candidates.append("libascendcl.so")

    for lib_path in candidates:
        try:
            lib = ctypes.CDLL(lib_path)
            fn = getattr(lib, "aclrtGetSocName", None)
            if fn is None:
                continue
            fn.restype = ctypes.c_char_p
            raw = fn()
            if raw:
                return raw.decode("utf-8", errors="replace").strip()
        except Exception:
            continue
    return None


def resolve_npu_arch(npu_arch: str | None = None) -> str:
    """Resolve ``--npu-arch`` from explicit arg, env vars, or live A3/910 device."""

    if npu_arch is not None:
        value = str(npu_arch).strip()
        if not value.startswith("dav-"):
            return _soc_to_dav_arch(value)
        return value

    try:
        return _build.arch()
    except RuntimeError:
        live_soc = _detect_live_soc_name()
        if live_soc:
            return _soc_to_dav_arch(live_soc)
        raise


def _host_compiler_cmd() -> tuple[str, ...]:
    """Return host compiler invocation, honouring ``CXX`` and optional ``ccache``.

    Resolves the compiler via ``CXX`` / ``PATH`` directly so loading the NPU
    backend never pulls in ``tensorplay.compiler.backends.stax`` or ``triton``.
    """

    raw = os.environ.get("CXX", "").strip()
    if not raw:
        for candidate in ("g++", "c++", "clang++"):
            found = shutil.which(candidate)
            if found:
                raw = found
                break
    if not raw:
        raw = _build._host_compiler()
    parts = tuple(shlex.split(raw))
    if not parts:
        raise RuntimeError("no C++ compiler found (set CXX or install g++/clang++)")
    use_ccache = not _env_disabled("TP_NPU_USE_CCACHE") and not _env_enabled(
        "TP_NPU_NO_CCACHE"
    )
    if (
        use_ccache
        and len(parts) == 1
        and os.path.basename(parts[0]) != "ccache"
    ):
        ccache = shutil.which("ccache")
        if ccache:
            return (ccache, parts[0])
    return parts


def _raw_host_compiler(cmd: Sequence[str]) -> str:
    """Strip any leading ``ccache`` launcher to obtain the raw C++ compiler."""

    if len(cmd) >= 2 and os.path.basename(cmd[0]) == "ccache":
        return cmd[1]
    return cmd[-1]


def _should_use_pch(toolchain: _Toolchain) -> bool:
    """Enable PCH by default for Clang (lazy AST PCH) and off for GCC (monolithic .gch).

    Explicit ``TP_NPU_USE_PCH=1/0`` always overrides the compiler-based default.
    """

    raw = os.environ.get("TP_NPU_USE_PCH", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    compiler_name = os.path.basename(_raw_host_compiler(toolchain.host)).lower()
    return "clang" in compiler_name


def _fast_host_linker_flags() -> list[str]:
    """Pick a fast ELF linker (``mold`` > ``lld`` > ``gold``) for host links."""

    if _env_disabled("TP_NPU_FAST_LINKER") or _env_enabled("TP_NPU_NO_FAST_LINKER"):
        return []
    mold = shutil.which("mold")
    if mold:
        return [f"-B{os.path.dirname(mold)}", "-fuse-ld=mold"]
    lld = shutil.which("ld.lld")
    if lld is None and os.path.isfile("/usr/local/llvm-install/bin/ld.lld"):
        lld = "/usr/local/llvm-install/bin/ld.lld"
    if lld:
        # LLD 20 rejects --threads=0; cap cleanly at 32 threads.
        return [f"-B{os.path.dirname(lld)}", "-fuse-ld=lld", "-Wl,--threads=32"]
    gold = shutil.which("ld.gold")
    if gold:
        return ["-fuse-ld=gold", "-Wl,--threads"]
    return []


@dataclass(frozen=True)
class _Toolchain:
    host: tuple[str, ...]
    device: str
    arch: str
    host_flags: tuple[str, ...]
    device_flags: tuple[str, ...]
    library_dirs: tuple[str, ...]
    libraries: tuple[str, ...]

    def link_flags(
        self,
        extra_libraries: Sequence[str] = (),
        *,
        has_device: bool = False,
    ) -> list[str]:
        libraries = list(self.libraries)
        for library in extra_libraries:
            if library not in libraries:
                libraries.append(library)
        flags: list[str] = []
        if not has_device:
            flags.extend(_fast_host_linker_flags())
        flags.extend(f"-L{path}" for path in self.library_dirs)
        flags.append("-Wl,--disable-new-dtags")
        flags.extend(f"-Wl,-rpath,{path}" for path in self.library_dirs)
        flags.append("-Wl,-rpath,$ORIGIN")
        flags.extend(f"-l{library}" for library in libraries)
        return flags


def _toolchain(
    extra_include_paths: Sequence[str] = (),
    need_device: bool = False,
    npu_arch: str | None = None,
) -> _Toolchain:
    _build.require_toolkit()
    includes = [f"-I{path}" for path in _build.include_dirs(extra_include_paths)]
    device = ""
    arch = ""
    if need_device:
        device = _build.bisheng()
        arch = resolve_npu_arch(npu_arch)
    return _Toolchain(
        host=_host_compiler_cmd(),
        device=device,
        arch=arch,
        host_flags=(
            "-std=c++20",
            "-O2",
            "-fPIC",
            "-pipe",
            "-pthread",
            "-DTP_NPU=1",
            *includes,
        ),
        device_flags=("-fPIC", "-DTP_NPU=1", *includes),
        library_dirs=tuple(_build.library_dirs()),
        libraries=tuple(_build.link_libraries()),
    )


# ---------------------------------------------------------------------------
# Compile units & precompiled headers (PCH)
# ---------------------------------------------------------------------------


@dataclass
class _Unit:
    source: str
    object: str
    language: str
    compiler: tuple[str, ...]
    flags: list[str] = field(default_factory=list)
    key: str = ""
    relocatable: bool = False
    extra_deps: tuple[str, ...] = ()


def _source_language(path: str) -> str:
    suffix = os.path.splitext(path)[1].lower()
    if suffix in _DEVICE_SUFFIXES:
        return "asc"
    if suffix in _HOST_SUFFIXES:
        return "cxx"
    raise RuntimeError(
        f"unsupported extension source {path!r}: expected "
        + ", ".join((*_HOST_SUFFIXES, *_DEVICE_SUFFIXES))
    )


def _run(command: Sequence[str], name: str, verbose: bool) -> None:
    if verbose:
        print(" ".join(command), file=sys.stderr)
    proc = subprocess.run(
        list(command),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"building extension '{name}' failed:\n{' '.join(command)}\n"
            f"{proc.stdout}{proc.stderr}"
        )


def _parse_depfile(text: str) -> list[str]:
    """Dependencies from a make-format depfile, honouring escaped spaces."""
    text = text.replace("\\\r\n", "").replace("\\\n", "")
    escaped = False
    for index, character in enumerate(text):
        if escaped:
            escaped = False
        elif character == "\\":
            escaped = True
        elif character == ":":
            break
    else:
        return []
    dependencies: list[str] = []
    token: list[str] = []
    position = index + 1
    while position < len(text):
        character = text[position]
        if character == "\\" and position + 1 < len(text):
            position += 1
            token.append(text[position])
        elif character.isspace():
            if token:
                dependencies.append("".join(token))
                token = []
        else:
            token.append(character)
        position += 1
    if token:
        dependencies.append("".join(token))
    return dependencies


def _unit_key(source: str, flags: Sequence[str], compiler: Sequence[str]) -> str:
    digest = hashlib.sha256()
    digest.update(" ".join(compiler).encode())
    digest.update(" ".join(flags).encode())
    with open(source, "rb") as handle:
        digest.update(handle.read())
    return digest.hexdigest()[:16]


def _meta_path(obj: str) -> str:
    return obj + ".json"


def _object_is_current(unit: _Unit) -> bool:
    if not os.path.exists(unit.object):
        return False
    try:
        with open(_meta_path(unit.object), encoding="utf-8") as handle:
            meta = json.load(handle)
    except (OSError, ValueError):
        return False
    if meta.get("source") != unit.source or meta.get("key") != unit.key:
        return False
    if bool(meta.get("relocatable")) != unit.relocatable:
        return False
    for path, (size, mtime) in (meta.get("deps") or {}).items():
        try:
            stat = os.stat(path)
        except OSError:
            return False
        if stat.st_size != size or stat.st_mtime_ns != mtime:
            return False
    return True


def _depfile_dependencies(
    depfile: str, source: str, extra_deps: Sequence[str] = ()
) -> dict[str, tuple[int, int]]:
    paths = [source]
    if os.path.exists(depfile):
        with open(depfile, encoding="utf-8") as handle:
            for path in _parse_depfile(handle.read()):
                # bisheng's depfile can name generated host stubs that do
                # not exist on disk; only real files are worth tracking.
                if path not in paths and os.path.exists(path):
                    paths.append(path)
        os.unlink(depfile)
    for extra in extra_deps:
        if extra and extra not in paths and os.path.exists(extra):
            paths.append(extra)
    deps: dict[str, tuple[int, int]] = {}
    for path in paths:
        try:
            stat = os.stat(path)
        except OSError:
            continue
        deps[path] = (stat.st_size, stat.st_mtime_ns)
    return deps


def _compile_unit(unit: _Unit, name: str, verbose: bool) -> None:
    directory = os.path.dirname(unit.object)
    os.makedirs(directory, exist_ok=True)
    suffix = ".gch" if unit.language == "pch" else ".o"
    fd, partial = tempfile.mkstemp(prefix=".obj_", suffix=suffix, dir=directory)
    os.close(fd)
    depfile = partial + ".d"
    try:
        if unit.language == "asc":
            command = [
                *unit.compiler,
                "-x",
                "asc",
                f"--npu-arch={unit.flags[0]}",
                *unit.flags[1:],
                "-MMD",
                "-MF",
                depfile,
                "-MQ",
                unit.object,
                "-dc" if unit.relocatable else "-c",
                unit.source,
                "-o",
                partial,
            ]
        elif unit.language == "pch":
            command = [
                *unit.compiler,
                "-x",
                "c++-header",
                *unit.flags,
                "-MMD",
                "-MF",
                depfile,
                "-MT",
                unit.object,
                "-c",
                unit.source,
                "-o",
                partial,
            ]
        else:
            command = [
                *unit.compiler,
                *unit.flags,
                "-MMD",
                "-MF",
                depfile,
                "-MT",
                unit.object,
                "-c",
                unit.source,
                "-o",
                partial,
            ]
        _run(command, name, verbose)
        os.replace(partial, unit.object)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)
    meta = {
        "source": unit.source,
        "key": unit.key,
        "relocatable": unit.relocatable,
        "deps": _depfile_dependencies(depfile, unit.source, unit.extra_deps),
    }
    meta_tmp = _meta_path(unit.object) + ".tmp"
    with open(meta_tmp, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, sort_keys=True)
    os.replace(meta_tmp, _meta_path(unit.object))


def _maybe_fast_flags(flags: Sequence[str]) -> list[str]:
    if not _env_enabled("TP_NPU_FAST_BUILD"):
        return list(flags)
    return ["-O1" if f in ("-O2", "-O3") else f for f in flags]


def _format_pch_include(header: str) -> str:
    text = header.strip()
    if (text.startswith("<") and text.endswith(">")) or (
        text.startswith('"') and text.endswith('"')
    ):
        return f"#include {text}"
    return f'#include "{text}"'


def _prepare_pch(
    pch_headers: Sequence[str],
    build_directory: str,
    toolchain: _Toolchain,
    cxx_flags: Sequence[str],
    name: str,
    verbose: bool,
) -> tuple[str, str]:
    """Generate and build a shared precompiled header for host C++ units."""

    raw_compiler = _raw_host_compiler(toolchain.host)
    flags = [*toolchain.host_flags, *cxx_flags]
    lines = ["#ifndef TP_NPU_PCH_H", "#define TP_NPU_PCH_H"]
    lines.extend(_format_pch_include(h) for h in pch_headers)
    lines.append("#endif  // TP_NPU_PCH_H\n")
    content = "\n".join(lines)

    digest = hashlib.sha256()
    digest.update(raw_compiler.encode())
    digest.update(" ".join(flags).encode())
    digest.update(content.encode("utf-8"))
    pch_key = digest.hexdigest()[:16]

    pch_dir = os.path.join(build_directory, "pch")
    os.makedirs(pch_dir, exist_ok=True)
    pch_hpp = os.path.join(pch_dir, f"tp_pch_{pch_key}.hpp")
    pch_gch = pch_hpp + ".gch"
    _write_if_changed(pch_hpp, content)

    pch_unit = _Unit(
        source=pch_hpp,
        object=pch_gch,
        language="pch",
        compiler=(raw_compiler,),
        flags=flags,
        key=pch_key,
        relocatable=False,
    )
    if not _object_is_current(pch_unit):
        _compile_unit(pch_unit, f"{name}[pch]", verbose)
    return pch_hpp, pch_gch


def _prepare_units(
    sources: Sequence[str],
    build_directory: str,
    toolchain: _Toolchain,
    cxx_flags: Sequence[str],
    asc_flags: Sequence[str],
    dlink: bool,
    *,
    pch_hpp: str | None = None,
    pch_gch: str | None = None,
) -> list[_Unit]:
    units: list[_Unit] = []
    object_dir = os.path.join(build_directory, "obj")
    seen: set[str] = set()
    pch_flags = (
        ["-fpch-preprocess", "-include", pch_hpp, "-Winvalid-pch"]
        if pch_hpp is not None
        else []
    )
    extra_deps = (pch_gch,) if pch_gch is not None else ()
    for source in sources:
        absolute = os.path.abspath(source)
        if not os.path.isfile(absolute):
            raise RuntimeError(f"extension source does not exist: {absolute}")
        real = os.path.realpath(absolute)
        if real in seen:
            raise RuntimeError(f"duplicate extension source: {absolute}")
        seen.add(real)
        language = _source_language(absolute)
        if language == "asc":
            compiler = (toolchain.device,)
            # The first flag is the arch, consumed by _compile_unit.
            flags = [toolchain.arch, *toolchain.device_flags, *asc_flags]
            unit_extra_deps: tuple[str, ...] = ()
        else:
            compiler = toolchain.host
            flags = [*toolchain.host_flags, *cxx_flags, *pch_flags]
            unit_extra_deps = extra_deps
        key = _unit_key(absolute, flags, compiler) + ("r" if dlink else "")
        stem = os.path.splitext(os.path.basename(absolute))[0]
        obj = os.path.join(object_dir, f"{stem}_{key}.o")
        units.append(
            _Unit(
                absolute,
                obj,
                language,
                compiler,
                flags,
                key,
                dlink,
                extra_deps=unit_extra_deps,
            )
        )
    return units


def _compile_units(units: Sequence[_Unit], name: str, verbose: bool) -> bool:
    pending = [unit for unit in units if not _object_is_current(unit)]
    if not pending:
        return False
    jobs = max(1, min(_build._jobs(), len(pending)))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for future in [
            pool.submit(_compile_unit, unit, name, verbose) for unit in pending
        ]:
            future.result()
    return True


# ---------------------------------------------------------------------------
# Link and load
# ---------------------------------------------------------------------------


def _dedupe(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _link(
    objects: Sequence[str],
    output: str,
    toolchain: _Toolchain,
    has_device: bool,
    link_flags: Sequence[str],
    name: str,
    verbose: bool,
) -> None:
    directory = os.path.dirname(output) or "."
    os.makedirs(directory, exist_ok=True)
    fd, partial = tempfile.mkstemp(prefix=".link_", suffix=".so", dir=directory)
    os.close(fd)
    try:
        # Device images only get registered when bisheng drives the link.
        # Strip any ccache wrapper when linking with the host compiler.
        linker = toolchain.device if has_device else _raw_host_compiler(toolchain.host)
        _run(
            [linker, "-shared", "-pthread", *objects, *link_flags, "-o", partial],
            name,
            verbose,
        )
        os.replace(partial, output)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)


def _link_is_current(
    output: str, objects: Sequence[str], flags: Sequence[str]
) -> bool:
    if not os.path.exists(output):
        return False
    try:
        with open(output + ".link.json", encoding="utf-8") as handle:
            meta = json.load(handle)
    except (OSError, ValueError):
        return False
    if meta.get("objects") != [os.path.basename(obj) for obj in objects]:
        return False
    if meta.get("flags") != list(flags):
        return False
    newest = max(os.stat(obj).st_mtime_ns for obj in objects)
    return os.stat(output).st_mtime_ns >= newest


def _mark_link(output: str, objects: Sequence[str], flags: Sequence[str]) -> None:
    with open(output + ".link.json.tmp", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "objects": [os.path.basename(obj) for obj in objects],
                "flags": list(flags),
            },
            handle,
            sort_keys=True,
        )
    os.replace(output + ".link.json.tmp", output + ".link.json")


def _has_pyinit(path: str, name: str) -> bool:
    module = name.rsplit(".", 1)[-1]
    try:
        with open(path, "rb") as handle:
            return handle.read().find(f"PyInit_{module}".encode()) != -1
    except OSError:
        return False


def _import_module(path: str, name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import extension module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_library(path: str, name: str, is_python_module: bool):
    with _LOCK:
        if path in _LOADED:
            return _LOADED[path]
        if is_python_module:
            if not _has_pyinit(path, name):
                raise RuntimeError(
                    f"{path} does not export PyInit_{name.rsplit('.', 1)[-1]}; "
                    "build with is_python_module=False to load it through ctypes"
                )
            loaded = _import_module(path, name)
        else:
            loaded = ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
        _LOADED[path] = loaded
        return loaded


# ---------------------------------------------------------------------------
# Public: setup.py and JIT
# ---------------------------------------------------------------------------


def include_paths() -> list[str]:
    paths = _build.include_dirs()
    python_include = sysconfig.get_path("include")
    if python_include and python_include not in paths:
        paths.append(python_include)
    return paths


def library_paths() -> list[str]:
    return _build.library_dirs()


def AscendExtension(name: str, sources: Sequence[str], *args, **kwargs):
    """Create a ``setuptools.Extension`` for host C++ and AscendC sources.

    ``npu_arch`` (e.g. ``dav-2201``) pins the SoC target; when omitted it is
    auto-detected from the live device or ``TP_NPU_ARCH``/``ASCEND_SOC_VERSION``.
    ``dlink`` compiles ``.asc`` sources relocatable (``-dc``) before linking.
    """
    from setuptools import Extension

    npu_arch = kwargs.pop("npu_arch", None)
    dlink = bool(kwargs.pop("dlink", False)) or bool(kwargs.pop("npu_dlink", False))

    include_dirs = list(kwargs.pop("include_dirs", ())) + include_paths()
    library_dirs = list(kwargs.pop("library_dirs", ())) + library_paths()
    libraries = list(kwargs.pop("libraries", ()))
    for library in _build.link_libraries():
        if library not in libraries:
            libraries.append(library)

    runtime_library_dirs = list(kwargs.pop("runtime_library_dirs", ()))
    for path in _build.library_dirs():
        if path not in runtime_library_dirs:
            runtime_library_dirs.append(path)

    extension = Extension(
        name,
        list(sources),
        *args,
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        libraries=libraries,
        runtime_library_dirs=runtime_library_dirs,
        language="c++",
        **kwargs,
    )
    extension._npu_dlink = dlink
    extension._npu_arch = npu_arch
    return extension


NpuExtension = AscendExtension


def _macro_flags(extension) -> list[str]:
    flags: list[str] = []
    for name, value in extension.define_macros or ():
        flags.append(f"-D{name}" if value is None else f"-D{name}={value}")
    for name in extension.undef_macros or ():
        flags.append(f"-U{name}")
    return flags


def _split_compile_args(value) -> tuple[list[str], list[str], list[str]]:
    if value is None:
        return [], [], []
    if isinstance(value, dict):
        unknown = set(value) - {"cxx", "bisheng", "bisheng_dlink"}
        if unknown:
            raise TypeError(
                "extra_compile_args keys must be 'cxx', 'bisheng' or "
                f"'bisheng_dlink', got {sorted(unknown)}"
            )
        return (
            list(value.get("cxx", ())),
            list(value.get("bisheng", ())),
            list(value.get("bisheng_dlink", ())),
        )
    if isinstance(value, (list, tuple)):
        flags = list(value)
        return flags, flags, []
    raise TypeError("extra_compile_args must be a list, tuple, dict or None")


class BuildExtension(_build_ext_base):
    """``build_ext`` that compiles ``.asc`` sources with ``bisheng``."""

    def __init__(self, *args, **kwargs) -> None:
        if _build_ext_base is object:
            raise RuntimeError("BuildExtension requires setuptools")
        super().__init__(*args, **kwargs)

    def build_extensions(self) -> None:
        for extension in self.extensions:
            self._build_ascend_extension(extension)

    def build_extension(self, extension) -> None:
        self._build_ascend_extension(extension)

    def _build_ascend_extension(self, extension) -> None:
        output = os.path.abspath(self.get_ext_fullpath(extension.name))
        build_directory = os.path.abspath(
            os.path.join(self.build_temp, extension.name.replace(".", "_"))
        )
        os.makedirs(build_directory, exist_ok=True)

        cxx_flags, asc_flags, dlink_flags = _split_compile_args(
            extension.extra_compile_args
        )
        macros = _macro_flags(extension)
        cxx_flags = _maybe_fast_flags(macros + cxx_flags)
        asc_flags = macros + asc_flags
        arch = getattr(extension, "_npu_arch", None)
        has_device = any(
            _source_language(source) == "asc" for source in extension.sources
        )
        dlink = bool(getattr(extension, "_npu_dlink", False))
        toolchain = _toolchain(
            list(extension.include_dirs or ()),
            need_device=has_device,
            npu_arch=arch,
        )
        units = _prepare_units(
            extension.sources,
            build_directory,
            toolchain,
            cxx_flags,
            asc_flags,
            dlink,
        )
        _compile_units(units, extension.name, bool(self.verbose))

        objects = [unit.object for unit in units]
        link_flags = toolchain.link_flags(
            list(extension.libraries or ()), has_device=has_device
        )
        for path in extension.library_dirs or ():
            link_flags.append(f"-L{os.path.abspath(path)}")
        for path in extension.runtime_library_dirs or ():
            link_flags.append(f"-Wl,-rpath,{os.path.abspath(path)}")
        link_flags.extend(dlink_flags)
        link_flags.extend(extension.extra_link_args or ())
        link_flags = _dedupe(link_flags)
        objects.extend(extension.extra_objects or ())
        if _link_is_current(output, objects, link_flags):
            return
        _link(
            objects,
            output,
            toolchain,
            has_device,
            link_flags,
            extension.name,
            bool(self.verbose),
        )
        _mark_link(output, objects, link_flags)


def load(
    name: str,
    sources: Sequence[str] | str,
    extra_cflags: Sequence[str] | None = None,
    extra_asc_cflags: Sequence[str] | None = None,
    extra_ldflags: Sequence[str] | None = None,
    extra_include_paths: Sequence[str] | None = None,
    build_directory: str | None = None,
    verbose: bool = False,
    is_python_module: bool = True,
    dlink: bool = False,
    npu_arch: str | None = None,
    pch_headers: Sequence[str] | None = None,
):
    """JIT-compile and load a host-C++ / AscendC extension."""
    if not name.isidentifier():
        raise ValueError(f"extension name must be an identifier, got {name!r}")
    if isinstance(sources, str):
        sources = [sources]
    sources = [os.path.abspath(source) for source in sources]
    if not sources:
        raise ValueError("sources must be non-empty")

    has_device = any(_source_language(source) == "asc" for source in sources)
    cxx_count = sum(1 for source in sources if _source_language(source) == "cxx")
    toolchain = _toolchain(
        list(extra_include_paths or ()),
        need_device=has_device,
        npu_arch=npu_arch,
    )
    cflags = _maybe_fast_flags(list(extra_cflags or ()))
    asc_flags = list(extra_asc_cflags or ())
    ldflags = list(extra_ldflags or ())

    directory = build_directory or os.path.join(_build._cache_root(), f"custom_{name}")
    os.makedirs(directory, exist_ok=True)

    pch_hpp: str | None = None
    pch_gch: str | None = None
    if pch_headers and cxx_count >= 4 and _should_use_pch(toolchain):
        pch_hpp, pch_gch = _prepare_pch(
            pch_headers, directory, toolchain, cflags, name, verbose
        )

    units = _prepare_units(
        sources,
        directory,
        toolchain,
        cflags,
        asc_flags,
        dlink,
        pch_hpp=pch_hpp,
        pch_gch=pch_gch,
    )
    rebuilt = _compile_units(units, name, verbose)

    objects = [unit.object for unit in units]
    link_flags = _dedupe(toolchain.link_flags(has_device=has_device) + ldflags)
    stamp = []
    for obj in objects:
        stat = os.stat(obj)
        stamp.append((os.path.basename(obj), stat.st_size, stat.st_mtime_ns))
    key = hashlib.sha256(repr((stamp, link_flags)).encode()).hexdigest()[:16]
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    directory_name = f"{name}_{key}{suffix}"
    output = os.path.join(directory, directory_name)
    if rebuilt or not _link_is_current(output, objects, link_flags):
        _link(objects, output, toolchain, has_device, link_flags, name, verbose)
        _mark_link(output, objects, link_flags)
    return _load_library(output, name, is_python_module)


def _write_if_changed(path: str, content: str) -> None:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            if handle.read() == content:
                return
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(content)
    os.replace(temporary, path)


def load_inline(
    name: str,
    cpp_sources: str | Sequence[str] = "",
    asc_sources: str | Sequence[str] = "",
    extra_cflags: Sequence[str] | None = None,
    extra_asc_cflags: Sequence[str] | None = None,
    extra_ldflags: Sequence[str] | None = None,
    extra_include_paths: Sequence[str] | None = None,
    build_directory: str | None = None,
    verbose: bool = False,
    is_python_module: bool = True,
    dlink: bool = False,
    npu_arch: str | None = None,
    pch_headers: Sequence[str] | None = None,
):
    """Compile inline C++ and AscendC source strings into an extension."""
    cpp_list = [cpp_sources] if isinstance(cpp_sources, str) else list(cpp_sources)
    asc_list = [asc_sources] if isinstance(asc_sources, str) else list(asc_sources)
    cpp_list = [source for source in cpp_list if source and source.strip()]
    asc_list = [source for source in asc_list if source and source.strip()]
    if not cpp_list and not asc_list:
        raise ValueError(
            "at least one of cpp_sources or asc_sources must be non-empty"
        )

    digest = hashlib.sha256()
    for source in (*cpp_list, *asc_list):
        digest.update(source.encode("utf-8"))
    source_dir = build_directory or os.path.join(
        _build._cache_root(), f"inline_{name}", digest.hexdigest()[:16]
    )
    os.makedirs(source_dir, exist_ok=True)

    paths: list[str] = []
    for index, source in enumerate(cpp_list):
        path = os.path.join(source_dir, f"inline_{index}.cpp")
        _write_if_changed(path, source)
        paths.append(path)
    for index, source in enumerate(asc_list):
        path = os.path.join(source_dir, f"inline_{index}.asc")
        _write_if_changed(path, source)
        paths.append(path)

    return load(
        name=name,
        sources=paths,
        extra_cflags=extra_cflags,
        extra_asc_cflags=extra_asc_cflags,
        extra_ldflags=extra_ldflags,
        extra_include_paths=extra_include_paths,
        build_directory=source_dir,
        verbose=verbose,
        is_python_module=is_python_module,
        dlink=dlink,
        npu_arch=npu_arch,
        pch_headers=pch_headers,
    )


def resolve_symbol(name: str):
    """Resolve a function in the global dynamic scope (``dlsym(RTLD_DEFAULT)``)."""
    try:
        return getattr(ctypes.CDLL(None), name)
    except AttributeError as error:
        raise RuntimeError(
            f"symbol {name!r} is not visible in the global scope"
        ) from error
