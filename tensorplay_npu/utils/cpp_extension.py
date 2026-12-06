"""Custom C++ and AscendC (``.asc``) extensions for TensorPlay on NPU.

The NPU backend itself only consumes the CANN operator library; this module
is how a *new* operator gets built:

* :class:`AscendExtension` + :class:`BuildExtension` -- ``setup.py`` builds.
  ``.asc`` sources go through ``bisheng -x asc --npu-arch=dav-XXXX``, ``.cpp``
  through the host compiler, and the final link runs under ``bisheng`` so
  device images are registered in the shared object.
* :func:`load` / :func:`load_inline` -- JIT builds with per-object caching.
  Objects rebuild only when the source, a header named by its depfile, the
  flags or the compiler changed.
* :func:`resolve_symbol` -- resolve a symbol from a loaded extension,
  including ``aclnn<Op>`` entry points from custom operator packages.

Ascend has no fat binary: ``--npu-arch`` names exactly one SoC generation
(``dav-2201`` for 910, ``dav-3510`` for 950).  An unknown target is an error
rather than a silently wrong binary.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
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
except Exception:  # pragma: no cover - exercised only without setuptools
    _build_ext_base = object

__all__ = [
    "AscendExtension",
    "NpuExtension",
    "BuildExtension",
    "include_paths",
    "library_paths",
    "load",
    "load_inline",
    "resolve_symbol",
]

_DEVICE_SUFFIXES = (".asc",)
_HOST_SUFFIXES = (".cpp", ".cc", ".cxx")
_LOADED: dict[str, object] = {}
_LOCK = threading.RLock()


# ---------------------------------------------------------------------------
# Toolchain
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Toolchain:
    host: str
    device: str
    arch: str
    host_flags: tuple[str, ...]
    device_flags: tuple[str, ...]
    library_dirs: tuple[str, ...]
    libraries: tuple[str, ...]

    def link_flags(self, extra_libraries: Sequence[str] = ()) -> list[str]:
        libraries = list(self.libraries)
        for library in extra_libraries:
            if library not in libraries:
                libraries.append(library)
        flags = [f"-L{path}" for path in self.library_dirs]
        flags.append("-Wl,--disable-new-dtags")
        flags.extend(f"-Wl,-rpath,{path}" for path in self.library_dirs)
        flags.append("-Wl,-rpath,$ORIGIN")
        flags.extend(f"-l{library}" for library in libraries)
        return flags


def _toolchain(
    extra_include_paths: Sequence[str] = (), need_device: bool = False
) -> _Toolchain:
    _build.require_toolkit()
    includes = [f"-I{path}" for path in _build.include_dirs(extra_include_paths)]
    device = ""
    arch = ""
    if need_device:
        device = _build.bisheng()
        arch = _build.arch()
    return _Toolchain(
        host=_build._host_compiler(),
        device=device,
        arch=arch,
        host_flags=(
            "-std=c++20",
            "-O2",
            "-fPIC",
            "-pthread",
            "-DTP_NPU=1",
            *includes,
        ),
        device_flags=("-fPIC", "-DTP_NPU=1", *includes),
        library_dirs=tuple(_build.library_dirs()),
        libraries=tuple(_build.link_libraries()),
    )


# ---------------------------------------------------------------------------
# Compile units
# ---------------------------------------------------------------------------


@dataclass
class _Unit:
    source: str
    object: str
    language: str
    compiler: str
    flags: list[str] = field(default_factory=list)
    key: str = ""
    relocatable: bool = False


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
        list(command), capture_output=True, text=True, encoding="utf-8", errors="replace"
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


def _unit_key(source: str, flags: Sequence[str], compiler: str) -> str:
    digest = hashlib.sha256()
    digest.update(compiler.encode())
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


def _depfile_dependencies(depfile: str, source: str) -> dict[str, tuple[int, int]]:
    paths = [source]
    if os.path.exists(depfile):
        with open(depfile, encoding="utf-8") as handle:
            for path in _parse_depfile(handle.read()):
                # bisheng's depfile can name generated host stubs that do
                # not exist on disk; only real files are worth tracking.
                if path not in paths and os.path.exists(path):
                    paths.append(path)
        os.unlink(depfile)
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
    fd, partial = tempfile.mkstemp(prefix=".obj_", suffix=".o", dir=directory)
    os.close(fd)
    depfile = partial + ".d"
    try:
        if unit.language == "asc":
            command = [
                unit.compiler,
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
        else:
            command = [
                unit.compiler,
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
        "deps": _depfile_dependencies(depfile, unit.source),
    }
    meta_tmp = _meta_path(unit.object) + ".tmp"
    with open(meta_tmp, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, sort_keys=True)
    os.replace(meta_tmp, _meta_path(unit.object))


def _prepare_units(
    sources: Sequence[str],
    build_directory: str,
    toolchain: _Toolchain,
    cxx_flags: Sequence[str],
    asc_flags: Sequence[str],
    dlink: bool,
) -> list[_Unit]:
    units: list[_Unit] = []
    object_dir = os.path.join(build_directory, "obj")
    seen: set[str] = set()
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
            compiler = toolchain.device
            # The first flag is the arch, consumed by _compile_unit.
            flags = [toolchain.arch, *toolchain.device_flags, *asc_flags]
        else:
            compiler = toolchain.host
            flags = [*toolchain.host_flags, *cxx_flags]
        key = _unit_key(absolute, flags, compiler) + ("r" if dlink else "")
        stem = os.path.splitext(os.path.basename(absolute))[0]
        obj = os.path.join(object_dir, f"{stem}_{key}.o")
        units.append(_Unit(absolute, obj, language, compiler, flags, key, dlink))
    return units


def _compile_units(units: Sequence[_Unit], name: str, verbose: bool) -> bool:
    pending = [unit for unit in units if not _object_is_current(unit)]
    if not pending:
        return False
    with ThreadPoolExecutor(max_workers=min(_build._jobs(), len(pending))) as pool:
        for future in [pool.submit(_compile_unit, unit, name, verbose) for unit in pending]:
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
        linker = toolchain.device if has_device else toolchain.host
        _run(
            [linker, "-shared", "-pthread", *objects, *link_flags, "-o", partial],
            name,
            verbose,
        )
        os.replace(partial, output)
    finally:
        if os.path.exists(partial):
            os.unlink(partial)


def _link_is_current(output: str, objects: Sequence[str], flags: Sequence[str]) -> bool:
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
            {"objects": [os.path.basename(obj) for obj in objects], "flags": list(flags)},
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

    ``npu_arch`` (``dav-2201``) pins the SoC target; ``dlink`` compiles
    ``.asc`` sources relocatable (``-dc``) before the shared link.
    """
    from setuptools import Extension

    npu_arch = kwargs.pop("npu_arch", None)
    dlink = bool(kwargs.pop("dlink", False)) or bool(kwargs.pop("npu_dlink", False))
    if npu_arch is not None:
        os.environ["TP_NPU_ARCH"] = str(npu_arch)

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

    def build_extensions(self) -> None:  # noqa: D102 - setuptools hook
        for extension in self.extensions:
            self._build_ascend_extension(extension)

    def build_extension(self, extension) -> None:  # noqa: D102 - setuptools hook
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
        cxx_flags = macros + cxx_flags
        asc_flags = macros + asc_flags
        arch = getattr(extension, "_npu_arch", None)
        if arch:
            os.environ["TP_NPU_ARCH"] = str(arch)
        has_device = any(_source_language(source) == "asc" for source in extension.sources)
        dlink = bool(getattr(extension, "_npu_dlink", False))
        toolchain = _toolchain(list(extension.include_dirs or ()), need_device=has_device)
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
        link_flags = toolchain.link_flags(list(extension.libraries or ()))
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
):
    """JIT-compile and load a host-C++ / AscendC extension."""
    if not name.isidentifier():
        raise ValueError(f"extension name must be an identifier, got {name!r}")
    if isinstance(sources, str):
        sources = [sources]
    sources = [os.path.abspath(source) for source in sources]
    if not sources:
        raise ValueError("sources must be non-empty")
    if npu_arch is not None:
        os.environ["TP_NPU_ARCH"] = str(npu_arch)

    has_device = any(_source_language(source) == "asc" for source in sources)
    toolchain = _toolchain(list(extra_include_paths or ()), need_device=has_device)
    cflags = list(extra_cflags or ())
    asc_flags = list(extra_asc_cflags or ())
    ldflags = list(extra_ldflags or ())

    directory = build_directory or os.path.join(_build._cache_root(), f"custom_{name}")
    os.makedirs(directory, exist_ok=True)
    units = _prepare_units(sources, directory, toolchain, cflags, asc_flags, dlink)
    rebuilt = _compile_units(units, name, verbose)

    objects = [unit.object for unit in units]
    link_flags = _dedupe(toolchain.link_flags() + ldflags)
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
):
    """Compile inline C++ and AscendC source strings into an extension."""
    cpp_list = [cpp_sources] if isinstance(cpp_sources, str) else list(cpp_sources)
    asc_list = [asc_sources] if isinstance(asc_sources, str) else list(asc_sources)
    cpp_list = [source for source in cpp_list if source and source.strip()]
    asc_list = [source for source in asc_list if source and source.strip()]
    if not cpp_list and not asc_list:
        raise ValueError("at least one of cpp_sources or asc_sources must be non-empty")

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
    )


def resolve_symbol(name: str):
    """Resolve a function in the global dynamic scope (``dlsym(RTLD_DEFAULT)``)."""
    try:
        return getattr(ctypes.CDLL(None), name)
    except AttributeError as error:
        raise RuntimeError(f"symbol {name!r} is not visible in the global scope") from error
