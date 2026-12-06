"""Custom operator extension contract for the NPU backend.

Build-only: no device is touched, but the CANN toolkit must be installed.
Device execution is covered by ``test_npu_kernels.py``.
"""

import ctypes
import os
import subprocess
import sys
import textwrap

import pytest

tp = pytest.importorskip("tensorplay")
tensorplay_npu = pytest.importorskip("tensorplay_npu")

if not os.path.isfile(
    os.path.join(tensorplay_npu.ascend_home(), "include", "acl", "acl.h")
):
    pytest.skip("CANN toolkit not installed", allow_module_level=True)

from tensorplay_npu.utils import cpp_extension as ext  # noqa: E402
from tensorplay_npu.utils.cpp_extension import (  # noqa: E402
    AscendExtension,
    BuildExtension,
    load_inline,
    resolve_symbol,
)


def test_arch_resolution_from_soc(monkeypatch):
    monkeypatch.delenv("TP_NPU_ARCH", raising=False)
    monkeypatch.delenv("TORCH_NPU_ARCH", raising=False)
    monkeypatch.setenv("ASCEND_SOC_VERSION", "Ascend910B4")
    assert tensorplay_npu._builder.arch() == "dav-2201"
    monkeypatch.setenv("ASCEND_SOC_VERSION", "Ascend950PR")
    assert tensorplay_npu._builder.arch() == "dav-3510"
    monkeypatch.setenv("ASCEND_SOC_VERSION", "unknown")
    with pytest.raises(ValueError):
        tensorplay_npu._builder.arch()
    monkeypatch.setenv("TP_NPU_ARCH", "dav-2201")
    assert tensorplay_npu._builder.arch() == "dav-2201"


def test_depfile_parser_ignores_missing_generated_stubs(tmp_path):
    real = tmp_path / "real.h"
    real.write_text("// real\n")
    dependencies = ext._depfile_dependencies(
        _write_depfile(tmp_path, f"{real} /nonexistent/generated.cpp\n"),
        str(tmp_path / "source.asc"),
    )
    assert str(real) in dependencies
    assert "/nonexistent/generated.cpp" not in dependencies


def _write_depfile(tmp_path, body):
    path = tmp_path / "unit.d"
    path.write_text(f"out.o: {body}")
    return str(path)


def test_load_inline_asc_header_edit_rebuilds(tmp_path):
    header = tmp_path / "value.h"
    header.write_text("#define TP_VALUE 1\n")
    source = '#include "value.h"\nextern "C" int tp_value() { return TP_VALUE; }\n'

    first = load_inline(
        name="tp_npu_ext_header",
        asc_sources=source,
        extra_include_paths=[str(tmp_path)],
        build_directory=str(tmp_path / "build"),
        is_python_module=False,
    )
    first.tp_value.restype = ctypes.c_int
    assert first.tp_value() == 1

    header.write_text("#define TP_VALUE 2\n")
    second = load_inline(
        name="tp_npu_ext_header",
        asc_sources=source,
        extra_include_paths=[str(tmp_path)],
        build_directory=str(tmp_path / "build"),
        is_python_module=False,
    )
    second.tp_value.restype = ctypes.c_int
    assert second.tp_value() == 2


def test_resolve_symbol_after_global_load(tmp_path):
    source = tmp_path / "custom.cpp"
    source.write_text('extern "C" int tp_npu_custom_marker() { return 7; }\n')
    library = tmp_path / "libcust_ops.so"
    subprocess.run(
        ["g++", "-shared", "-fPIC", "-o", str(library), str(source)], check=True
    )
    handle = ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
    symbol = resolve_symbol("tp_npu_custom_marker")
    symbol.restype = ctypes.c_int
    assert symbol() == 7
    assert handle is not None


def test_build_extension_compiles_asc_and_cpp(tmp_path, monkeypatch):
    monkeypatch.setenv("TP_NPU_ARCH", "dav-2201")
    (tmp_path / "kern.h").write_text("#define TP_AOT_VALUE 5\n")
    (tmp_path / "kern.asc").write_text(
        '#include "kern.h"\nextern "C" int tp_aot_asc() { return TP_AOT_VALUE; }\n'
    )
    (tmp_path / "kern.cpp").write_text('extern "C" int tp_aot_cpp() { return 3; }\n')
    (tmp_path / "setup.py").write_text(
        textwrap.dedent(
            """
            from setuptools import setup
            from tensorplay_npu.utils.cpp_extension import AscendExtension, BuildExtension

            setup(
                name="tp_npu_aot_test",
                version="0.0.0",
                ext_modules=[
                    AscendExtension(
                        "tp_npu_aot_test",
                        sources=["kern.cpp", "kern.asc"],
                        npu_arch="dav-2201",
                        extra_compile_args={"cxx": ["-O1"], "bisheng": ["-O1"]},
                    )
                ],
                cmdclass={"build_ext": BuildExtension},
            )
            """
        )
    )
    environment = dict(os.environ)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(ext.__file__)))
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(tmp_path), repo_root, environment.get("PYTHONPATH", "")])
    )
    subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    built = next(tmp_path.glob("tp_npu_aot_test*.so"))
    library = ctypes.CDLL(str(built))
    assert library.tp_aot_asc() == 5
    assert library.tp_aot_cpp() == 3
