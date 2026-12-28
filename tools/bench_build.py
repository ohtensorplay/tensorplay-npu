#!/usr/bin/env python3
"""Benchmark tensorplay_npu native build times (clean & 1-file incremental).

Run on Ascend A3 via:
    ./tools/a3_run.sh "python /workspace/tp/tensorplay-npu/tools/bench_build.py"

Measures:
  1. Baseline clean build (MAX_JOBS=16, no ccache, no PCH, default ld.bfd)
  2. Baseline 1-file incremental rebuild (touch/modify 1 .cpp, re-link w/ ld.bfd)
  3. Turbo cold clean build (MAX_JOBS=128, PCH, ld.lld, -pipe, ccache cold)
  4. Turbo warm ccache clean build (fresh build dir, ccache hot)
  5. Turbo 1-file incremental rebuild (modify 1 .cpp, PCH + ld.lld)
  6. Turbo fast-dev clean build (TP_NPU_FAST_BUILD=1, -O1, PCH, ld.lld)
  7. Optional /dev/shm tmpfs build dir comparison
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time


def _run_build(
    env_overrides: dict[str, str],
    build_dir: str,
    verbose: bool = False,
) -> float:
    env = os.environ.copy()
    env["TENSORPLAY_EXTENSIONS_DIR"] = build_dir
    env["TENSORPLAY_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env.update(env_overrides)
    code = (
        "import importlib, time; "
        "b = importlib.import_module('tensorplay_npu._build'); "
        "t0 = time.perf_counter(); "
        f"b.build(verbose={verbose!r}); "
        "print(f'BUILD_ELAPSED={time.perf_counter() - t0:.3f}')"
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Build failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    for line in proc.stdout.splitlines():
        if line.startswith("BUILD_ELAPSED="):
            return float(line.split("=", 1)[1])
    return wall


def _edit_and_restore_cpp(cpp_path: str, fn):
    with open(cpp_path, encoding="utf-8") as handle:
        original = handle.read()
    # Emit a real symbol (not a comment) so ccache preprocessed mode does not
    # mask genuine 1-file incremental compile time.
    marker = f'\nextern "C" int _tp_bench_nonce_{time.time_ns()}() {{ return 42; }}\n'
    try:
        with open(cpp_path, "w", encoding="utf-8") as handle:
            handle.write(original + marker)
        return fn()
    finally:
        with open(cpp_path, "w", encoding="utf-8") as handle:
            handle.write(original)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark tensorplay_npu builds")
    parser.add_argument(
        "--target-cpp",
        default="MatmulKernels.cpp",
        help="csrc/*.cpp file to modify for 1-file incremental rebuild benchmark",
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip slow baseline (MAX_JOBS=16, no PCH/ccache/lld) benchmark",
    )
    parser.add_argument(
        "--shm",
        action="store_true",
        help="Also benchmark building in /dev/shm tmpfs",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    import importlib

    npu_build = importlib.import_module("tensorplay_npu._build")
    csrc_dir = npu_build._CSRC
    target_cpp = os.path.join(csrc_dir, args.target_cpp)
    if not os.path.isfile(target_cpp):
        raise SystemExit(f"Target file not found: {target_cpp}")

    # Use a dedicated scratch root so we don't clobber the shared cache.
    scratch = tempfile.mkdtemp(
        prefix="tp_npu_build_bench_", dir=os.environ.get("TMPDIR", "/workspace/tmp")
    )
    bench_ccache = os.path.join(scratch, "ccache")
    os.makedirs(bench_ccache, exist_ok=True)
    results: list[tuple[str, float]] = []

    try:
        if not args.skip_baseline:
            base_dir = os.path.join(scratch, "baseline")
            base_env = {
                "MAX_JOBS": "16",
                "TP_NPU_USE_CCACHE": "0",
                "TP_NPU_USE_PCH": "0",
                "TP_NPU_FAST_LINKER": "0",
                "TP_NPU_FAST_BUILD": "0",
            }
            print(
                "[1/6] Running baseline clean build (MAX_JOBS=16, no ccache/PCH/lld)...",
                flush=True,
            )
            t_base_clean = _run_build(base_env, base_dir, args.verbose)
            results.append(("Baseline clean (j16, -O3, ld.bfd)", t_base_clean))
            print(f"      -> {t_base_clean:.2f}s", flush=True)

            print(f"[2/6] Running baseline 1-file incremental ({args.target_cpp})...", flush=True)
            t_base_inc = _edit_and_restore_cpp(
                target_cpp, lambda: _run_build(base_env, base_dir, args.verbose)
            )
            results.append((f"Baseline 1-file inc ({args.target_cpp})", t_base_inc))
            print(f"      -> {t_base_inc:.2f}s", flush=True)

        turbo_dir = os.path.join(scratch, "turbo_cold")
        turbo_env = {
            "MAX_JOBS": "128",
            "TP_NPU_USE_CCACHE": "1",
            "TP_NPU_USE_PCH": "0",
            "TP_NPU_FAST_LINKER": "1",
            "TP_NPU_FAST_BUILD": "0",
            "CCACHE_DIR": bench_ccache,
            "CCACHE_SLOPPINESS": "pch_defines,time_macros,include_file_mtime",
            "CCACHE_COMPRESS": "1",
            "CCACHE_COMPRESSLEVEL": "1",
            "CCACHE_NOHASHDIR": "1",
        }
        print(
            "[3/6] Running turbo cold clean build (j128, -O3, lld, cold ccache)...",
            flush=True,
        )
        t_turbo_cold = _run_build(turbo_env, turbo_dir, args.verbose)
        results.append(("Turbo cold clean (j128, -O3, lld)", t_turbo_cold))
        print(f"      -> {t_turbo_cold:.2f}s", flush=True)

        print(f"[4/6] Running turbo 1-file incremental ({args.target_cpp})...", flush=True)
        t_turbo_inc = _edit_and_restore_cpp(
            target_cpp, lambda: _run_build(turbo_env, turbo_dir, args.verbose)
        )
        results.append((f"Turbo 1-file inc ({args.target_cpp}, lld)", t_turbo_inc))
        print(f"      -> {t_turbo_inc:.2f}s", flush=True)

        print(
            "[5/6] Running turbo warm-ccache clean build (wiped build dir, hot ccache)...",
            flush=True,
        )
        shutil.rmtree(turbo_dir, ignore_errors=True)
        subprocess.run(
            ["ccache", "-z"],
            env={**os.environ, "CCACHE_DIR": bench_ccache},
            capture_output=True,
            check=False,
        )
        t_turbo_warm = _run_build(turbo_env, turbo_dir, args.verbose)
        results.append(("Turbo warm-ccache clean (j128, -O3)", t_turbo_warm))
        cc_stats = subprocess.run(
            ["ccache", "-s"],
            env={**os.environ, "CCACHE_DIR": bench_ccache},
            capture_output=True,
            text=True,
            check=False,
        )
        hit_line = next(
            (ln.strip() for ln in cc_stats.stdout.splitlines() if "Hits:" in ln),
            "",
        )
        print(f"      -> {t_turbo_warm:.2f}s  ({hit_line})", flush=True)

        fast_dir = os.path.join(scratch, "turbo_fast_dev")
        fast_env = {**turbo_env, "TP_NPU_FAST_BUILD": "1"}
        print(
            "[6/6] Running turbo fast-dev clean build (TP_NPU_FAST_BUILD=1, -O1, PCH+lld)...",
            flush=True,
        )
        t_fast_clean = _run_build(fast_env, fast_dir, args.verbose)
        results.append(("Turbo fast-dev cold (j128, -O1, PCH+lld)", t_fast_clean))
        print(f"      -> {t_fast_clean:.2f}s", flush=True)

        if args.shm and os.path.isdir("/dev/shm"):
            shm_dir = tempfile.mkdtemp(prefix="tp_npu_shm_bench_", dir="/dev/shm")
            try:
                shm_env = {**turbo_env, "CCACHE_DIR": os.path.join(scratch, "ccache_shm")}
                os.makedirs(shm_env["CCACHE_DIR"], exist_ok=True)
                print("[extra] Running turbo cold clean in /dev/shm tmpfs...", flush=True)
                t_shm = _run_build(shm_env, shm_dir, args.verbose)
                results.append(("Turbo cold clean in /dev/shm (j128, -O3)", t_shm))
                print(f"      -> {t_shm:.2f}s", flush=True)
            finally:
                shutil.rmtree(shm_dir, ignore_errors=True)

        print("\n=== BUILD BENCHMARK SUMMARY ===")
        base_clean = results[0][1] if not args.skip_baseline else None
        for label, secs in results:
            speedup = f" ({base_clean / secs:.2f}x vs baseline clean)" if base_clean else ""
            print(f"  {label:<44s} {secs:6.2f}s{speedup}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
