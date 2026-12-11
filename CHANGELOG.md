# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `tools/build_ascendc.sh` builds the fused Ascend C kernels and can only be
  trusted to have built them once it says so: it sources the toolkit, passes
  the `SOC_VERSION` the kernel makefiles cannot infer, repairs the split
  install layout where `data/platform_config` sits in the architecture package,
  and loads the result back to check the launch symbol.
- `tools/check_ascendc_contract.py` keeps the `dlopen` names on both sides in
  step (device entry point, host stub, the string the backend looks up, the
  output directory the loader searches). It runs without a device.
- `tools/device_acceptance.sh` is the device gate: preflight, fused-kernel
  check, the whole suite, and an optional paired benchmark, written up as a
  report a pull request or a release can attach. GitHub has no Ascend runner,
  so this is where the numeric lanes run.
- `tools/check_commits.py` enforces the commit shape in a `commit-msg` hook and
  over a pull request's range; `tools/check_release.py` refuses a tag that
  disagrees with `pyproject.toml`, the changelog, or the compatibility table.
- Lint gates: `[tool.ruff]` in `pyproject.toml`, a `lint` workflow that also
  runs the contract check, `commit-lint`, CodeQL, labeler, and a
  `.pre-commit-config.yaml` so the same rules run before a commit is written.
- Documentation site (`mkdocs.yml`, `docs.yml`) and the project's public-facing
  files: `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CODEOWNERS`, `RELEASE.md`.

### Changed

- The launch worker spins for a bounded budget before it parks. Parking cost a
  condition-variable wake per launch, about as much as the launch itself, which
  is what put the paired timings on a 15 µs ladder instead of on the kernels.
- The foreach scalar entries name the constant-list form instead of letting the
  bindings probe for it: one launch instead of two exception constructions.
- `rsub.Scalar` uses the single-launch `aclnnRsubs` operator rather than a
  scale followed by an in-place add (43.3 µs → 17.9 µs).

### Fixed

- The fused PReLU backward kernel is built and reached again. The library had
  never been built on a device machine, so every fused operator silently took
  the operator-library composition: `_prelu_kernel_backward` ran in five
  launches (69.2 µs) instead of one (54.1 µs).

### Performance

Whole suite against `torch_npu`, 659 paired cases, CANN 9.1.0 on an
Ascend910_9362 card: 435 ahead, 224 behind, geometric mean 1.155x. The
per-family picture and the arithmetic are in `docs/bench/report-v24-notes.md`.

## [0.1.0] - 2025-11-30

### Added

- The out-of-tree `PrivateUse1` backend: caching allocators over `aclrtMalloc`
  for device and pinned host memory, per-device streams, byte copies, device
  count and memory statistics.
- The operator-library path: single-operator `aclnn` calls for the copy,
  elementwise, activation, reduction, index, matmul, convolution, pooling,
  random, quantization, sparse, spectral, sequence and loss families, each with
  its backward where one exists.
- The graph backend (`tensorplay.compile(model, backend="npu")`): ONNX
  down-lowering, the ATC build, a content-addressed model cache, and NPU
  execution.
- Triton-over-Ascend support through Stax, and the profiler's device-time
  events.
- The kernel-by-kernel suite that compares every operator against the same
  computation on the host.

[Unreleased]: https://github.com/ohtensorplay/tensorplay-npu/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ohtensorplay/tensorplay-npu/releases/tag/v0.1.0
