# Benchmarks

Every number here comes from `tests/bench_npu_all.py`, which pairs each operator
with the same call in `torch_npu` in the same process, on the same inputs, and
reports the ratio of the two medians. Nothing is quoted from a different machine
than the one named in the report.

```bash
python3 tests/bench_npu_all.py --device npu --no-fork \
    --iters 60 --samples 5 --warmup 12 --out /tmp/bench
```

`--side tp` or `--side torch` runs one side; without it both run and the report
pairs them. `--family <name>` narrows to one group, `--only a,b` to a set of
cases.

## Reading the results

Two facts about the measurement shape the numbers more than any kernel does:

- **A launch costs about 15 µs of host time.** Any pair whose two sides both
  issue one launch lands on the same rung of a 15 µs ladder, so a ratio near
  1.0 there means "the same number of launches", not "the same arithmetic".
  Beating `torch_npu` means issuing fewer launches or not being forced to
  synchronize midway.
- **Some rows are not device comparisons at all.** A few `torch_npu` spellings
  fall back to the CPU on this toolkit, and one family of cases (`bitwise_not`
  on int64, `cummax`) measures our single launch against a CPU pass over a
  48-element tensor. The bench reports what it measured; the notes say which
  rows those are.

## The rounds

| Round | Paired | Ahead | Behind | Geomean | What changed |
| --- | ---: | ---: | ---: | ---: | --- |
| v21 | 659 | 390 | 267 | 1.117x | foreach scalar entries name their form |
| v22 | 659 | 361 | 297 | 1.108x | quiet round, used to prove the noise floor |
| v23 | 659 | 388 | 271 | 1.150x | the launch worker spins instead of parking |
| v24 | 659 | 435 | 224 | 1.155x | the fused PReLU backward kernel is built and reached |

The per-round notes carry the mechanism and the single-point measurements:

- [v24](bench/report-v24-notes.md) — the missing Ascend C library, and the
  `aclnnPreluBackward` shape contract that rules it out
  ([paired rows](bench/report-v24.csv))
- [v23](bench/report-v23-notes.md) — the 15 µs wake, and two rows that turned
  out to be measurement or a CPU fallback ([paired rows](bench/report-v23.csv))
- [v21](bench/report-v21-notes.md) — the exception probing in the generated
  bindings ([paired rows](bench/report-cloud-v21.csv))

A `report-*.csv` row is one case: `name`, `family`, `tp_ms`, `torch_ms`, the
ratio, and the parity verdict taken by re-running the case against the host.
The file is the same one the bench wrote, so the table above can be checked
row by row rather than trusted.

## Reproducing a round

The reports name the environment they were taken in (CANN version, card,
`iters`/`samples`). `tools/device_acceptance.sh --bench 60` runs the same suite
and writes a report next to the run, which is the artifact to attach when a
number is quoted in a pull request.
