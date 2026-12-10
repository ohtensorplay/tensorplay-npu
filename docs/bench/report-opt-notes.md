# NPU kernel optimizations, pass 2

Same input synthesis, same per-family isolation, same 40 iterations / 3 samples
as `report-base.md`. The reference side is the earlier `cur-torch` run; this
pass only re-measured the device side.

## Totals

| | base | this pass |
|---|---|---|
| paired operators | 601 | 601 |
| ahead | 365 | **394** |
| behind | 236 | **207** |
| geomean speedup | 1.094x | **1.153x** |

Per-operator deltas outside the noise band (±20%) are dominated by run-to-run
variance: the two runs are different sessions on a shared dev machine, so only
the operators listed below should be read as code effects. Every one of them
was re-measured individually.

## Operators changed on purpose

| operator | base | now | cause of the gap |
|---|---|---|---|
| `lerp` | 0.55x | **1.17x** | was subtract-scale-add, three launches; now one `aclnnLerps` |
| `lerp.Tensor` | 0.53x | **1.13x** | same, one `aclnnLerp` |
| `lerp_.Scalar` | 0.17x | **1.12x** | was dense result plus a copy back; now one `aclnnInplaceLerps` |
| `lerp_.Tensor` | 0.15x | **0.96x** | same, one `aclnnInplaceLerp` |
| `_foreach_lerp_.ScalarList` | 0.10x | **0.54x** | three launches per element became one `aclnnInplaceLerps` per element |
| `_foreach_lerp.ScalarList` | 0.35x | **0.73x** | same, out-of-place form |
| `square_` | 0.23x | **1.20x** | read a dense product then copied back; now one `aclnnMul` writing the operand |
| `cumprod_` | 0.36x | **1.22x** | same shape, one `aclnnInplaceCumprod` |
| `bitwise_or_.Tensor` | 0.36x | **1.50x** | the library has `aclnnInplaceBitwiseOrTensor`; the kernel used the copy path |
| `bitwise_or_.Scalar` | 0.50x | **2.24x** | same, `aclnnInplaceBitwiseOrScalar` |
| `isreal` | 0.32x | **1.60x** | built the plane of true on the host; now one device fill |
| `trace` | 0.18x | **0.87x** | refused rectangular operands and computed on the host; now diagonal + `aclnnReduceSum` |
| `l1_loss` | 0.11x | **0.66x** | an integer target failed the same-dtype guard, so the loss ran on the host; now the target promotes to the float type |
| `smooth_l1_loss` | — | measured 0.038 ms | same promotion, one `aclnnSmoothL1Loss` |
| `soft_margin_loss` | — | measured 0.037 ms | same promotion, one `aclnnSoftMarginLoss` |

## Correctness bug fixed on the way

Four self-referential in-place helpers computed a *fresh* dense buffer with an
operator that reads its first operand (`pair_self_ref`, `triple_self_ref`,
`lerp_.*` before this pass). Any strided destination therefore got a result
computed from uninitialised memory. `floor_divide_` and `lerp_` on a transposed
view returned garbage; both now match `torch` exactly. The dense buffer now
starts as a copy of the destination (or the reading form writes it directly).

## Where the remaining 207 sit

The device-side launch count per operator was traced (`TP_NPU_TRACE=1`) for
the worst of them:

- **No launch at all — the kernel ran on the host** (worst offenders:
  `gcd`, `gcd_`, `_adaptive_avg_pool3d`, `_adaptive_avg_pool3d_backward`,
  `fft_fft`, `fft_rfft`, `_foreach_clamp_max.List`, `hinge_embedding_loss`,
  `margin_ranking_loss`, `poisson_nll_loss`). Every one of these is a
  few-hundred-µs round trip; a native path brings them to ~20–40 µs.
- **One launch, still behind** (`cummin`, `_cummin_helper`, `_cummax_helper`,
  `logsumexp`, `roll`, `median`, `scatter_add_`, `_upsample_nearest_exact2d`):
  these pay descriptor/host overhead rather than extra launches.
- **Genuinely multi-launch** (`logcumsumexp` = 33 launches per call via a
  log-addexp scan, `_prelu_kernel_backward` = 6). Both want a fused
  formulation, not another arithmetic rearrangement.

`gcd`/`gcd_` are not winnable by promotion: `aclnnGcd` refuses floats and
`torch.gcd` has no float kernel at all (`gcd_cpu not implemented for 'Float'`).
