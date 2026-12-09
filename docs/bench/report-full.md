# TensorPlay NPU vs the reference NPU backend — full registration sweep

- registered operators swept: **1096**
- measured on both sides, one process per side: **604**
- numerically matching: **604**
- measured but mismatched: **0**
- faster than the reference (more than 5%): **228**
- within +-5%: **127**
- slower than the reference: **249**
- geometric-mean speedup: **1.04x**
- median speedup: **0.98x**
- kept on the host by design: **4**

- ratio deciles: p10 0.63x, p50 0.98x, p90 1.64x

Both sides run on the device.  A backend that has run the other backend's
kernels launches its own work about three times slower in the same process,
so each side is measured in a process that has never run the other.  The
match column compares the device result against the host reference on the
same inputs.

- measured: 604
- unpaired (bad inputs): 262
- unpaired (no reference): 179
- unpaired (tp failed): 46
- unpaired (host fallback): 4
- unpaired (faulted): 1

## Match failures

Every operator measured on both sides returns the reference values.

## By family

| family | measured | faster | within 5% | slower | geomean |
| --- | ---: | ---: | ---: | ---: | ---: |
| ActivationKernels | 41 | 7 | 17 | 17 | 1.00x |
| AmpKernels | 1 | 1 | 0 | 0 | 1.59x |
| BinaryKernels | 150 | 66 | 46 | 38 | 1.13x |
| ConvPoolKernels | 30 | 5 | 6 | 19 | 0.78x |
| CopyKernels | 6 | 4 | 0 | 2 | 1.31x |
| FakeQuantKernels | 6 | 2 | 0 | 4 | 1.33x |
| ForeachKernels | 78 | 37 | 4 | 37 | 0.96x |
| FusionKernels | 1 | 0 | 0 | 1 | 0.54x |
| IndexKernels | 31 | 13 | 7 | 11 | 0.96x |
| LogicalKernels | 32 | 10 | 6 | 16 | 1.04x |
| LossKernels | 7 | 0 | 0 | 7 | 0.41x |
| MatmulKernels | 11 | 7 | 3 | 1 | 1.39x |
| MiscKernels | 5 | 2 | 0 | 3 | 0.87x |
| NormalizationKernels | 3 | 2 | 0 | 1 | 1.99x |
| QuantizerKernels | 2 | 2 | 0 | 0 | 8.86x |
| RandomKernels | 2 | 0 | 0 | 2 | 0.60x |
| ReduceKernels | 32 | 14 | 5 | 13 | 0.95x |
| SelectKernels | 12 | 6 | 0 | 6 | 0.86x |
| ShapeKernels | 35 | 28 | 3 | 4 | 1.56x |
| SparseKernels | 1 | 1 | 0 | 0 | 1.23x |
| SpectralKernels | 2 | 0 | 0 | 2 | 0.56x |
| UnaryKernels | 116 | 21 | 30 | 65 | 1.01x |

## Largest wins

| operator | family | TP ms | reference ms | ratio |
| --- | --- | ---: | ---: | ---: |
| dequantize.self | QuantizerKernels | 0.0012 | 0.0877 | 73.45x |
| hardswish_backward | ActivationKernels | 0.0230 | 0.4501 | 19.56x |
| floor_divide_.Scalar | BinaryKernels | 0.0146 | 0.2381 | 16.27x |
| fmod_.Scalar | BinaryKernels | 0.0150 | 0.2395 | 15.96x |
| linalg_slogdet | MatmulKernels | 0.0415 | 0.5820 | 14.04x |
| fmod.Scalar | BinaryKernels | 0.0233 | 0.2401 | 10.31x |
| floor_divide.Scalar | BinaryKernels | 0.0235 | 0.2394 | 10.17x |
| pixel_shuffle | ShapeKernels | 0.0070 | 0.0604 | 8.66x |
| pixel_unshuffle | ShapeKernels | 0.0074 | 0.0609 | 8.21x |
| copysign.Scalar | BinaryKernels | 0.0236 | 0.1642 | 6.97x |
| heaviside | BinaryKernels | 0.0226 | 0.1569 | 6.96x |
| repeat | ShapeKernels | 0.0035 | 0.0232 | 6.64x |
| _foreach_copy_ | ForeachKernels | 0.0158 | 0.0958 | 6.05x |
| bitwise_left_shift_.Tensor | BinaryKernels | 0.0280 | 0.1379 | 4.92x |
| bitwise_right_shift_.Tensor | BinaryKernels | 0.0304 | 0.1408 | 4.64x |
| fake_quantize_per_channel_affine | FakeQuantKernels | 0.0473 | 0.2184 | 4.62x |
| fake_quantize_per_channel_affine_cachemask | FakeQuantKernels | 0.0487 | 0.2105 | 4.32x |
| copy_ | CopyKernels | 0.0067 | 0.0288 | 4.31x |
| max_pool2d | ConvPoolKernels | 0.0272 | 0.1129 | 4.15x |
| lgamma_ | UnaryKernels | 0.0281 | 0.1142 | 4.06x |
| bitwise_left_shift.Tensor | BinaryKernels | 0.0417 | 0.1638 | 3.92x |
| digamma_ | UnaryKernels | 0.0290 | 0.1086 | 3.74x |
| bitwise_right_shift.Tensor | BinaryKernels | 0.0423 | 0.1514 | 3.58x |
| digamma | UnaryKernels | 0.0367 | 0.1267 | 3.46x |
| renorm_ | NormalizationKernels | 0.0240 | 0.0828 | 3.45x |

## Largest gaps

| operator | family | TP ms | reference ms | ratio |
| --- | --- | ---: | ---: | ---: |
| _foreach_lerp_.ScalarList | ForeachKernels | 0.3209 | 0.0289 | 0.09x |
| l1_loss | LossKernels | 0.2115 | 0.0226 | 0.11x |
| _adaptive_avg_pool3d_backward | ConvPoolKernels | 0.1977 | 0.0264 | 0.13x |
| _adaptive_avg_pool3d | ConvPoolKernels | 0.1948 | 0.0279 | 0.14x |
| lerp_.Tensor | BinaryKernels | 0.0935 | 0.0153 | 0.16x |
| trace | ShapeKernels | 0.1187 | 0.0195 | 0.16x |
| lerp_.Scalar | BinaryKernels | 0.0929 | 0.0169 | 0.18x |
| bitwise_or_.Tensor | BinaryKernels | 0.0558 | 0.0173 | 0.31x |
| isreal | MiscKernels | 0.0731 | 0.0227 | 0.31x |
| _prelu_kernel_backward | ActivationKernels | 0.1026 | 0.0337 | 0.33x |
| margin_ranking_loss | LossKernels | 0.2806 | 0.0939 | 0.33x |
| poisson_nll_loss | LossKernels | 0.2344 | 0.0816 | 0.35x |
| _prelu_kernel | ActivationKernels | 0.0561 | 0.0197 | 0.35x |
| _foreach_lerp.ScalarList | ForeachKernels | 0.1462 | 0.0534 | 0.37x |
| grid_sampler_2d | ConvPoolKernels | 0.0620 | 0.0232 | 0.38x |
| bitwise_or_.Scalar | BinaryKernels | 0.0555 | 0.0231 | 0.42x |
| logsumexp | ReduceKernels | 0.0672 | 0.0317 | 0.47x |
| _upsample_nearest_exact2d | ConvPoolKernels | 0.0623 | 0.0305 | 0.49x |
| _foreach_mul_.Scalar | ForeachKernels | 0.0404 | 0.0204 | 0.51x |
| embedding_dense_backward | ConvPoolKernels | 0.0498 | 0.0251 | 0.51x |
| lerp.Tensor | BinaryKernels | 0.0506 | 0.0257 | 0.51x |
| cummin | IndexKernels | 0.0762 | 0.0389 | 0.51x |
| std | ReduceKernels | 0.0443 | 0.0227 | 0.51x |
| hinge_embedding_loss | LossKernels | 0.2641 | 0.1364 | 0.52x |
| var | ReduceKernels | 0.0464 | 0.0242 | 0.52x |

## Every operator

| operator | family | status | TP ms | reference ms | ratio | match | note |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| _foreach_lerp_.ScalarList | ForeachKernels | measured | 0.3209 | 0.0289 | 0.09x | pass | |
| l1_loss | LossKernels | measured | 0.2115 | 0.0226 | 0.11x | pass | |
| _adaptive_avg_pool3d_backward | ConvPoolKernels | measured | 0.1977 | 0.0264 | 0.13x | pass | |
| _adaptive_avg_pool3d | ConvPoolKernels | measured | 0.1948 | 0.0279 | 0.14x | pass | |
| lerp_.Tensor | BinaryKernels | measured | 0.0935 | 0.0153 | 0.16x | pass | |
| trace | ShapeKernels | measured | 0.1187 | 0.0195 | 0.16x | pass | |
| lerp_.Scalar | BinaryKernels | measured | 0.0929 | 0.0169 | 0.18x | pass | |
| bitwise_or_.Tensor | BinaryKernels | measured | 0.0558 | 0.0173 | 0.31x | pass | |
| isreal | MiscKernels | measured | 0.0731 | 0.0227 | 0.31x | pass | |
| _prelu_kernel_backward | ActivationKernels | measured | 0.1026 | 0.0337 | 0.33x | pass | |
| margin_ranking_loss | LossKernels | measured | 0.2806 | 0.0939 | 0.33x | pass | |
| poisson_nll_loss | LossKernels | measured | 0.2344 | 0.0816 | 0.35x | pass | |
| _prelu_kernel | ActivationKernels | measured | 0.0561 | 0.0197 | 0.35x | pass | |
| _foreach_lerp.ScalarList | ForeachKernels | measured | 0.1462 | 0.0534 | 0.37x | pass | |
| grid_sampler_2d | ConvPoolKernels | measured | 0.0620 | 0.0232 | 0.38x | pass | |
| bitwise_or_.Scalar | BinaryKernels | measured | 0.0555 | 0.0231 | 0.42x | pass | |
| logsumexp | ReduceKernels | measured | 0.0672 | 0.0317 | 0.47x | pass | |
| _upsample_nearest_exact2d | ConvPoolKernels | measured | 0.0623 | 0.0305 | 0.49x | pass | |
| _foreach_mul_.Scalar | ForeachKernels | measured | 0.0404 | 0.0204 | 0.51x | pass | |
| embedding_dense_backward | ConvPoolKernels | measured | 0.0498 | 0.0251 | 0.51x | pass | |
| lerp.Tensor | BinaryKernels | measured | 0.0506 | 0.0257 | 0.51x | pass | |
| cummin | IndexKernels | measured | 0.0762 | 0.0389 | 0.51x | pass | |
| std | ReduceKernels | measured | 0.0443 | 0.0227 | 0.51x | pass | |
| hinge_embedding_loss | LossKernels | measured | 0.2641 | 0.1364 | 0.52x | pass | |
| var | ReduceKernels | measured | 0.0464 | 0.0242 | 0.52x | pass | |
| adaptive_avg_pool3d | ConvPoolKernels | measured | 0.0524 | 0.0274 | 0.52x | pass | |
| glu_backward | ActivationKernels | measured | 0.0433 | 0.0226 | 0.52x | pass | |
| adaptive_avg_pool1d | ConvPoolKernels | measured | 0.0633 | 0.0334 | 0.53x | pass | |
| fft_fft | SpectralKernels | measured | 0.1664 | 0.0879 | 0.53x | pass | |
| lerp | BinaryKernels | measured | 0.0498 | 0.0265 | 0.53x | pass | |
| roll | ShapeKernels | measured | 0.0659 | 0.0353 | 0.54x | pass | |
| scaled_dot_product_attention | FusionKernels | measured | 0.4000 | 0.2152 | 0.54x | pass | |
| _foreach_addcmul.Scalar | ForeachKernels | measured | 0.0842 | 0.0458 | 0.54x | pass | |
| _foreach_addcdiv.Scalar | ForeachKernels | measured | 0.0826 | 0.0450 | 0.54x | pass | |
| _foreach_addcdiv_.Scalar | ForeachKernels | measured | 0.0510 | 0.0280 | 0.55x | pass | |
| _foreach_mul.Scalar | ForeachKernels | measured | 0.0696 | 0.0383 | 0.55x | pass | |
| _foreach_addcmul_.Scalar | ForeachKernels | measured | 0.0499 | 0.0281 | 0.56x | pass | |
| adaptive_avg_pool2d | ConvPoolKernels | measured | 0.0550 | 0.0311 | 0.57x | pass | |
| triplet_margin_loss | LossKernels | measured | 0.2334 | 0.1334 | 0.57x | pass | |
| embedding_backward | ConvPoolKernels | measured | 0.0467 | 0.0267 | 0.57x | pass | |
| fft_rfft | SpectralKernels | measured | 0.1523 | 0.0898 | 0.59x | pass | |
| _foreach_norm.Scalar | ForeachKernels | measured | 0.0927 | 0.0548 | 0.59x | pass | |
| randn_like | RandomKernels | measured | 0.1100 | 0.0652 | 0.59x | fail: max|diff|=4.47 | |
| nanmedian.dim | SelectKernels | measured | 0.0547 | 0.0325 | 0.59x | pass | |
| _adaptive_avg_pool2d_backward | ConvPoolKernels | measured | 0.0587 | 0.0349 | 0.59x | pass | |
| fake_quantize_per_tensor_affine_cachemask_backward | FakeQuantKernels | measured | 0.0344 | 0.0207 | 0.60x | pass | |
| _foreach_pow.List | ForeachKernels | measured | 0.1062 | 0.0641 | 0.60x | pass | |
| fake_quantize_per_channel_affine_cachemask_backward | FakeQuantKernels | measured | 0.0341 | 0.0206 | 0.60x | pass | |
| rand_like | RandomKernels | measured | 0.1050 | 0.0636 | 0.61x | fail: max|diff|=0.974 | |
| scatter_.value | IndexKernels | measured | 0.1898 | 0.1151 | 0.61x | pass | |
| scatter_.src | IndexKernels | measured | 0.1598 | 0.0971 | 0.61x | pass | |
| _foreach_div.List | ForeachKernels | measured | 0.1901 | 0.1161 | 0.61x | pass | |
| median | SelectKernels | measured | 0.0336 | 0.0205 | 0.61x | pass | |
| _foreach_clamp_max.List | ForeachKernels | measured | 0.1049 | 0.0647 | 0.62x | pass | |
| _foreach_clamp_min.List | ForeachKernels | measured | 0.1051 | 0.0650 | 0.62x | pass | |
| isnan | LogicalKernels | measured | 0.0378 | 0.0234 | 0.62x | pass | |
| subtract_.Tensor | BinaryKernels | measured | 0.0273 | 0.0169 | 0.62x | pass | |
| subtract_.Scalar | BinaryKernels | measured | 0.0248 | 0.0154 | 0.62x | pass | |
| _adaptive_avg_pool2d | ConvPoolKernels | measured | 0.0542 | 0.0337 | 0.62x | pass | |
| nanmedian | SelectKernels | measured | 0.0410 | 0.0257 | 0.63x | pass | |
| norm | ReduceKernels | measured | 0.0364 | 0.0229 | 0.63x | pass | |
| huber_loss | LossKernels | measured | 0.2580 | 0.1620 | 0.63x | pass | |
| scatter_add_ | IndexKernels | measured | 0.1585 | 0.0996 | 0.63x | pass | |
| _foreach_maximum.List | ForeachKernels | measured | 0.1047 | 0.0668 | 0.64x | pass | |
| div.Tensor_mode | BinaryKernels | measured | 0.0399 | 0.0257 | 0.64x | pass | |
| _foreach_minimum.List | ForeachKernels | measured | 0.1019 | 0.0658 | 0.65x | pass | |
| sinc | UnaryKernels | measured | 0.0388 | 0.0251 | 0.65x | pass | |
| median.dim | SelectKernels | measured | 0.0613 | 0.0403 | 0.66x | pass | |
| divide.Tensor_mode | BinaryKernels | measured | 0.0395 | 0.0260 | 0.66x | pass | |
| var_mean | ReduceKernels | measured | 0.0382 | 0.0255 | 0.67x | pass | |
| _foreach_mul.List | ForeachKernels | measured | 0.1662 | 0.1128 | 0.68x | pass | |
| _foreach_div_.List | ForeachKernels | measured | 0.1361 | 0.0926 | 0.68x | pass | |
| count_nonzero | SelectKernels | measured | 0.0492 | 0.0338 | 0.69x | pass | |
| div.Scalar_mode | BinaryKernels | measured | 0.0391 | 0.0269 | 0.69x | pass | |
| _foreach_addcmul_.ScalarList | ForeachKernels | measured | 0.0495 | 0.0341 | 0.69x | pass | |
| kthvalue | SelectKernels | measured | 0.0396 | 0.0275 | 0.69x | pass | |
| trapezoid | MiscKernels | measured | 0.1405 | 0.0976 | 0.69x | pass | |
| bitwise_and.Scalar | BinaryKernels | measured | 0.0306 | 0.0214 | 0.70x | pass | |
| std_mean | ReduceKernels | measured | 0.0386 | 0.0271 | 0.70x | pass | |
| all | LogicalKernels | measured | 0.0301 | 0.0213 | 0.71x | pass | |
| pairwise_distance | ReduceKernels | measured | 0.0757 | 0.0538 | 0.71x | pass | |
| avg_pool2d | ConvPoolKernels | measured | 0.1426 | 0.1025 | 0.72x | pass | |
| divide.Scalar_mode | BinaryKernels | measured | 0.0391 | 0.0281 | 0.72x | pass | |
| _cummin_helper | IndexKernels | measured | 0.0557 | 0.0401 | 0.72x | pass | |
| sinc_ | UnaryKernels | measured | 0.0295 | 0.0213 | 0.72x | pass | |
| _foreach_maximum_.Scalar | ForeachKernels | measured | 0.0340 | 0.0248 | 0.73x | pass | |
| _foreach_div.Scalar | ForeachKernels | measured | 0.1610 | 0.1179 | 0.73x | pass | |
| div_.Tensor | BinaryKernels | measured | 0.0187 | 0.0137 | 0.73x | pass | |
| embedding | ConvPoolKernels | measured | 0.0312 | 0.0230 | 0.74x | pass | |
| _foreach_minimum_.List | ForeachKernels | measured | 0.0639 | 0.0472 | 0.74x | pass | |
| _foreach_minimum_.Scalar | ForeachKernels | measured | 0.0335 | 0.0248 | 0.74x | pass | |
| _foreach_maximum_.List | ForeachKernels | measured | 0.0652 | 0.0485 | 0.74x | pass | |
| argmin | IndexKernels | measured | 0.0309 | 0.0230 | 0.75x | pass | |
| avg_pool1d | ConvPoolKernels | measured | 0.0542 | 0.0406 | 0.75x | pass | |
| tril_ | ShapeKernels | measured | 0.0191 | 0.0143 | 0.75x | pass | |
| _foreach_clamp_min_.Scalar | ForeachKernels | measured | 0.0336 | 0.0252 | 0.75x | pass | |
| logcumsumexp | IndexKernels | measured | 0.1603 | 0.1213 | 0.76x | pass | |
| _foreach_addcdiv_.ScalarList | ForeachKernels | measured | 0.0501 | 0.0379 | 0.76x | pass | |
| _foreach_clamp_max_.Scalar | ForeachKernels | measured | 0.0333 | 0.0252 | 0.76x | pass | |
| any | LogicalKernels | measured | 0.0294 | 0.0223 | 0.76x | pass | |
| _foreach_clamp_min_.List | ForeachKernels | measured | 0.0638 | 0.0487 | 0.76x | pass | |
| _foreach_mul_.List | ForeachKernels | measured | 0.1191 | 0.0911 | 0.76x | pass | |
| divide_.Tensor | BinaryKernels | measured | 0.0182 | 0.0140 | 0.77x | pass | |
| cumulative_trapezoid | MiscKernels | measured | 0.1272 | 0.0980 | 0.77x | pass | |
| adaptive_max_pool3d | ConvPoolKernels | measured | 0.0388 | 0.0300 | 0.77x | pass | |
| _foreach_clamp_max_.List | ForeachKernels | measured | 0.0626 | 0.0484 | 0.77x | pass | |
| addmm | MatmulKernels | measured | 0.0307 | 0.0238 | 0.78x | pass | |
| _foreach_add_.ScalarList | ForeachKernels | measured | 0.0496 | 0.0390 | 0.78x | pass | |
| min.dim | ReduceKernels | measured | 0.0348 | 0.0275 | 0.79x | pass | |
| any.dim | LogicalKernels | measured | 0.0313 | 0.0249 | 0.80x | pass | |
| all.dim | LogicalKernels | measured | 0.0309 | 0.0246 | 0.80x | pass | |
| _foreach_lerp.List | ForeachKernels | measured | 0.1682 | 0.1346 | 0.80x | pass | |
| _foreach_div_.Scalar | ForeachKernels | measured | 0.1193 | 0.0957 | 0.80x | pass | |
| embedding_renorm_ | NormalizationKernels | measured | 0.1656 | 0.1329 | 0.80x | pass | |
| log10_ | UnaryKernels | measured | 0.0143 | 0.0115 | 0.81x | pass | |
| hardtanh_backward | ActivationKernels | measured | 0.0594 | 0.0482 | 0.81x | pass | |
| logical_and_ | LogicalKernels | measured | 0.0152 | 0.0124 | 0.81x | pass | |
| mul_.Tensor | BinaryKernels | measured | 0.0160 | 0.0131 | 0.82x | pass | |
| relu6_ | ActivationKernels | measured | 0.0143 | 0.0118 | 0.82x | pass | |
| multilabel_margin_loss_forward | LossKernels | measured | 0.0325 | 0.0269 | 0.83x | pass | |
| sort | IndexKernels | measured | 0.0338 | 0.0279 | 0.83x | pass | |
| fake_quantize_per_tensor_affine | FakeQuantKernels | measured | 0.1689 | 0.1418 | 0.84x | pass | |
| std.dim | ReduceKernels | measured | 0.0350 | 0.0295 | 0.84x | pass | |
| sort.stable | IndexKernels | measured | 0.0355 | 0.0299 | 0.84x | pass | |
| aminmax | ReduceKernels | measured | 0.0379 | 0.0319 | 0.84x | pass | |
| _foreach_pow_.List | ForeachKernels | measured | 0.0561 | 0.0474 | 0.84x | pass | |
| frac | UnaryKernels | measured | 0.0226 | 0.0191 | 0.85x | pass | |
| hardsigmoid_ | ActivationKernels | measured | 0.0134 | 0.0114 | 0.85x | pass | |
| tanh_ | UnaryKernels | measured | 0.0128 | 0.0109 | 0.85x | pass | |
| fill_.Scalar | CopyKernels | measured | 0.0160 | 0.0137 | 0.85x | pass | |
| mish_ | ActivationKernels | measured | 0.0136 | 0.0117 | 0.86x | pass | |
| masked_fill | LogicalKernels | measured | 0.0675 | 0.0580 | 0.86x | pass | |
| var.dim | ReduceKernels | measured | 0.0334 | 0.0288 | 0.86x | pass | |
| log_ | UnaryKernels | measured | 0.0128 | 0.0111 | 0.87x | pass | |
| masked_fill.Scalar | LogicalKernels | measured | 0.0690 | 0.0599 | 0.87x | pass | |
| upsample_bilinear2d | ConvPoolKernels | measured | 0.0327 | 0.0284 | 0.87x | pass | |
| frobenius_norm.dim | ReduceKernels | measured | 0.0350 | 0.0306 | 0.87x | pass | |
| divide_.Scalar | BinaryKernels | measured | 0.0165 | 0.0144 | 0.88x | pass | |
| true_divide_.Tensor | BinaryKernels | measured | 0.0170 | 0.0149 | 0.88x | pass | |
| sin_ | UnaryKernels | measured | 0.0125 | 0.0110 | 0.88x | pass | |
| trunc_ | UnaryKernels | measured | 0.0128 | 0.0113 | 0.88x | pass | |
| erfinv | UnaryKernels | measured | 0.0202 | 0.0178 | 0.88x | pass | |
| erf_ | UnaryKernels | measured | 0.0123 | 0.0108 | 0.88x | pass | |
| where.ScalarSelf | LogicalKernels | measured | 0.0502 | 0.0444 | 0.88x | pass | |
| cumsum | IndexKernels | measured | 0.0273 | 0.0241 | 0.88x | pass | |
| hardsigmoid | ActivationKernels | measured | 0.0216 | 0.0191 | 0.88x | pass | |
| where.ScalarOther | LogicalKernels | measured | 0.0501 | 0.0443 | 0.89x | pass | |
| silu | UnaryKernels | measured | 0.0202 | 0.0179 | 0.89x | pass | |
| cosh_ | UnaryKernels | measured | 0.0130 | 0.0115 | 0.89x | pass | |
| asin_ | UnaryKernels | measured | 0.0128 | 0.0114 | 0.89x | pass | |
| tan_ | UnaryKernels | measured | 0.0127 | 0.0112 | 0.89x | pass | |
| hardsigmoid_backward | ActivationKernels | measured | 0.0229 | 0.0203 | 0.89x | pass | |
| sub_.Tensor | BinaryKernels | measured | 0.0180 | 0.0160 | 0.89x | pass | |
| cos_ | UnaryKernels | measured | 0.0124 | 0.0111 | 0.89x | pass | |
| bitwise_and.Scalar_Tensor | BinaryKernels | measured | 0.0306 | 0.0273 | 0.89x | pass | |
| mul.Tensor | BinaryKernels | measured | 0.0250 | 0.0223 | 0.89x | pass | |
| arctanh_ | UnaryKernels | measured | 0.0123 | 0.0110 | 0.90x | pass | |
| zero_ | CopyKernels | measured | 0.0142 | 0.0127 | 0.90x | pass | |
| ceil_ | UnaryKernels | measured | 0.0130 | 0.0117 | 0.90x | pass | |
| selu_ | ActivationKernels | measured | 0.0133 | 0.0119 | 0.90x | pass | |
| round_ | UnaryKernels | measured | 0.0132 | 0.0119 | 0.90x | pass | |
| exp2 | UnaryKernels | measured | 0.0202 | 0.0182 | 0.90x | pass | |
| silu_ | UnaryKernels | measured | 0.0129 | 0.0116 | 0.90x | pass | |
| logical_or | LogicalKernels | measured | 0.0240 | 0.0217 | 0.90x | pass | |
| erfc_ | UnaryKernels | measured | 0.0126 | 0.0114 | 0.90x | pass | |
| _foreach_addcmul.ScalarList | ForeachKernels | measured | 0.0644 | 0.0583 | 0.91x | pass | |
| relu_ | UnaryKernels | measured | 0.0126 | 0.0114 | 0.91x | pass | |
| sinh | UnaryKernels | measured | 0.0201 | 0.0182 | 0.91x | pass | |
| sigmoid | UnaryKernels | measured | 0.0206 | 0.0187 | 0.91x | pass | |
| reciprocal | UnaryKernels | measured | 0.0196 | 0.0178 | 0.91x | pass | |
| sgn | UnaryKernels | measured | 0.0198 | 0.0180 | 0.91x | pass | |
| acos_ | UnaryKernels | measured | 0.0126 | 0.0115 | 0.91x | pass | |
| floor | UnaryKernels | measured | 0.0199 | 0.0181 | 0.91x | pass | |
| _foreach_sub_.ScalarList | ForeachKernels | measured | 0.0476 | 0.0434 | 0.91x | pass | |
| exp | UnaryKernels | measured | 0.0207 | 0.0188 | 0.91x | pass | |
| threshold_backward | UnaryKernels | measured | 0.0225 | 0.0205 | 0.91x | pass | |
| expm1 | UnaryKernels | measured | 0.0204 | 0.0186 | 0.91x | pass | |
| sinh_ | UnaryKernels | measured | 0.0123 | 0.0113 | 0.91x | pass | |
| logical_not_ | LogicalKernels | measured | 0.0132 | 0.0121 | 0.91x | pass | |
| atanh_ | UnaryKernels | measured | 0.0123 | 0.0113 | 0.91x | pass | |
| clamp_max_.Tensor | BinaryKernels | measured | 0.0143 | 0.0130 | 0.91x | pass | |
| div.Tensor | BinaryKernels | measured | 0.0244 | 0.0223 | 0.91x | pass | |
| arctan_ | UnaryKernels | measured | 0.0122 | 0.0112 | 0.91x | pass | |
| floor_ | UnaryKernels | measured | 0.0128 | 0.0117 | 0.92x | pass | |
| where.Scalar | LogicalKernels | measured | 0.0642 | 0.0588 | 0.92x | pass | |
| negative | UnaryKernels | measured | 0.0215 | 0.0197 | 0.92x | pass | |
| masked_fill_.Scalar | LogicalKernels | measured | 0.0162 | 0.0148 | 0.92x | pass | |
| hardswish_ | ActivationKernels | measured | 0.0128 | 0.0117 | 0.92x | pass | |
| remainder_.Tensor | BinaryKernels | measured | 0.0154 | 0.0142 | 0.92x | pass | |
| div_.Scalar | BinaryKernels | measured | 0.0166 | 0.0153 | 0.92x | pass | |
| multiply_.Tensor | BinaryKernels | measured | 0.0154 | 0.0142 | 0.92x | pass | |
| acos | UnaryKernels | measured | 0.0199 | 0.0183 | 0.92x | pass | |
| fake_quantize_per_tensor_affine_cachemask | FakeQuantKernels | measured | 0.1653 | 0.1524 | 0.92x | pass | |
| neg | UnaryKernels | measured | 0.0207 | 0.0191 | 0.92x | pass | |
| clamp_min_.Tensor | BinaryKernels | measured | 0.0148 | 0.0136 | 0.92x | pass | |
| rrelu_with_noise_ | ActivationKernels | measured | 0.0639 | 0.0591 | 0.92x | pass | |
| atan_ | UnaryKernels | measured | 0.0124 | 0.0115 | 0.93x | pass | |
| asinh_ | UnaryKernels | measured | 0.0123 | 0.0114 | 0.93x | pass | |
| sign_ | UnaryKernels | measured | 0.0125 | 0.0116 | 0.93x | pass | |
| relu | UnaryKernels | measured | 0.0202 | 0.0188 | 0.93x | pass | |
| log10 | UnaryKernels | measured | 0.0196 | 0.0182 | 0.93x | pass | |
| true_divide.Tensor | BinaryKernels | measured | 0.0240 | 0.0223 | 0.93x | pass | |
| fmod_.Tensor | BinaryKernels | measured | 0.0153 | 0.0143 | 0.93x | pass | |
| tanh_backward | UnaryKernels | measured | 0.0212 | 0.0197 | 0.93x | pass | |
| masked_scatter | LogicalKernels | measured | 0.0721 | 0.0671 | 0.93x | pass | |
| scatter_reduce_.two | IndexKernels | measured | 0.2208 | 0.2055 | 0.93x | pass | |
| acosh_ | UnaryKernels | measured | 0.0124 | 0.0116 | 0.93x | pass | |
| tanh | UnaryKernels | measured | 0.0194 | 0.0181 | 0.93x | pass | |
| expm1_ | UnaryKernels | measured | 0.0121 | 0.0113 | 0.93x | pass | |
| square | UnaryKernels | measured | 0.0232 | 0.0216 | 0.93x | pass | |
| add_.Tensor | BinaryKernels | measured | 0.0175 | 0.0163 | 0.93x | pass | |
| trunc | UnaryKernels | measured | 0.0198 | 0.0185 | 0.93x | pass | |
| bitwise_right_shift.Scalar_Tensor | BinaryKernels | measured | 0.1518 | 0.1418 | 0.93x | pass | |
| log2 | UnaryKernels | measured | 0.0198 | 0.0185 | 0.94x | pass | |
| celu_ | ActivationKernels | measured | 0.0141 | 0.0132 | 0.94x | pass | |
| pow_.Tensor | BinaryKernels | measured | 0.0152 | 0.0142 | 0.94x | pass | |
| log2_ | UnaryKernels | measured | 0.0125 | 0.0117 | 0.94x | pass | |
| atanh | UnaryKernels | measured | 0.0198 | 0.0186 | 0.94x | pass | |
| softshrink | ActivationKernels | measured | 0.0223 | 0.0209 | 0.94x | pass | |
| atan2_ | BinaryKernels | measured | 0.0152 | 0.0142 | 0.94x | pass | |
| atan | UnaryKernels | measured | 0.0201 | 0.0189 | 0.94x | pass | |
| exp2_ | UnaryKernels | measured | 0.0124 | 0.0117 | 0.94x | pass | |
| asinh | UnaryKernels | measured | 0.0200 | 0.0188 | 0.94x | pass | |
| sigmoid_ | UnaryKernels | measured | 0.0125 | 0.0118 | 0.94x | pass | |
| exp_ | UnaryKernels | measured | 0.0120 | 0.0113 | 0.94x | pass | |
| reciprocal_ | UnaryKernels | measured | 0.0125 | 0.0118 | 0.94x | pass | |
| mul.Scalar | BinaryKernels | measured | 0.0237 | 0.0224 | 0.94x | pass | |
| silu_backward | UnaryKernels | measured | 0.0204 | 0.0193 | 0.94x | pass | |
| abs_ | UnaryKernels | measured | 0.0127 | 0.0120 | 0.94x | pass | |
| arcsin_ | UnaryKernels | measured | 0.0119 | 0.0113 | 0.94x | pass | |
| erfinv_ | UnaryKernels | measured | 0.0127 | 0.0119 | 0.94x | pass | |
| upsample_nearest2d | ConvPoolKernels | measured | 0.0294 | 0.0278 | 0.94x | pass | |
| bitwise_and_.Tensor | BinaryKernels | measured | 0.0144 | 0.0136 | 0.94x | pass | |
| _foreach_addcdiv.ScalarList | ForeachKernels | measured | 0.0644 | 0.0608 | 0.94x | pass | |
| _foreach_add.ScalarList | ForeachKernels | measured | 0.0620 | 0.0586 | 0.94x | pass | |
| max.dim | ReduceKernels | measured | 0.0321 | 0.0304 | 0.94x | pass | |
| add_.Scalar | BinaryKernels | measured | 0.0155 | 0.0147 | 0.94x | pass | |
| hardswish | ActivationKernels | measured | 0.0210 | 0.0199 | 0.95x | pass | |
| relu6 | ActivationKernels | measured | 0.0218 | 0.0206 | 0.95x | pass | |
| triu_ | ShapeKernels | measured | 0.0150 | 0.0142 | 0.95x | pass | |
| masked_fill_ | LogicalKernels | measured | 0.0163 | 0.0154 | 0.95x | pass | |
| erf | UnaryKernels | measured | 0.0199 | 0.0188 | 0.95x | pass | |
| log1p_ | UnaryKernels | measured | 0.0125 | 0.0119 | 0.95x | pass | |
| arccosh_ | UnaryKernels | measured | 0.0121 | 0.0114 | 0.95x | pass | |
| max_pool3d | ConvPoolKernels | measured | 0.0397 | 0.0376 | 0.95x | pass | |
| _upsample_nearest_exact1d | ConvPoolKernels | measured | 0.0285 | 0.0270 | 0.95x | pass | |
| bitwise_xor_.Tensor | BinaryKernels | measured | 0.0142 | 0.0134 | 0.95x | pass | |
| celu | ActivationKernels | measured | 0.0222 | 0.0211 | 0.95x | pass | |
| fmod.Tensor | BinaryKernels | measured | 0.0233 | 0.0221 | 0.95x | pass | |
| where.self | LogicalKernels | measured | 0.0250 | 0.0238 | 0.95x | pass | |
| mm | MatmulKernels | measured | 0.0228 | 0.0217 | 0.95x | pass | |
| threshold_ | ActivationKernels | measured | 0.0140 | 0.0133 | 0.95x | pass | |
| bitwise_left_shift.Scalar_Tensor | BinaryKernels | measured | 0.1563 | 0.1488 | 0.95x | pass | |
| nan_to_num | UnaryKernels | measured | 0.0197 | 0.0187 | 0.95x | pass | |
| asin | UnaryKernels | measured | 0.0195 | 0.0186 | 0.95x | pass | |
| nan_to_num_ | UnaryKernels | measured | 0.0126 | 0.0120 | 0.95x | pass | |
| triu | ShapeKernels | measured | 0.0242 | 0.0231 | 0.95x | pass | |
| leaky_relu_ | ActivationKernels | measured | 0.0137 | 0.0131 | 0.96x | pass | |
| _foreach_lerp_.List | ForeachKernels | measured | 0.1210 | 0.1158 | 0.96x | pass | |
| arctanh | UnaryKernels | measured | 0.0195 | 0.0186 | 0.96x | pass | |
| sign | UnaryKernels | measured | 0.0187 | 0.0180 | 0.96x | pass | |
| divide.Scalar | BinaryKernels | measured | 0.0246 | 0.0236 | 0.96x | pass | |
| log1p | UnaryKernels | measured | 0.0194 | 0.0186 | 0.96x | pass | |
| ceil | UnaryKernels | measured | 0.0197 | 0.0189 | 0.96x | pass | |
| maximum | BinaryKernels | measured | 0.0232 | 0.0222 | 0.96x | pass | |
| mul_.Scalar | BinaryKernels | measured | 0.0155 | 0.0149 | 0.96x | pass | |
| cosh | UnaryKernels | measured | 0.0194 | 0.0186 | 0.96x | pass | |
| _foreach_pow.ScalarList | ForeachKernels | measured | 0.0674 | 0.0647 | 0.96x | pass | |
| rsqrt | UnaryKernels | measured | 0.0206 | 0.0198 | 0.96x | pass | |
| sqrt_ | UnaryKernels | measured | 0.0124 | 0.0119 | 0.96x | pass | |
| gelu_ | UnaryKernels | measured | 0.0143 | 0.0138 | 0.96x | pass | |
| arcsinh | UnaryKernels | measured | 0.0190 | 0.0183 | 0.97x | pass | |
| elu | ActivationKernels | measured | 0.0233 | 0.0224 | 0.97x | pass | |
| erfc | UnaryKernels | measured | 0.0198 | 0.0191 | 0.97x | pass | |
| elu_backward | ActivationKernels | measured | 0.0254 | 0.0246 | 0.97x | pass | |
| vdot | MatmulKernels | measured | 0.0230 | 0.0222 | 0.97x | pass | |
| logical_or_ | LogicalKernels | measured | 0.0145 | 0.0140 | 0.97x | pass | |
| xlogy_ | BinaryKernels | measured | 0.0158 | 0.0152 | 0.97x | pass | |
| round | UnaryKernels | measured | 0.0194 | 0.0187 | 0.97x | pass | |
| acosh | UnaryKernels | measured | 0.0196 | 0.0190 | 0.97x | pass | |
| upsample_bicubic2d | ConvPoolKernels | measured | 0.0312 | 0.0302 | 0.97x | pass | |
| scatter.value | IndexKernels | measured | 0.1425 | 0.1380 | 0.97x | pass | |
| log | UnaryKernels | measured | 0.0206 | 0.0199 | 0.97x | pass | |
| sub.Scalar | BinaryKernels | measured | 0.0240 | 0.0232 | 0.97x | pass | |
| div.Scalar | BinaryKernels | measured | 0.0242 | 0.0234 | 0.97x | pass | |
| sigmoid_backward | UnaryKernels | measured | 0.0210 | 0.0203 | 0.97x | pass | |
| leaky_relu | ActivationKernels | measured | 0.0228 | 0.0222 | 0.97x | pass | |
| abs | UnaryKernels | measured | 0.0204 | 0.0198 | 0.97x | pass | |
| gcd_ | IndexKernels | measured | 0.0169 | 0.0164 | 0.97x | pass | |
| multiply.Tensor | BinaryKernels | measured | 0.0238 | 0.0232 | 0.97x | pass | |
| divide.Tensor | BinaryKernels | measured | 0.0245 | 0.0238 | 0.97x | pass | |
| bitwise_or.Tensor | BinaryKernels | measured | 0.0221 | 0.0215 | 0.97x | pass | |
| lcm | IndexKernels | measured | 0.1625 | 0.1582 | 0.97x | pass | |
| logical_xor_ | LogicalKernels | measured | 0.0153 | 0.0149 | 0.97x | pass | |
| dist | ReduceKernels | measured | 0.0412 | 0.0401 | 0.97x | pass | |
| softshrink_backward | ActivationKernels | measured | 0.0230 | 0.0224 | 0.97x | pass | |
| hardshrink | ActivationKernels | measured | 0.0215 | 0.0209 | 0.98x | pass | |
| sin | UnaryKernels | measured | 0.0199 | 0.0195 | 0.98x | pass | |
| tan | UnaryKernels | measured | 0.0196 | 0.0192 | 0.98x | pass | |
| hardtanh | ActivationKernels | measured | 0.0220 | 0.0215 | 0.98x | pass | |
| upsample_trilinear3d | ConvPoolKernels | measured | 0.0491 | 0.0481 | 0.98x | pass | |
| hardshrink_backward | ActivationKernels | measured | 0.0232 | 0.0227 | 0.98x | pass | |
| neg_ | UnaryKernels | measured | 0.0125 | 0.0123 | 0.98x | pass | |
| rsub.Tensor | BinaryKernels | measured | 0.0261 | 0.0256 | 0.98x | pass | |
| true_divide.Scalar | BinaryKernels | measured | 0.0235 | 0.0230 | 0.98x | pass | |
| minimum | BinaryKernels | measured | 0.0231 | 0.0227 | 0.98x | pass | |
| remainder.Tensor | BinaryKernels | measured | 0.0233 | 0.0229 | 0.98x | pass | |
| hardtanh_ | ActivationKernels | measured | 0.0140 | 0.0138 | 0.98x | pass | |
| frac_ | UnaryKernels | measured | 0.0148 | 0.0145 | 0.98x | pass | |
| sqrt | UnaryKernels | measured | 0.0210 | 0.0207 | 0.98x | pass | |
| scatter_reduce | IndexKernels | measured | 0.2124 | 0.2090 | 0.98x | pass | |
| dot | MatmulKernels | measured | 0.0230 | 0.0227 | 0.98x | pass | |
| less.Tensor | BinaryKernels | measured | 0.0221 | 0.0218 | 0.99x | pass | |
| conv1d | ConvPoolKernels | measured | 0.0395 | 0.0390 | 0.99x | pass | |
| add.Tensor | BinaryKernels | measured | 0.0260 | 0.0257 | 0.99x | pass | |
| sum | ReduceKernels | measured | 0.0283 | 0.0280 | 0.99x | pass | |
| arcsinh_ | UnaryKernels | measured | 0.0116 | 0.0115 | 0.99x | pass | |
| sub_.Scalar | BinaryKernels | measured | 0.0156 | 0.0154 | 0.99x | pass | |
| tril | ShapeKernels | measured | 0.0238 | 0.0236 | 0.99x | pass | |
| pdist | ReduceKernels | measured | 0.0488 | 0.0485 | 0.99x | pass | |
| bitwise_or.Scalar | BinaryKernels | measured | 0.0219 | 0.0218 | 0.99x | pass | |
| subtract.Scalar | BinaryKernels | measured | 0.0239 | 0.0238 | 1.00x | pass | |
| xlogy_.Tensor | BinaryKernels | measured | 0.0153 | 0.0152 | 1.00x | pass | |
| arctan | UnaryKernels | measured | 0.0189 | 0.0188 | 1.00x | pass | |
| rsqrt_ | UnaryKernels | measured | 0.0120 | 0.0120 | 1.00x | pass | |
| multiply_.Scalar | BinaryKernels | measured | 0.0151 | 0.0151 | 1.00x | pass | |
| bitwise_xor_.Scalar | BinaryKernels | measured | 0.0145 | 0.0145 | 1.00x | pass | |
| _aminmax.dim | ReduceKernels | measured | 0.0302 | 0.0303 | 1.00x | pass | |
| clamp_.Tensor | BinaryKernels | measured | 0.0158 | 0.0158 | 1.00x | pass | |
| cumsum_ | IndexKernels | measured | 0.0589 | 0.0592 | 1.00x | pass | |
| remainder_.Scalar | BinaryKernels | measured | 0.0185 | 0.0186 | 1.01x | pass | |
| mish_backward | ActivationKernels | measured | 0.0220 | 0.0221 | 1.01x | pass | |
| le.Scalar | BinaryKernels | measured | 0.0224 | 0.0226 | 1.01x | pass | |
| negative_ | UnaryKernels | measured | 0.0132 | 0.0133 | 1.01x | pass | |
| logical_not | LogicalKernels | measured | 0.0215 | 0.0216 | 1.01x | pass | |
| flip | ShapeKernels | measured | 0.0235 | 0.0237 | 1.01x | pass | |
| scatter_reduce.two | IndexKernels | measured | 0.2126 | 0.2145 | 1.01x | pass | |
| true_divide_.Scalar | BinaryKernels | measured | 0.0149 | 0.0151 | 1.01x | pass | |
| bitwise_and_.Scalar | BinaryKernels | measured | 0.0144 | 0.0145 | 1.01x | pass | |
| greater.Tensor | BinaryKernels | measured | 0.0215 | 0.0217 | 1.01x | pass | |
| bitwise_right_shift.Tensor_Scalar | BinaryKernels | measured | 0.1390 | 0.1406 | 1.01x | pass | |
| elu_ | ActivationKernels | measured | 0.0139 | 0.0141 | 1.01x | pass | |
| selu | ActivationKernels | measured | 0.0200 | 0.0203 | 1.01x | pass | |
| hypot | BinaryKernels | measured | 0.1588 | 0.1610 | 1.01x | pass | |
| mish | ActivationKernels | measured | 0.0213 | 0.0216 | 1.01x | pass | |
| cummax | IndexKernels | measured | 0.0562 | 0.0571 | 1.02x | pass | |
| eq.Scalar | BinaryKernels | measured | 0.0220 | 0.0224 | 1.02x | pass | |
| gt.Scalar | BinaryKernels | measured | 0.0222 | 0.0226 | 1.02x | pass | |
| subtract.Tensor | BinaryKernels | measured | 0.0256 | 0.0260 | 1.02x | pass | |
| sub.Tensor | BinaryKernels | measured | 0.0256 | 0.0261 | 1.02x | pass | |
| mean | ReduceKernels | measured | 0.0287 | 0.0292 | 1.02x | pass | |
| addcdiv | BinaryKernels | measured | 0.0279 | 0.0284 | 1.02x | pass | |
| arctan2_ | BinaryKernels | measured | 0.0146 | 0.0149 | 1.02x | pass | |
| logical_and | LogicalKernels | measured | 0.0240 | 0.0245 | 1.02x | pass | |
| _foreach_maximum.ScalarList | ForeachKernels | measured | 0.0638 | 0.0652 | 1.02x | pass | |
| softplus | ActivationKernels | measured | 0.0219 | 0.0225 | 1.03x | pass | |
| greater_equal.Tensor | BinaryKernels | measured | 0.0210 | 0.0215 | 1.03x | pass | |
| multiply.Scalar | BinaryKernels | measured | 0.0233 | 0.0240 | 1.03x | pass | |
| arccosh | UnaryKernels | measured | 0.0184 | 0.0189 | 1.03x | pass | |
| logical_xor | LogicalKernels | measured | 0.0235 | 0.0242 | 1.03x | pass | |
| conv2d | ConvPoolKernels | measured | 0.0398 | 0.0410 | 1.03x | pass | |
| ge.Scalar | BinaryKernels | measured | 0.0216 | 0.0223 | 1.03x | pass | |
| angle | UnaryKernels | measured | 0.0195 | 0.0201 | 1.03x | pass | |
| ne.Scalar | BinaryKernels | measured | 0.0219 | 0.0226 | 1.03x | pass | |
| less | BinaryKernels | measured | 0.0224 | 0.0231 | 1.03x | pass | |
| remainder.Scalar | BinaryKernels | measured | 0.0254 | 0.0264 | 1.04x | pass | |
| threshold | ActivationKernels | measured | 0.0218 | 0.0226 | 1.04x | pass | |
| pow.Tensor_Tensor | BinaryKernels | measured | 0.0224 | 0.0232 | 1.04x | pass | |
| not_equal.Tensor | BinaryKernels | measured | 0.0209 | 0.0218 | 1.04x | pass | |
| log_sigmoid | ActivationKernels | measured | 0.0218 | 0.0227 | 1.04x | pass | |
| conv3d | ConvPoolKernels | measured | 0.0416 | 0.0433 | 1.04x | pass | |
| bitwise_and.Tensor | BinaryKernels | measured | 0.0208 | 0.0217 | 1.04x | pass | |
| avg_pool3d | ConvPoolKernels | measured | 0.0367 | 0.0383 | 1.04x | pass | |
| _foreach_sub.ScalarList | ForeachKernels | measured | 0.0603 | 0.0630 | 1.04x | pass | |
| clamp_min.Tensor | BinaryKernels | measured | 0.0239 | 0.0250 | 1.05x | pass | |
| arccos | UnaryKernels | measured | 0.0187 | 0.0196 | 1.05x | pass | |
| ge.Tensor | BinaryKernels | measured | 0.0232 | 0.0243 | 1.05x | pass | |
| absolute_ | UnaryKernels | measured | 0.0126 | 0.0133 | 1.05x | pass | |
| _foreach_pow_.ScalarList | ForeachKernels | measured | 0.0446 | 0.0470 | 1.05x | pass | |
| clamp_max.Tensor | BinaryKernels | measured | 0.0237 | 0.0249 | 1.05x | pass | |
| less.Scalar | BinaryKernels | measured | 0.0218 | 0.0230 | 1.05x | pass | |
| isclose | LogicalKernels | measured | 0.0231 | 0.0244 | 1.05x | pass | |
| addcmul | BinaryKernels | measured | 0.0269 | 0.0284 | 1.05x | pass | |
| deg2rad_ | UnaryKernels | measured | 0.0159 | 0.0167 | 1.06x | pass | |
| lt.Scalar | BinaryKernels | measured | 0.0215 | 0.0227 | 1.06x | pass | |
| eq.Tensor | BinaryKernels | measured | 0.0226 | 0.0239 | 1.06x | pass | |
| remainder.Scalar_Tensor | BinaryKernels | measured | 0.0246 | 0.0260 | 1.06x | pass | |
| _foreach_max | ForeachKernels | measured | 0.0496 | 0.0526 | 1.06x | pass | |
| floor_divide_.Tensor | BinaryKernels | measured | 0.0151 | 0.0160 | 1.06x | pass | |
| addr | BinaryKernels | measured | 0.0299 | 0.0319 | 1.06x | pass | |
| arccos_ | UnaryKernels | measured | 0.0121 | 0.0128 | 1.06x | pass | |
| atan2 | BinaryKernels | measured | 0.0235 | 0.0250 | 1.07x | pass | |
| ne.Tensor | BinaryKernels | measured | 0.0227 | 0.0242 | 1.07x | pass | |
| arcsin | UnaryKernels | measured | 0.0183 | 0.0195 | 1.07x | pass | |
| square_ | UnaryKernels | measured | 0.0139 | 0.0148 | 1.07x | pass | |
| _unique | SelectKernels | measured | 0.2052 | 0.2194 | 1.07x | pass | |
| _choose_qparams_per_tensor | QuantizerKernels | measured | 0.1616 | 0.1728 | 1.07x | pass | |
| _foreach_clamp_min.ScalarList | ForeachKernels | measured | 0.0613 | 0.0657 | 1.07x | pass | |
| greater_equal | BinaryKernels | measured | 0.0216 | 0.0231 | 1.07x | pass | |
| _aminmax | ReduceKernels | measured | 0.0255 | 0.0274 | 1.07x | pass | |
| channel_shuffle | ShapeKernels | measured | 0.0256 | 0.0275 | 1.07x | pass | |
| clamp_max_ | BinaryKernels | measured | 0.0141 | 0.0152 | 1.08x | pass | |
| nonzero | SelectKernels | measured | 0.1454 | 0.1564 | 1.08x | pass | |
| _foreach_minimum.ScalarList | ForeachKernels | measured | 0.0618 | 0.0665 | 1.08x | pass | |
| xlogy.Tensor | BinaryKernels | measured | 0.0235 | 0.0253 | 1.08x | pass | |
| xlogy | BinaryKernels | measured | 0.0234 | 0.0252 | 1.08x | pass | |
| masked_select | SelectKernels | measured | 0.1347 | 0.1451 | 1.08x | pass | |
| xlogy_.Scalar_Other | BinaryKernels | measured | 0.0140 | 0.0151 | 1.08x | pass | |
| copysign.Tensor | BinaryKernels | measured | 0.1480 | 0.1598 | 1.08x | pass | |
| _local_scalar_dense | CopyKernels | measured | 0.0296 | 0.0320 | 1.08x | pass | |
| diag_embed | ShapeKernels | measured | 0.0636 | 0.0688 | 1.08x | pass | |
| logaddexp2 | BinaryKernels | measured | 0.0225 | 0.0244 | 1.08x | pass | |
| gt.Tensor | BinaryKernels | measured | 0.0224 | 0.0243 | 1.08x | pass | |
| logaddexp | BinaryKernels | measured | 0.0229 | 0.0248 | 1.08x | pass | |
| rad2deg_ | UnaryKernels | measured | 0.0154 | 0.0167 | 1.08x | pass | |
| _unique2 | SelectKernels | measured | 0.2085 | 0.2260 | 1.08x | pass | |
| fill_diagonal_ | ShapeKernels | measured | 0.0272 | 0.0295 | 1.09x | pass | |
| clamp_min_ | BinaryKernels | measured | 0.0144 | 0.0156 | 1.09x | pass | |
| _foreach_add_.Scalar | ForeachKernels | measured | 0.0203 | 0.0220 | 1.09x | pass | |
| _foreach_clamp_max.ScalarList | ForeachKernels | measured | 0.0607 | 0.0660 | 1.09x | pass | |
| clamp_min | BinaryKernels | measured | 0.0238 | 0.0259 | 1.09x | pass | |
| absolute | UnaryKernels | measured | 0.0187 | 0.0204 | 1.09x | pass | |
| greater | BinaryKernels | measured | 0.0210 | 0.0229 | 1.09x | pass | |
| stack | ShapeKernels | measured | 0.0247 | 0.0269 | 1.09x | pass | |
| greater_equal.Scalar | BinaryKernels | measured | 0.0207 | 0.0226 | 1.09x | pass | |
| bitwise_xor.Scalar | BinaryKernels | measured | 0.0226 | 0.0246 | 1.09x | pass | |
| unique_dim | SelectKernels | measured | 0.2127 | 0.2323 | 1.09x | pass | |
| addcdiv_ | BinaryKernels | measured | 0.0181 | 0.0197 | 1.09x | pass | |
| gelu | UnaryKernels | measured | 0.0204 | 0.0224 | 1.10x | pass | |
| slogdet | MatmulKernels | measured | 0.0433 | 0.0476 | 1.10x | pass | |
| argsort | IndexKernels | measured | 0.0254 | 0.0279 | 1.10x | pass | |
| greater.Scalar | BinaryKernels | measured | 0.0209 | 0.0229 | 1.10x | pass | |
| _cummax_helper | IndexKernels | measured | 0.0293 | 0.0322 | 1.10x | pass | |
| scatter.src | IndexKernels | measured | 0.1108 | 0.1218 | 1.10x | pass | |
| convolution | ConvPoolKernels | measured | 0.0399 | 0.0438 | 1.10x | pass | |
| clamp.Tensor | BinaryKernels | measured | 0.0238 | 0.0262 | 1.10x | pass | |
| _foreach_add.List | ForeachKernels | measured | 0.1102 | 0.1214 | 1.10x | pass | |
| less_equal | BinaryKernels | measured | 0.0205 | 0.0226 | 1.10x | pass | |
| not_equal | BinaryKernels | measured | 0.0205 | 0.0226 | 1.10x | pass | |
| lt.Tensor | BinaryKernels | measured | 0.0221 | 0.0245 | 1.11x | pass | |
| le.Tensor | BinaryKernels | measured | 0.0220 | 0.0244 | 1.11x | pass | |
| less_equal.Tensor | BinaryKernels | measured | 0.0196 | 0.0218 | 1.11x | pass | |
| bitwise_xor.Tensor | BinaryKernels | measured | 0.0225 | 0.0250 | 1.11x | pass | |
| prelu | ActivationKernels | measured | 0.0238 | 0.0265 | 1.11x | pass | |
| not_equal.Scalar | BinaryKernels | measured | 0.0202 | 0.0225 | 1.11x | pass | |
| clamp_max | BinaryKernels | measured | 0.0234 | 0.0261 | 1.11x | pass | |
| _foreach_pow.ScalarAndTensor | ForeachKernels | measured | 0.0555 | 0.0619 | 1.11x | pass | |
| leaky_relu_backward | ActivationKernels | measured | 0.0225 | 0.0251 | 1.11x | pass | |
| floor_divide | BinaryKernels | measured | 0.0232 | 0.0259 | 1.12x | pass | |
| sum.dim_IntList | ReduceKernels | measured | 0.0300 | 0.0335 | 1.12x | pass | |
| masked_scatter_ | LogicalKernels | measured | 0.0170 | 0.0190 | 1.12x | pass | |
| argmax | IndexKernels | measured | 0.0263 | 0.0295 | 1.12x | pass | |
| gather | IndexKernels | measured | 0.0224 | 0.0252 | 1.13x | pass | |
| _foreach_add_.List | ForeachKernels | measured | 0.0876 | 0.0987 | 1.13x | pass | |
| addcmul_ | BinaryKernels | measured | 0.0178 | 0.0201 | 1.13x | pass | |
| sgn_ | UnaryKernels | measured | 0.0129 | 0.0145 | 1.13x | pass | |
| vander | ShapeKernels | measured | 0.0391 | 0.0442 | 1.13x | pass | |
| diff | ShapeKernels | measured | 0.1188 | 0.1343 | 1.13x | pass | |
| signbit | UnaryKernels | measured | 0.0185 | 0.0209 | 1.13x | pass | |
| amax | ReduceKernels | measured | 0.0256 | 0.0290 | 1.13x | pass | |
| rrelu_with_noise_backward | ActivationKernels | measured | 0.0242 | 0.0275 | 1.14x | pass | |
| concat | IndexKernels | measured | 0.0229 | 0.0261 | 1.14x | pass | |
| item | CopyKernels | measured | 0.0302 | 0.0345 | 1.14x | pass | |
| less_equal.Scalar | BinaryKernels | measured | 0.0197 | 0.0225 | 1.14x | pass | |
| rad2deg | UnaryKernels | measured | 0.0235 | 0.0269 | 1.14x | pass | |
| glu | ActivationKernels | measured | 0.0211 | 0.0241 | 1.14x | pass | |
| amin | ReduceKernels | measured | 0.0255 | 0.0292 | 1.15x | pass | |
| pow.Scalar | BinaryKernels | measured | 0.0216 | 0.0248 | 1.15x | pass | |
| mean.dim | ReduceKernels | measured | 0.0295 | 0.0340 | 1.15x | pass | |
| addr_ | BinaryKernels | measured | 0.0211 | 0.0245 | 1.16x | pass | |
| concatenate | IndexKernels | measured | 0.0224 | 0.0259 | 1.16x | pass | |
| _foreach_lerp.Scalar | ForeachKernels | measured | 0.1178 | 0.1365 | 1.16x | pass | |
| im2col | ShapeKernels | measured | 0.0251 | 0.0291 | 1.16x | pass | |
| softplus_backward | ActivationKernels | measured | 0.0241 | 0.0280 | 1.16x | pass | |
| prod | ReduceKernels | measured | 0.0235 | 0.0275 | 1.17x | pass | |
| linalg_vector_norm | ReduceKernels | measured | 0.0267 | 0.0312 | 1.17x | pass | |
| deg2rad | UnaryKernels | measured | 0.0228 | 0.0267 | 1.17x | pass | |
| _foreach_sub_.List | ForeachKernels | measured | 0.0248 | 0.0296 | 1.19x | pass | |
| max | ReduceKernels | measured | 0.0206 | 0.0246 | 1.19x | pass | |
| _foreach_sqrt | ForeachKernels | measured | 0.0991 | 0.1180 | 1.19x | pass | |
| gcd | IndexKernels | measured | 0.0204 | 0.0244 | 1.20x | pass | |
| isfinite | LogicalKernels | measured | 0.0187 | 0.0225 | 1.20x | pass | |
| inverse | MatmulKernels | measured | 0.0371 | 0.0449 | 1.21x | pass | |
| logit | UnaryKernels | measured | 0.0219 | 0.0266 | 1.21x | pass | |
| clone | CopyKernels | measured | 0.0395 | 0.0480 | 1.22x | pass | |
| log_softmax | ReduceKernels | measured | 0.0244 | 0.0297 | 1.22x | pass | |
| upsample_nearest3d | ConvPoolKernels | measured | 0.0233 | 0.0284 | 1.22x | pass | |
| rot90 | ShapeKernels | measured | 0.0262 | 0.0320 | 1.22x | pass | |
| min | ReduceKernels | measured | 0.0203 | 0.0249 | 1.22x | pass | |
| _foreach_sub_.Scalar | ForeachKernels | measured | 0.0199 | 0.0244 | 1.23x | pass | |
| xlogy.Scalar_Other | BinaryKernels | measured | 0.0215 | 0.0264 | 1.23x | pass | |
| to_sparse_csc | SparseKernels | measured | 0.2336 | 0.2870 | 1.23x | pass | |
| bitwise_not_ | LogicalKernels | measured | 0.0271 | 0.0334 | 1.23x | pass | |
| xlogy.Scalar_Self | BinaryKernels | measured | 0.0213 | 0.0264 | 1.24x | pass | |
| _foreach_pow_.Scalar | ForeachKernels | measured | 0.0205 | 0.0255 | 1.24x | pass | |
| linalg_norm | ReduceKernels | measured | 0.0267 | 0.0334 | 1.25x | pass | |
| _foreach_sqrt_ | ForeachKernels | measured | 0.0758 | 0.0954 | 1.26x | pass | |
| pow.Tensor_Scalar | BinaryKernels | measured | 0.0227 | 0.0286 | 1.26x | pass | |
| matmul | MatmulKernels | measured | 0.0239 | 0.0302 | 1.26x | pass | |
| lcm_ | IndexKernels | measured | 0.1125 | 0.1422 | 1.26x | pass | |
| _foreach_add.Scalar | ForeachKernels | measured | 0.0291 | 0.0368 | 1.26x | pass | |
| linalg_cross | MatmulKernels | measured | 0.0221 | 0.0280 | 1.27x | pass | |
| cos | UnaryKernels | measured | 0.0195 | 0.0247 | 1.27x | pass | |
| pow_.Scalar | BinaryKernels | measured | 0.0151 | 0.0191 | 1.27x | pass | |
| logit_backward | UnaryKernels | measured | 0.0225 | 0.0288 | 1.28x | pass | |
| __lshift__.Tensor | BinaryKernels | measured | 0.0391 | 0.0504 | 1.29x | pass | |
| addmm_ | MatmulKernels | measured | 0.0214 | 0.0277 | 1.29x | pass | |
| hypot_ | BinaryKernels | measured | 0.1073 | 0.1391 | 1.30x | pass | |
| cumprod_ | IndexKernels | measured | 0.0302 | 0.0392 | 1.30x | pass | |
| _foreach_sub.List | ForeachKernels | measured | 0.0346 | 0.0449 | 1.30x | pass | |
| __rshift__.Tensor | BinaryKernels | measured | 0.0397 | 0.0515 | 1.30x | pass | |
| constant_pad_nd | ShapeKernels | measured | 0.0372 | 0.0486 | 1.31x | pass | |
| _foreach_sub.Scalar | ForeachKernels | measured | 0.0299 | 0.0393 | 1.32x | pass | |
| bitwise_not | LogicalKernels | measured | 0.0364 | 0.0481 | 1.32x | pass | |
| diag | ShapeKernels | measured | 0.0217 | 0.0287 | 1.32x | pass | |
| _foreach_clamp_max.Scalar | ForeachKernels | measured | 0.0305 | 0.0408 | 1.34x | pass | |
| scatter_add | IndexKernels | measured | 0.1127 | 0.1507 | 1.34x | pass | |
| isposinf | LogicalKernels | measured | 0.0191 | 0.0256 | 1.34x | pass | |
| ger | MatmulKernels | measured | 0.0215 | 0.0288 | 1.34x | pass | |
| softmax | ReduceKernels | measured | 0.0216 | 0.0290 | 1.34x | pass | |
| cumprod | IndexKernels | measured | 0.0413 | 0.0559 | 1.35x | pass | |
| _foreach_minimum.Scalar | ForeachKernels | measured | 0.0302 | 0.0411 | 1.36x | pass | |
| _foreach_clamp_min.Scalar | ForeachKernels | measured | 0.0302 | 0.0412 | 1.36x | pass | |
| isneginf | LogicalKernels | measured | 0.0191 | 0.0260 | 1.36x | pass | |
| _foreach_pow.Scalar | ForeachKernels | measured | 0.0299 | 0.0408 | 1.37x | pass | |
| _foreach_maximum.Scalar | ForeachKernels | measured | 0.0297 | 0.0410 | 1.38x | pass | |
| _foreach_mul_.ScalarList | ForeachKernels | measured | 0.0286 | 0.0395 | 1.38x | pass | |
| bitwise_or.Scalar_Tensor | BinaryKernels | measured | 0.0204 | 0.0283 | 1.39x | pass | |
| bitwise_xor.Scalar_Tensor | BinaryKernels | measured | 0.0223 | 0.0309 | 1.39x | pass | |
| _foreach_lerp_.Scalar | ForeachKernels | measured | 0.0832 | 0.1170 | 1.41x | pass | |
| _assert_async | MiscKernels | measured | 0.0354 | 0.0501 | 1.42x | pass | |
| isinf | LogicalKernels | measured | 0.0222 | 0.0320 | 1.44x | pass | |
| cat | IndexKernels | measured | 0.0246 | 0.0355 | 1.44x | pass | |
| _log_softmax | ReduceKernels | measured | 0.0189 | 0.0280 | 1.49x | pass | |
| _foreach_div_.ScalarList | ForeachKernels | measured | 0.0266 | 0.0396 | 1.49x | pass | |
| logit_ | UnaryKernels | measured | 0.0155 | 0.0232 | 1.49x | pass | |
| _softmax | ReduceKernels | measured | 0.0197 | 0.0296 | 1.50x | pass | |
| _foreach_div.ScalarList | ForeachKernels | measured | 0.0395 | 0.0604 | 1.53x | pass | |
| bitwise_left_shift.Tensor_Scalar | BinaryKernels | measured | 0.0910 | 0.1390 | 1.53x | pass | |
| unique_dim_consecutive | SelectKernels | measured | 0.2101 | 0.3248 | 1.55x | pass | |
| _amp_update_scale_ | AmpKernels | measured | 0.0176 | 0.0281 | 1.59x | pass | |
| _foreach_mul.ScalarList | ForeachKernels | measured | 0.0363 | 0.0588 | 1.62x | pass | |
| bitwise_left_shift_.Tensor_Scalar | BinaryKernels | measured | 0.0714 | 0.1164 | 1.63x | pass | |
| is_signed | ShapeKernels | measured | 0.0012 | 0.0019 | 1.64x | pass | |
| is_distributed | ShapeKernels | measured | 0.0012 | 0.0019 | 1.65x | pass | |
| slice_scatter | ShapeKernels | measured | 0.0450 | 0.0760 | 1.69x | pass | |
| _foreach_minimum_.ScalarList | ForeachKernels | measured | 0.0282 | 0.0475 | 1.69x | pass | |
| _foreach_maximum_.ScalarList | ForeachKernels | measured | 0.0278 | 0.0475 | 1.71x | pass | |
| _foreach_clamp_max_.ScalarList | ForeachKernels | measured | 0.0279 | 0.0481 | 1.73x | pass | |
| bitwise_right_shift_.Tensor_Scalar | BinaryKernels | measured | 0.0715 | 0.1233 | 1.73x | pass | |
| _foreach_clamp_min_.ScalarList | ForeachKernels | measured | 0.0272 | 0.0480 | 1.76x | pass | |
| _foreach_neg | ForeachKernels | measured | 0.0315 | 0.0574 | 1.82x | pass | |
| is_pinned | ShapeKernels | measured | 0.0013 | 0.0025 | 1.86x | pass | |
| diagflat | ShapeKernels | measured | 0.0213 | 0.0399 | 1.87x | pass | |
| _foreach_neg_ | ForeachKernels | measured | 0.0210 | 0.0400 | 1.91x | pass | |
| is_floating_point | ShapeKernels | measured | 0.0010 | 0.0020 | 1.92x | pass | |
| is_complex | ShapeKernels | measured | 0.0010 | 0.0020 | 1.97x | pass | |
| is_contiguous | ShapeKernels | measured | 0.0011 | 0.0021 | 2.01x | pass | |
| permute | ShapeKernels | measured | 0.0037 | 0.0074 | 2.03x | pass | |
| gelu_backward | UnaryKernels | measured | 0.0211 | 0.0439 | 2.08x | pass | |
| _foreach_zero_ | ForeachKernels | measured | 0.0186 | 0.0396 | 2.13x | pass | |
| corrcoef | MiscKernels | measured | 0.1741 | 0.3743 | 2.15x | pass | |
| diagonal | ShapeKernels | measured | 0.0033 | 0.0073 | 2.23x | pass | |
| dim | ShapeKernels | measured | 0.0008 | 0.0019 | 2.29x | pass | |
| stride | ShapeKernels | measured | 0.0010 | 0.0024 | 2.40x | pass | |
| numel | ShapeKernels | measured | 0.0009 | 0.0021 | 2.40x | pass | |
| size | ShapeKernels | measured | 0.0010 | 0.0025 | 2.44x | pass | |
| _foreach_copy | ForeachKernels | measured | 0.0849 | 0.2076 | 2.45x | pass | |
| max_pool2d_with_indices | ConvPoolKernels | measured | 0.0443 | 0.1127 | 2.54x | pass | |
| heaviside_ | BinaryKernels | measured | 0.0599 | 0.1526 | 2.55x | pass | |
| linalg_diagonal | ShapeKernels | measured | 0.0032 | 0.0090 | 2.80x | pass | |
| all.dims | LogicalKernels | measured | 0.0308 | 0.0873 | 2.83x | pass | |
| renorm | NormalizationKernels | measured | 0.0324 | 0.0925 | 2.86x | pass | |
| fmax | BinaryKernels | measured | 0.0558 | 0.1600 | 2.86x | pass | |
| fmin | BinaryKernels | measured | 0.0558 | 0.1635 | 2.93x | pass | |
| rrelu_with_noise | ActivationKernels | measured | 0.0259 | 0.0767 | 2.96x | pass | |
| max_pool1d | ConvPoolKernels | measured | 0.0437 | 0.1330 | 3.04x | pass | |
| any.dims | LogicalKernels | measured | 0.0310 | 0.0955 | 3.08x | pass | |
| lgamma | UnaryKernels | measured | 0.0359 | 0.1206 | 3.36x | pass | |
| renorm_ | NormalizationKernels | measured | 0.0240 | 0.0828 | 3.45x | pass | |
| digamma | UnaryKernels | measured | 0.0367 | 0.1267 | 3.46x | pass | |
| bitwise_right_shift.Tensor | BinaryKernels | measured | 0.0423 | 0.1514 | 3.58x | pass | |
| digamma_ | UnaryKernels | measured | 0.0290 | 0.1086 | 3.74x | pass | |
| bitwise_left_shift.Tensor | BinaryKernels | measured | 0.0417 | 0.1638 | 3.92x | pass | |
| lgamma_ | UnaryKernels | measured | 0.0281 | 0.1142 | 4.06x | pass | |
| max_pool2d | ConvPoolKernels | measured | 0.0272 | 0.1129 | 4.15x | pass | |
| copy_ | CopyKernels | measured | 0.0067 | 0.0288 | 4.31x | pass | |
| fake_quantize_per_channel_affine_cachemask | FakeQuantKernels | measured | 0.0487 | 0.2105 | 4.32x | pass | |
| fake_quantize_per_channel_affine | FakeQuantKernels | measured | 0.0473 | 0.2184 | 4.62x | pass | |
| bitwise_right_shift_.Tensor | BinaryKernels | measured | 0.0304 | 0.1408 | 4.64x | pass | |
| bitwise_left_shift_.Tensor | BinaryKernels | measured | 0.0280 | 0.1379 | 4.92x | pass | |
| _foreach_copy_ | ForeachKernels | measured | 0.0158 | 0.0958 | 6.05x | pass | |
| repeat | ShapeKernels | measured | 0.0035 | 0.0232 | 6.64x | pass | |
| heaviside | BinaryKernels | measured | 0.0226 | 0.1569 | 6.96x | pass | |
| copysign.Scalar | BinaryKernels | measured | 0.0236 | 0.1642 | 6.97x | pass | |
| pixel_unshuffle | ShapeKernels | measured | 0.0074 | 0.0609 | 8.21x | pass | |
| pixel_shuffle | ShapeKernels | measured | 0.0070 | 0.0604 | 8.66x | pass | |
| floor_divide.Scalar | BinaryKernels | measured | 0.0235 | 0.2394 | 10.17x | pass | |
| fmod.Scalar | BinaryKernels | measured | 0.0233 | 0.2401 | 10.31x | pass | |
| linalg_slogdet | MatmulKernels | measured | 0.0415 | 0.5820 | 14.04x | pass | |
| fmod_.Scalar | BinaryKernels | measured | 0.0150 | 0.2395 | 15.96x | pass | |
| floor_divide_.Scalar | BinaryKernels | measured | 0.0146 | 0.2381 | 16.27x | pass | |
| hardswish_backward | ActivationKernels | measured | 0.0230 | 0.4501 | 19.56x | pass | |
| dequantize.self | QuantizerKernels | measured | 0.0012 | 0.0877 | 73.45x | pass | |
| __iand__.Scalar | BinaryKernels | unpaired (bad inputs) | | | | | NotImplementedError: "bitwise_and_cpu" not implemented for 'Float' |
| __iand__.Tensor | BinaryKernels | unpaired (no reference) | | | | | no binding on this side |
| __ilshift__.Scalar | BinaryKernels | unpaired (bad inputs) | | | | | NotImplementedError: "lshift_cpu" not implemented for 'Float' |
| __ilshift__.Tensor | BinaryKernels | unpaired (no reference) | | | | | no binding on this side |
| __ior__.Scalar | BinaryKernels | unpaired (bad inputs) | | | | | NotImplementedError: "bitwise_or_cpu" not implemented for 'Float' |
| __ior__.Tensor | BinaryKernels | unpaired (no reference) | | | | | no binding on this side |
| __irshift__.Scalar | BinaryKernels | unpaired (bad inputs) | | | | | NotImplementedError: "rshift_cpu" not implemented for 'Float' |
| __irshift__.Tensor | BinaryKernels | unpaired (no reference) | | | | | no binding on this side |
| __ixor__.Scalar | BinaryKernels | unpaired (bad inputs) | | | | | NotImplementedError: "bitwise_xor_cpu" not implemented for 'Float' |
| __ixor__.Tensor | BinaryKernels | unpaired (no reference) | | | | | no binding on this side |
| __lshift__.Scalar | BinaryKernels | unpaired (bad inputs) | | | | | NotImplementedError: "lshift_cpu" not implemented for 'Float' |
| __rshift__.Scalar | BinaryKernels | unpaired (bad inputs) | | | | | NotImplementedError: "rshift_cpu" not implemented for 'Float' |
| _alpha_dropout_backward | RandomKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| _amp_foreach_non_finite_check_and_unscale_ | ForeachKernels | unpaired (bad inputs) | | | | | RuntimeError: inv_scale must be a 1-element tensor. |
| _assert_async.msg | MiscKernels | unpaired (tp failed) | | | | | TypeError: _assert_async() takes 1 positional argument but 2 were given |
| _cholesky_solve_helper | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| _chunk_cat | ShapeKernels | unpaired (tp failed) | | | | | NotImplementedError: Kernel not found for op: _chunk_cat on backend: CPU |
| _coalesce | SparseKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run '_coalesce' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/custo |
| _compute_linear_combination | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| _conv_depthwise2d | ConvPoolKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run '_conv_depthwise2d' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selecti |
| _convert_indices_from_coo_to_csr | SelectKernels | unpaired (bad inputs) | | | | | RuntimeError: Input is supposed to be a vector, but got 2 dimensional tensor. |
| _ctc_loss | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected 3-dimensional tensor, but got 2-dimensional tensor for argument #1 'log_probs' (while checking arguments for ctc_loss_allocate_outputs) |
| _cumulative_trapezoid_backward | MiscKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| _empty_affine_quantized | QuantizerKernels | unpaired (bad inputs) | | | | | RuntimeError: Creation of quantized tensor requires quantized dtype like torch.quint8 |
| _empty_per_channel_affine_quantized | QuantizerKernels | unpaired (bad inputs) | | | | | RuntimeError: Creation of quantized tensor requires quantized dtype like torch.quint8 |
| _fake_quantize_per_tensor_affine_cachemask_tensor_qparams | FakeQuantKernels | unpaired (bad inputs) | | | | | RuntimeError: a Tensor with 48 elements cannot be converted to Scalar |
| _feature_dropout_backward | RandomKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| _foreach_ | ForeachKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| _foreach_add.Tensor | ForeachKernels | unpaired (bad inputs) | | | | | RuntimeError: scalar tensor expected to be 0 dim but it has 1 dimensions and 1 elements. |
| _foreach_add_.Tensor | ForeachKernels | unpaired (bad inputs) | | | | | RuntimeError: scalar tensor expected to be 0 dim but it has 1 dimensions and 1 elements. |
| _foreach_addcdiv.Tensor | ForeachKernels | unpaired (bad inputs) | | | | | TypeError: 'float' object cannot be interpreted as an integer |
| _foreach_addcdiv_.Tensor | ForeachKernels | unpaired (bad inputs) | | | | | TypeError: 'float' object cannot be interpreted as an integer |
| _foreach_addcmul.Tensor | ForeachKernels | unpaired (bad inputs) | | | | | TypeError: 'float' object cannot be interpreted as an integer |
| _foreach_addcmul_.Tensor | ForeachKernels | unpaired (bad inputs) | | | | | TypeError: 'float' object cannot be interpreted as an integer |
| _foreach_clone | ForeachKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| _foreach_div.Tensor | ForeachKernels | unpaired (bad inputs) | | | | | RuntimeError: scalar tensor expected to be 0 dim but it has 1 dimensions and 1 elements. |
| _foreach_div_.Tensor | ForeachKernels | unpaired (bad inputs) | | | | | RuntimeError: scalar tensor expected to be 0 dim but it has 1 dimensions and 1 elements. |
| _foreach_mm | ForeachKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| _foreach_mul.Tensor | ForeachKernels | unpaired (bad inputs) | | | | | RuntimeError: scalar tensor expected to be 0 dim but it has 1 dimensions and 1 elements. |
| _foreach_mul_.Tensor | ForeachKernels | unpaired (bad inputs) | | | | | RuntimeError: scalar tensor expected to be 0 dim but it has 1 dimensions and 1 elements. |
| _foreach_powsum.Scalar | ForeachKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| _foreach_sub.Tensor | ForeachKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| _foreach_sub_.Tensor | ForeachKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| _functional_assert_async.msg | MiscKernels | unpaired (bad inputs) | | | | | RuntimeError: Boolean value of Tensor with more than one value is ambiguous |
| _fused_moving_avg_obs_fq_helper | FakeQuantKernels | unpaired (bad inputs) | | | | | RuntimeError: Error in fused_moving_avg_obs_fake_quant_cpu: ch_axis must be < self.dim() |
| _fused_rms_norm | NormalizationKernels | unpaired (bad inputs) | | | | | RuntimeError: _fused_rms_norm() is missing value for argument 'eps'. Declaration: _fused_rms_norm(Tensor input, int[] normalized_shape, Tensor? weight, float? eps) -> (Tensor, Tensor) |
| _fused_rms_norm_backward | NormalizationKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run '_fused_rms_norm_backward' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the  |
| _index_put_impl_ | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: _index_put_impl_() Expected a value of type 'List[Optional[Tensor]]' for argument 'indices' but instead found type 'list'.
Position: 1
Value: [0, 1]
Declaration: _index_put_i |
| _linalg_svd | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: torch.linalg.svd: keyword argument `driver=` is only supported on CUDA inputs with cuSOLVER backend. |
| _linalg_svd.U | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: torch.linalg.svd: keyword argument `driver=` is only supported on CUDA inputs with cuSOLVER backend. |
| _log_softmax_backward_data | ReduceKernels | unpaired (tp failed) | | | | | TypeError: _log_softmax_backward_data() received an invalid combination of arguments - got (Tensor, Tensor, int, int), but expected one of:
 * _log_softmax_backward_data(Tensor grad_output, Tensor out |
| _make_per_channel_quantized_tensor | QuantizerKernels | unpaired (bad inputs) | | | | | RuntimeError: Creation of quantized tensor requires quantized dtype like torch.quint8 |
| _make_per_tensor_quantized_tensor | QuantizerKernels | unpaired (bad inputs) | | | | | RuntimeError: Creation of quantized tensor requires quantized dtype like torch.quint8 |
| _nnz | SparseKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run '_nnz' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/custom bui |
| _scaled_dot_product_attention_math | AttentionKernels | unpaired (tp failed) | | | | | TypeError: where condition must be a boolean tensor |
| _softmax_backward_data | ReduceKernels | unpaired (tp failed) | | | | | TypeError: _softmax_backward_data() received an invalid combination of arguments - got (Tensor, Tensor, int, int), but expected one of:
 * _softmax_backward_data(Tensor grad_output, Tensor output, int |
| _sparse_addmm | SparseKernels | unpaired (bad inputs) | | | | | RuntimeError: mat1 and mat2 shapes cannot be multiplied (6x8 and 6x8) |
| _sparse_mm | SparseKernels | unpaired (bad inputs) | | | | | RuntimeError: mat1 and mat2 shapes cannot be multiplied (8x6 and 8x6) |
| _sparse_mm.reduce | SparseKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run '_sparse_mm_reduce_impl' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the se |
| _sparse_sum | SparseKernels | unpaired (bad inputs) | | | | | RuntimeError: coalesce expected sparse coordinate tensor layout but got Strided |
| _sparse_sum.dim | SparseKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run '_indices' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/custom |
| _sparse_sum.dim_dtype | SparseKernels | unpaired (bad inputs) | | | | | RuntimeError: _sparse_sum() Expected a value of type 'int' for argument 'dtype' but instead found type 'NoneType'.
Position: 2
Value: None
Declaration: _sparse_sum.dim_dtype(Tensor self, i |
| _sparse_sum.dtype | SparseKernels | unpaired (bad inputs) | | | | | RuntimeError: _sparse_sum() Expected a value of type 'int' for argument 'dtype' but instead found type 'NoneType'.
Position: 1
Value: None
Declaration: _sparse_sum.dtype(Tensor self, *, Sc |
| _sparse_sum_backward | SparseKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run '_sparse_sum_backward' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the sele |
| _spdiags | SparseKernels | unpaired (bad inputs) | | | | | RuntimeError: Offsets must be scalar or vector |
| _sum_dim_backward | ReduceKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| _to_sparse.sparse_dim | SparseKernels | unpaired (no reference) | | | | | no binding on this side |
| _to_sparse_bsc | SparseKernels | unpaired (bad inputs) | | | | | RuntimeError: dense_to_sparse_bsc: blocksize needs to be positive, but got [0, 1] |
| _to_sparse_bsr | SparseKernels | unpaired (bad inputs) | | | | | RuntimeError: dense_to_sparse_bsr: blocksize needs to be positive, but got [0, 1] |
| _to_sparse_csc | SparseKernels | unpaired (no reference) | | | | | no binding on this side |
| _transform_bias_rescale_qkv | AttentionKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected D % num_head == 0 to be true, but got false.  (Could this error message be improved?  If so, please report an enhancement request to PyTorch.) |
| _trapezoid_backward | MiscKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| _upsample_nearest_exact1d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected a tensor of dimension 3 and tensor.size[0] == 1 but got: dimension 2 and tensor.size[0] = 6 |
| _upsample_nearest_exact2d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected grad_output to be a tensor of dimension 4 but got: dimension 2 |
| _upsample_nearest_exact3d | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: It is expected input_size equals to 5, but got size 2 |
| _upsample_nearest_exact3d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected grad_output to be a tensor of dimension 5 but got: dimension 2 |
| _version | ShapeKernels | unpaired (no reference) | | | | | no binding on this side |
| adaptive_avg_pool2d_backward | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| adaptive_avg_pool3d_backward | ConvPoolKernels | unpaired (tp failed) | | | | | TypeError: adaptive_avg_pool3d_backward() got an unexpected keyword argument 'grad_input' |
| adaptive_max_pool1d | ConvPoolKernels | unpaired (tp failed) | | | | | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnAdaptiveMaxPool2d workspace query failed: [PID: 136961] 2026-12-09-11:33:21.346.250 AclNN_Parameter_Error(EZ1001): Te |
| adaptive_max_pool2d | ConvPoolKernels | unpaired (tp failed) | | | | | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnAdaptiveMaxPool2d workspace query failed: [PID: 136961] 2026-12-09-11:33:21.245.026 AclNN_Parameter_Error(EZ1001): Te |
| adaptive_max_pool2d_backward | ConvPoolKernels | unpaired (tp failed) | | | | | TypeError: adaptive_max_pool2d_backward() takes 2 positional arguments but 3 were given |
| adaptive_max_pool2d_with_indices | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| adaptive_max_pool2d_with_indices_backward | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| adaptive_max_pool3d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: adaptive_max_pool3d_backward:../third_party/op-plugin/op_plugin/ops/opapi/AdaptiveMaxPool3dBackwardKernelNpuOpApi.cpp:67 NPU function error: call aclnnAdaptiveMaxPool3dBackward failed, e |
| add.Scalar | BinaryKernels | unpaired (tp failed) | | | | | TypeError: add() takes 2 positional arguments but 3 were given |
| add_relu | FusionKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| addbmm | MatmulKernels | unpaired (bad inputs) | | | | | IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2) |
| addbmm_ | MatmulKernels | unpaired (bad inputs) | | | | | IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2) |
| addmv | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: vector + matrix @ vector expected, got 2, 2, 1 |
| addmv_ | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: vector + matrix @ vector expected, got 2, 2, 1 |
| arange | MiscKernels | unpaired (tp failed) | | | | | TypeError: arange() got an unexpected keyword argument 'layout' |
| arange.end | MiscKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| avg_pool2d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected a tensor of dimension 4 and tensor.size[1] == 3 but got: dimension 2 and tensor.size[1] = 8 |
| avg_pool3d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected a tensor of dimension 5 and tensor.size[1] == 3 but got: dimension 2 and tensor.size[1] = 8 |
| baddbmm | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: The expanded size of the tensor (3) must match the existing size (4) at non-singleton dimension 2.  Target sizes: [2, 4, 3].  Tensor sizes: [6, 4] |
| baddbmm_ | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: The expanded size of the tensor (3) must match the existing size (4) at non-singleton dimension 2.  Target sizes: [2, 4, 3].  Tensor sizes: [6, 4] |
| batch_norm | NormalizationKernels | unpaired (tp failed) | | | | | TypeError: batch_norm() takes 8 positional arguments but 9 were given |
| batch_norm_backward | NormalizationKernels | unpaired (tp failed) | | | | | TypeError: batch_norm_backward() takes from 2 to 7 positional arguments but 11 were given |
| batch_norm_backward_elemt | NormalizationKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'batch_norm_backward_elemt' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the |
| batch_norm_backward_reduce | NormalizationKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'batch_norm_backward_reduce' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during th |
| batch_norm_elemt | NormalizationKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'batch_norm_elemt' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selectiv |
| batch_norm_gather_stats_with_counts | NormalizationKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'batch_norm_gather_stats_with_counts' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted  |
| batch_norm_stats | NormalizationKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'batch_norm_stats' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selectiv |
| bernoulli | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected p_in >= 0 && p_in <= 1 to be true, but got false.  (Could this error message be improved?  If so, please report an enhancement request to PyTorch.) |
| bernoulli.p | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| bernoulli_.Tensor | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected p_in >= 0 && p_in <= 1 to be true, but got false.  (Could this error message be improved?  If so, please report an enhancement request to PyTorch.) |
| bernoulli_.float | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| binary_cross_entropy | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| binary_cross_entropy_backward | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| binary_cross_entropy_with_logits | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| binary_cross_entropy_with_logits_backward | LossKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| binary_cross_entropy_with_logits_target_backward | LossKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| bincount | SelectKernels | unpaired (bad inputs) | | | | | NotImplementedError: "bincount_cpu" not implemented for 'Float' |
| block_diag | ShapeKernels | unpaired (tp failed) | | | | | TypeError: block_diag(): expected Tensor arguments, got list |
| bmm | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: batch1 must be a 3D tensor |
| box_iou | MiscKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| broadcast_tensors | ShapeKernels | unpaired (tp failed) | | | | | TypeError: broadcast_tensors(): expected Tensor arguments, got list |
| broadcast_to | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: The expanded size of the tensor (1) must match the existing size (8) at non-singleton dimension 1.  Target sizes: [0, 1].  Tensor sizes: [6, 8] |
| bucketize.Scalar | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| bucketize.Tensor | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| cartesian_prod | ShapeKernels | unpaired (tp failed) | | | | | TypeError: expected Tensor as element 0, but got list |
| cauchy_ | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| cholesky | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: cholesky: A must be batches of square matrices, but they are 6 by 8 matrices |
| cholesky_inverse | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| cholesky_solve | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| choose_scale_float8 | AffineQuantKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| circular_pad_nd | ShapeKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| circular_pad_nd_backward | ShapeKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| clamp | BinaryKernels | unpaired (bad inputs) | | | | | RuntimeError: torch.clamp: At least one of 'min' or 'max' must not be None |
| clamp_ | BinaryKernels | unpaired (bad inputs) | | | | | RuntimeError: torch.clamp: At least one of 'min' or 'max' must not be None |
| clamp_backward | BinaryKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| clip_ | BinaryKernels | unpaired (bad inputs) | | | | | RuntimeError: torch.clamp: At least one of 'min' or 'max' must not be None |
| coalesce | SparseKernels | unpaired (bad inputs) | | | | | RuntimeError: coalesce expected sparse coordinate tensor layout but got Strided |
| col2im | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected size of input's dimension 1 to be divisible by the product of kernel_size, but got input.size(1)=6 and kernel_size=(2, 2). |
| col2im_backward | ShapeKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| constant_pad_nd_backward | ShapeKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| contiguous | CopyKernels | unpaired (bad inputs) | | | | | RuntimeError: contiguous() Expected a value of type 'int' for argument 'memory_format' but instead found type 'NoneType'.
Position: 1
Value: None
Declaration: contiguous(Tensor(a) self, *, |
| conv1d_grad_bias | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv1d_grad_input | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv1d_grad_weight | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv2d_grad_bias | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv2d_grad_input | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv2d_grad_weight | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv2d_relu | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv3d_grad_bias | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv3d_grad_input | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv3d_grad_weight | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv_depthwise3d | ConvPoolKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'conv_depthwise3d' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selectiv |
| conv_transpose1d | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Given transposed=1, weight of size [4, 3, 3], expected input[1, 3, 8] to have 4 channels, but got 3 channels instead |
| conv_transpose1d_grad_bias | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv_transpose1d_grad_input | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv_transpose1d_grad_weight | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv_transpose2d | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Given transposed=1, weight of size [4, 3, 3, 3], expected input[1, 3, 8, 8] to have 4 channels, but got 3 channels instead |
| conv_transpose2d_grad_bias | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv_transpose2d_grad_input | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv_transpose2d_grad_weight | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv_transpose3d | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Given transposed=1, weight of size [4, 3, 3, 3, 3], expected input[1, 3, 6, 6, 6] to have 4 channels, but got 3 channels instead |
| conv_transpose3d_grad_bias | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv_transpose3d_grad_input | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| conv_transpose3d_grad_weight | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| convolution_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected input and grad_output to have the same number of dimensions, but got: 4 and 2 |
| convolution_backward_overrideable | ConvPoolKernels | unpaired (bad inputs) | | | | | NotImplementedError: convolution_backward_overrideable: You are likely triggering this with tensor backend other than CPU/CUDA/MKLDNN, if this is intended, please use TORCH_LIBRARY_IMPL to override th |
| convolution_overrideable | ConvPoolKernels | unpaired (bad inputs) | | | | | NotImplementedError: convolution_overrideable not implemented. You are likely triggering this with tensor backend other than CPU/CUDA/MKLDNN, if this is intended, please use TORCH_LIBRARY_IMPL to over |
| cosine_embedding_loss | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: The size of tensor a (4) must match the size of tensor b (6) at non-singleton dimension 0 |
| cosine_embedding_loss_backward | LossKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| cot | UnaryKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| cov | MiscKernels | unpaired (bad inputs) | | | | | RuntimeError: cov(): expected fweights to have one or fewer dimensions but got fweights with 2 dimensions |
| cross | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| cross_entropy_loss | NormalizationKernels | unpaired (bad inputs) | | | | | ValueError: Expected input batch_size (6) to match target batch_size (4). |
| csc | UnaryKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| ctc_loss.IntList | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: input_lengths must be of size batch_size |
| ctc_loss.Tensor | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: input_lengths must be integral |
| deform_conv2d | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| deform_conv2d_backward | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| dequantize_affine | AffineQuantKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| diagonal_backward | ShapeKernels | unpaired (bad inputs) | | | | | IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2) |
| diagonal_scatter | ShapeKernels | unpaired (bad inputs) | | | | | IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2) |
| einsum | EinsumKernels | unpaired (bad inputs) | | | | | RuntimeError: einsum(): expected contraction path given in path parameter to have size 4 but got 2 |
| embedding_bag | EmbeddingKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int; but got torch.FloatTensor instead (while checking arguments for embedding_bag) |
| embedding_bag.padding_idx | EmbeddingKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int; but got torch.FloatTensor instead (while checking arguments for embedding_bag) |
| empty | CopyKernels | unpaired (host fallback) | | | | | result left the device; the call ran on the host |
| empty.memory_format | CopyKernels | unpaired (host fallback) | | | | | result left the device; the call ran on the host |
| empty_like | CopyKernels | unpaired (tp failed) | | | | | TypeError: empty_like() received an invalid combination of arguments - got (Tensor, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None), but expected one of:
 * empty_like(Tenso |
| empty_quantized | QuantizerKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'empty_quantized' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective |
| entr | UnaryKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| expand | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: The expanded size of the tensor (1) must match the existing size (8) at non-singleton dimension 1.  Target sizes: [0, 1].  Tensor sizes: [6, 8] |
| exponential_ | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| eye | MiscKernels | unpaired (tp failed) | | | | | TypeError: eye() received an invalid combination of arguments - got (int, dtype=None, layout=None, device=None, pin_memory=None), but expected one of:
 * eye(int n, int m=-1, *, DType dtype=Float32, D |
| fake_quantize_per_tensor_affine.tensor_qparams | FakeQuantKernels | unpaired (bad inputs) | | | | | RuntimeError: a Tensor with 4 elements cannot be converted to Scalar |
| fft_fft2 | SpectralKernels | unpaired (bad inputs) | | | | | RuntimeError: Invalid number of data points (0) specified |
| fft_fft2_backward | SpectralKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| fft_fft_backward | SpectralKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| fft_ifft | SpectralKernels | unpaired (faulted) | | | | | process died rc=1 |
| fft_ifft2 | SpectralKernels | unpaired (bad inputs) | | | | | RuntimeError: Invalid number of data points (0) specified |
| fft_ifft2_backward | SpectralKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| fft_ifft_backward | SpectralKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| fft_irfft | SpectralKernels | unpaired (tp failed) | | | | | RuntimeError: Expected is_cplx(self.dtype()) to be true, but got false. fft.irfft expects a complex input |
| fft_irfft2 | SpectralKernels | unpaired (bad inputs) | | | | | RuntimeError: Invalid number of data points (0) specified |
| fft_irfft2_backward | SpectralKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| fft_irfft_backward | SpectralKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| fft_rfft2 | SpectralKernels | unpaired (bad inputs) | | | | | RuntimeError: Invalid number of data points (0) specified |
| fft_rfft2_backward | SpectralKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| fft_rfft_backward | SpectralKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| float_power_.Scalar | BinaryKernels | unpaired (bad inputs) | | | | | RuntimeError: the base given to float_power_ has dtype Float but the operation's result requires dtype Double |
| float_power_.Tensor | BinaryKernels | unpaired (bad inputs) | | | | | RuntimeError: the base given to float_power_ has dtype Float but the operation's result requires dtype Double |
| forward_add | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| forward_cos | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| forward_div | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| forward_exp | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| forward_log | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| forward_mm | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| forward_mul | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| forward_neg | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| forward_pow | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| forward_relu | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| forward_sigmoid | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| forward_sin | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| forward_sqrt | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| forward_sub | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| forward_tanh | ForwardKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| full | CopyKernels | unpaired (tp failed) | | | | | TypeError: full() received an invalid combination of arguments - got (list, float, dtype=None, layout=None, device=None, pin_memory=None), but expected one of:
 * full(int[] size, Number fill_value, * |
| full_like | CopyKernels | unpaired (tp failed) | | | | | TypeError: full_like() received an invalid combination of arguments - got (Tensor, float, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None), but expected one of:
 * full_like( |
| fused_moving_avg_obs_fake_quant | FakeQuantKernels | unpaired (bad inputs) | | | | | RuntimeError: Error in fused_moving_avg_obs_fake_quant_cpu: ch_axis must be < self.dim() |
| fused_mul_add | BinaryKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| fused_mul_add.Scalar | BinaryKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| fused_rope | AttentionKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| fused_swiglu | FusionKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| fused_swiglu_backward | FusionKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| geometric_ | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: geometric_ expects p to be in (0, 1), but got p=1 |
| grid_sampler_2d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Tried to convert a List with 3 elements to a fixed-size array of size 2 |
| grid_sampler_3d | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: grid_sampler(): expected grid to have size 3 in last dimension, but got grid with sizes [1, 8, 8, 2] |
| grid_sampler_3d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Tried to convert a List with 3 elements to a fixed-size array of size 2 |
| group_norm | NormalizationKernels | unpaired (tp failed) | | | | | TypeError: group_norm() takes from 2 to 5 positional arguments but 6 were given |
| group_norm_backward | NormalizationKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| grouped_mm | MatmulKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| gru | RNNKernels | unpaired (bad inputs) | | | | | RuntimeError: got an incorrect number of RNN parameters |
| hinge_embedding_loss_backward | LossKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| huber_loss_backward | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| im2col_backward | ShapeKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| index_add | IndexKernels | unpaired (bad inputs) | | | | | IndexError: index_add_(): Index is supposed to be a vector, but got dim: 2 with type: Long and size: [4, 4] |
| index_add_ | IndexKernels | unpaired (bad inputs) | | | | | IndexError: index_add_(): Index is supposed to be a vector, but got dim: 2 with type: Long and size: [4, 4] |
| index_copy | IndexKernels | unpaired (bad inputs) | | | | | IndexError: index_copy_(): Index should have dimension 1 or 0 (got 2) |
| index_copy_ | IndexKernels | unpaired (bad inputs) | | | | | IndexError: index_copy_(): Index should have dimension 1 or 0 (got 2) |
| index_fill.Scalar | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: Index has to be a vector/scalar |
| index_fill.Tensor | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: index_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| index_fill.int_Scalar | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: Index has to be a vector/scalar |
| index_fill.int_Tensor | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: index_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| index_fill_.Scalar | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: Index has to be a vector/scalar |
| index_fill_.Tensor | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: index_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| index_fill_.int_Scalar | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: Index has to be a vector/scalar |
| index_fill_.int_Tensor | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: index_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| index_put | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: index_put() Expected a value of type 'List[Optional[Tensor]]' for argument 'indices' but instead found type 'list'.
Position: 1
Value: [0, 1]
Declaration: index_put(Tensor se |
| index_put_ | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: index_put_() Expected a value of type 'List[Optional[Tensor]]' for argument 'indices' but instead found type 'list'.
Position: 1
Value: [0, 1]
Declaration: index_put_(Tensor( |
| index_select | IndexKernels | unpaired (bad inputs) | | | | | IndexError: index_select(): Index is supposed to be a vector |
| inner | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| inner_backward_other | MatmulKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| inner_backward_self | MatmulKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| instance_norm | NormalizationKernels | unpaired (tp failed) | | | | | TypeError: instance_norm() takes from 1 to 8 positional arguments but 9 were given |
| instance_norm_backward | NormalizationKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| int_repr | QuantizerKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'int_repr' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/custom |
| is_coalesced | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: is_coalesced expected sparse coordinate tensor layout but got Strided |
| is_contiguous.memory_format | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: is_contiguous() Expected a value of type 'int' for argument 'memory_format' but instead found type 'NoneType'.
Position: 1
Value: None
Declaration: is_contiguous.memory_forma |
| is_quantized | ShapeKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| istft | SpectralKernels | unpaired (bad inputs) | | | | | RuntimeError: istft requires a complex-valued input tensor matching the output from stft with return_complex=True. |
| kl_div | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: kl_div: Integral inputs not supported. |
| kl_div_backward | LossKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| kron | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| l1_loss_backward | LossKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| layer_norm | NormalizationKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected weight to be of same shape as normalized_shape, but got weight of shape [4] and normalized_shape = [0, 1] |
| layer_norm_backward | NormalizationKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| linalg__powsum | ReduceKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| linalg_cholesky | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: linalg.cholesky: A must be batches of square matrices, but they are 6 by 8 matrices |
| linalg_cholesky_ex | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_cond | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_cond.p_str | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: linalg.cond(ord=sum): A must be batches of square matrices, but they are 6 by 8 matrices |
| linalg_matrix_norm | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_norm.str_ord | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: linalg.matrix_norm: Order sum not supported. |
| linalg_matrix_power | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank.atol_rtol_float | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank.atol_rtol_tensor | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank.tol_tensor | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_sqrth | MatmulKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| linalg_multi_dot | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: multi_dot(): tensors 0 and 1 with shapes [4, 5] and [4, 5] cannot be multiplied |
| linalg_norm.ord_str | ReduceKernels | unpaired (bad inputs) | | | | | RuntimeError: linalg.matrix_norm: Order sum not supported. |
| linalg_polar | MatmulKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| linalg_qr | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_solve_triangular | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_tensorinv | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected self to satisfy the requirement prod(self.shape[ind:]) == prod(self.shape[:ind]), but got 8 != 6 |
| linalg_tensorsolve | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected self to satisfy the requirement prod(self.shape[other.ndim:]) == prod(self.shape[:other.ndim]), but got 1 != 48 |
| linalg_vander | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: N must be greater than 1. |
| linear | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x4 and 5x6) |
| linspace | MiscKernels | unpaired (tp failed) | | | | | TypeError: linspace() got an unexpected keyword argument 'layout' |
| log_normal_ | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| log_sigmoid_backward | ActivationKernels | unpaired (tp failed) | | | | | TypeError: log_sigmoid_backward() takes 2 positional arguments but 3 were given |
| logspace | MiscKernels | unpaired (tp failed) | | | | | TypeError: logspace() got an unexpected keyword argument 'layout' |
| lstm | RNNKernels | unpaired (bad inputs) | | | | | RuntimeError: lstm expects two hidden states |
| margin_ranking_loss_backward | LossKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| masked_fill.Tensor | LogicalKernels | unpaired (bad inputs) | | | | | RuntimeError: masked_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| masked_fill_.Tensor | LogicalKernels | unpaired (bad inputs) | | | | | RuntimeError: masked_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| matmul_backward_other | MatmulKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| matmul_backward_self | MatmulKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| matrix_power | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| max_pool1d_with_indices | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected 2 to 3 dimensions, but got 4-dimensional tensor for argument #1 'self' (while checking arguments for max_pool1d) |
| max_pool2d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'max_pool2d_backward' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selec |
| max_pool2d_with_indices_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected a tensor of dimension 4 and tensor.size[1] == 3 but got: dimension 2 and tensor.size[1] = 8 |
| max_pool3d_backward | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| max_pool3d_with_indices | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: max_pool3d: kernel_size must either be a single int, or a tuple of three ints |
| max_pool3d_with_indices_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: max_pool3d: kernel_size must either be a single int, or a tuple of three ints |
| max_unpool2d | ConvPoolKernels | unpaired (tp failed) | | | | | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnMaxUnpool2d workspace query failed: [PID: 136961] 2026-12-09-11:33:20.872.492 AclNN_Parameter_Error(EZ1001): The outp |
| max_unpool2d_backward | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| max_unpool3d | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: max_unpool3d:../third_party/op-plugin/op_plugin/ops/opapi/StructKernelNpuOpApi.cpp:2223 NPU function error: call aclnnMaxUnpool3d failed, error code is 161002
[ERROR] 2026-12-09-11:40:50 |
| max_unpool3d_backward | ConvPoolKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| mean_dim_backward | ReduceKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| mse_loss | MiscKernels | unpaired (bad inputs) | | | | | RuntimeError: mse_loss:../third_party/op-plugin/op_plugin/ops/opapi/MseLossKernelNpuOpApi.cpp:48 NPU function error: call aclnnMseLoss failed, error code is 161002
[ERROR] 2026-12-09-11:43:18 (PID:146 |
| mse_loss_backward | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| multi_margin_loss | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: inconsistent target size, expected 6 but got [4] |
| multi_margin_loss_backward | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: inconsistent target size, expected 6 but got [4, 4] |
| multilabel_soft_margin_loss | LossKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| multilabel_soft_margin_loss_backward | LossKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| multilabel_soft_margin_loss_target_backward | LossKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| multinomial | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: probability tensor contains either `inf`, `nan` or element < 0 |
| mv | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| nanmean | ReduceKernels | unpaired (tp failed) | | | | | TypeError: nanmean() received an invalid combination of arguments - got (Tensor, list, bool), but expected one of:
 * nanmean(Tensor self, int? dim=None, bool keepdim=False, *, DType? dtype=None): nan |
| nanmedian.dim_values | SelectKernels | unpaired (tp failed) | | | | | TypeError: nanmedian() got an unexpected keyword argument 'values' |
| nansum | ReduceKernels | unpaired (tp failed) | | | | | TypeError: nansum() got an unexpected keyword argument 'dtype' |
| native_alpha_dropout | RandomKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| native_batch_norm | NormalizationKernels | unpaired (tp failed) | | | | | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnBatchNorm workspace query failed: [PID: 226761] 2026-12-09-14:21:48.994.665 Execution_Error(EZ1009): Failed to execut |
| native_batch_norm_backward | NormalizationKernels | unpaired (tp failed) | | | | | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnBatchNormBackward workspace query failed: [PID: 226761] 2026-12-09-14:21:49.022.019 AclNN_Parameter_Error(EZ1001): Ex |
| native_dropout | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| native_dropout_backward | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| native_dropout_double_backward | RandomKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| native_feature_dropout | RandomKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| native_group_norm | NormalizationKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected weight to be a vector of size equal to the number of channels in input, but got weight of shape [4] and input of shape [2, 4, 5, 5] |
| native_group_norm_backward | NormalizationKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected dY.numel() == N * C * HxW to be true, but got false.  (Could this error message be improved?  If so, please report an enhancement request to PyTorch.) |
| native_layer_norm | NormalizationKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected weight to be of same shape as normalized_shape, but got weight of shape [4] and normalized_shape = [0, 1] |
| native_layer_norm_backward | NormalizationKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected weight to be of same shape as normalized_shape, but got weight of shape [4] and normalized_shape = [0, 1] |
| native_norm | ReduceKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'native_norm' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/cus |
| native_norm.ScalarOpt_dim_dtype | ReduceKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'native_norm.ScalarOpt_dim_dtype' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted duri |
| ndtr | UnaryKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| ndtri | UnaryKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| nll_loss | NormalizationKernels | unpaired (bad inputs) | | | | | RuntimeError: size mismatch (got input: [6, 8], target: [4]) |
| nll_loss2d | NormalizationKernels | unpaired (bad inputs) | | | | | RuntimeError: only batches of spatial targets supported (3D tensors) but got targets of dimension: 2 |
| nll_loss2d_backward | NormalizationKernels | unpaired (bad inputs) | | | | | RuntimeError: only batches of spatial targets supported (3D tensors) but got targets of dimension: 2 |
| nll_loss2d_forward | NormalizationKernels | unpaired (bad inputs) | | | | | RuntimeError: only batches of spatial targets supported (3D tensors) but got targets of dimension: 2 |
| nll_loss_backward | NormalizationKernels | unpaired (bad inputs) | | | | | RuntimeError: 0D or 1D target tensor expected, multi-target not supported |
| nll_loss_forward | NormalizationKernels | unpaired (bad inputs) | | | | | RuntimeError: 0D or 1D target tensor expected, multi-target not supported |
| norm.dim | ReduceKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| normal_ | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| nuclear_norm | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| one_hot | SelectKernels | unpaired (bad inputs) | | | | | RuntimeError: one_hot is only applicable to index tensor of type LongTensor. |
| ones | CopyKernels | unpaired (tp failed) | | | | | TypeError: ones() received an invalid combination of arguments - got (list, dtype=None, layout=None, device=None, pin_memory=None), but expected one of:
 * ones(int[] size, *, DType? dtype=None, Devic |
| ones_like | CopyKernels | unpaired (tp failed) | | | | | TypeError: ones_like() received an invalid combination of arguments - got (Tensor, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None), but expected one of:
 * ones_like(Tensor  |
| outer | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| permute_backward | ShapeKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| poisson_nll_loss_backward | LossKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| prod.dim_IntList | ReduceKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| q_per_channel_axis | QuantizerKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'q_per_channel_axis' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the select |
| q_per_channel_scales | QuantizerKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'q_per_channel_scales' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the sele |
| q_per_channel_zero_points | QuantizerKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'q_per_channel_zero_points' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the |
| q_scale | QuantizerKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'q_scale' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/custom  |
| q_zero_point | QuantizerKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'q_zero_point' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/cu |
| qscheme | QuantizerKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'qscheme' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/custom  |
| quantize_affine | AffineQuantKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantize_per_channel | QuantizeKernels | unpaired (bad inputs) | | | | | RuntimeError: quantize_per_channel() Expected a value of type 'int' for argument 'dtype' but instead found type 'NoneType'.
Position: 4
Value: None
Declaration: quantize_per_channel(Tensor |
| quantize_per_tensor | QuantizeKernels | unpaired (bad inputs) | | | | | RuntimeError: quantize_per_tensor() Expected a value of type 'int' for argument 'dtype' but instead found type 'NoneType'.
Position: 3
Value: None
Declaration: quantize_per_tensor(Tensor s |
| quantize_per_tensor_dynamic | QuantizerKernels | unpaired (bad inputs) | | | | | RuntimeError: quantize_per_tensor_dynamic() Expected a value of type 'int' for argument 'dtype' but instead found type 'NoneType'.
Position: 1
Value: None
Declaration: quantize_per_tensor_ |
| quantized_add | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_batch_norm | QuantizedKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'quantized_batch_norm' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the sele |
| quantized_batch_norm_relu | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_cat | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_cat_relu | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_clamp | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_conv1d | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_conv2d | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_conv2d_prepack | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_conv2d_unpack | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_conv3d | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_div | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_elu | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_group_norm | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_hardsigmoid | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_hardswish | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_instance_norm | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_layer_norm | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_leaky_relu | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_linear | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_linear_dynamic | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_max_pool1d | QuantizedKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'quantized_max_pool1d' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the sele |
| quantized_max_pool2d | QuantizedKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'quantized_max_pool2d' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the sele |
| quantized_max_pool3d | QuantizedKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'quantized_max_pool3d' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the sele |
| quantized_mul | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_relu | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_relu6 | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_sigmoid | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_sub | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| quantized_tanh | QuantizedKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| rand | RandomKernels | unpaired (tp failed) | | | | | TypeError: rand() received an invalid combination of arguments - got (list, dtype=None, layout=None, device=None, pin_memory=None), but expected one of:
 * rand(int[] size, *, DType? dtype=None, Devic |
| randint | RandomKernels | unpaired (host fallback) | | | | | result left the device; the call ran on the host |
| randint_like | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| randn | RandomKernels | unpaired (tp failed) | | | | | TypeError: randn() received an invalid combination of arguments - got (list, dtype=None, layout=None, device=None, pin_memory=None), but expected one of:
 * randn(int[] size, *, DType? dtype=None, Dev |
| random_ | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| randperm | RandomKernels | unpaired (host fallback) | | | | | result left the device; the call ran on the host |
| reflection_pad1d | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: padding size is expected to be 2, but got: 1 |
| reflection_pad1d_backward | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: false INTERNAL ASSERT FAILED at "/pytorch/reference/src/ATen/native/cpu/PaddingKernel.cpp":387, please report a bug to PyTorch. expect input dim to be 1d, 2d, or 3d. |
| reflection_pad2d | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: padding size is expected to be 4, but got: 2 |
| reflection_pad2d_backward | ShapeKernels | unpaired (bad inputs) | | | | | IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2) |
| reflection_pad3d | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: padding size is expected to be 6, but got: 3 |
| reflection_pad3d_backward | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: padding size is expected to be 6 |
| reflection_pad_nd | ShapeKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| reflection_pad_nd_backward | ShapeKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| repeat_interleave.Tensor | IndexKernels | unpaired (bad inputs) | | | | | NotImplementedError: "repeat_interleave_cpu" not implemented for 'Float' |
| replication_pad1d | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: padding size is expected to be 2 |
| replication_pad1d_backward | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: padding size is expected to be 2 |
| replication_pad2d | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: padding size is expected to be 4 |
| replication_pad2d_backward | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: padding size is expected to be 4 |
| replication_pad3d | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: padding size is expected to be 6 |
| replication_pad3d_backward | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: padding size is expected to be 6 |
| replication_pad_nd | ShapeKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| replication_pad_nd_backward | ShapeKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| rms_norm | NormalizationKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected weight to be of same shape as normalized_shape, but got weight of shape [4] and normalized_shape = [0, 1] |
| rnn_relu | RNNKernels | unpaired (bad inputs) | | | | | RuntimeError: got an incorrect number of RNN parameters |
| rnn_tanh | RNNKernels | unpaired (bad inputs) | | | | | RuntimeError: got an incorrect number of RNN parameters |
| roi_align | VisionKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| rotary_embedding | AttentionKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| rotary_embedding_backward | AttentionKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| rsub.Scalar | BinaryKernels | unpaired (tp failed) | | | | | TypeError: rsub() takes 2 positional arguments but 3 were given |
| scaled_dot_product_attention_backward | AttentionKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| searchsorted.Scalar | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: torch.searchsorted(): side can only be 'left' or 'right' but got sum |
| searchsorted.Tensor | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: torch.searchsorted(): side can only be 'left' or 'right' but got sum |
| sec | UnaryKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| select_backward | ShapeKernels | unpaired (bad inputs) | | | | | IndexError: select(): index 1 out of range for tensor of size [0, 1] at dimension 1 |
| select_scatter | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: expected src to have a size equal to the slice of self. src size = [6, 8], slice size = [6] |
| silu_and_mul | FusionKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| silu_and_mul_backward | FusionKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| silu_mul | FusionKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| silu_mul_backward | FusionKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| size.int | ShapeKernels | unpaired (tp failed) | | | | | TypeError: size() takes 1 positional argument but 2 were given |
| slice_backward | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: The size of tensor a (0) must match the size of tensor b (6) at non-singleton dimension 0 |
| smm | SparseKernels | unpaired (bad inputs) | | | | | RuntimeError: tensor.sspaddmm(...) can only be called on sparse tensors |
| smooth_l1_loss | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: smooth_l1_loss:../third_party/op-plugin/op_plugin/ops/opapi/SmoothL1LossKernelNpuOpApi.cpp:42 NPU function error: call aclnnSmoothL1Loss failed, error code is 161002
[ERROR] 2026-12-09-1 |
| smooth_l1_loss_backward | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| snn_lif_seq | SnnKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| snn_lif_step | SnnKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| snn_surrogate_grad | SnnKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| soft_margin_loss | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: soft_margin_loss:../third_party/op-plugin/op_plugin/ops/opapi/StructKernelNpuOpApi.cpp:3120 NPU function error: call aclnnSoftMarginLoss failed, error code is 161002
[ERROR] 2026-12-09-1 |
| soft_margin_loss_backward | LossKernels | unpaired (bad inputs) | | | | | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| sparse_add | SparseKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| sparse_coo_tensor | SparseKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| sparse_mask | SparseKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'sparse_mask' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/cus |
| sparse_mm | SparseKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| sparse_mul | SparseKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| sparse_sampled_addmm | SparseKernels | unpaired (bad inputs) | | | | | NotImplementedError: Could not run 'sparse_sampled_addmm' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the sele |
| sparse_sampled_addmm.out | SparseKernels | unpaired (no reference) | | | | | out variant, covered by its functional form |
| sparse_sum | SparseKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| spdiags | SparseKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| squared_difference | BinaryKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| squeeze_backward | ShapeKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| stft | SpectralKernels | unpaired (bad inputs) | | | | | RuntimeError: stft(torch.FloatTensor[6, 8], n_fft=1, hop_length=1, win_length=1, window=torch.FloatTensor{[6, 8]}, normalized=0, onesided=0, return_complex=0, align_to_window=0) : expected a 1D window |
| stft_backward | SpectralKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| stride.int | ShapeKernels | unpaired (tp failed) | | | | | TypeError: stride() takes 1 positional argument but 2 were given |
| sum_abs_error | ReduceKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| sum_squared_error | ReduceKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| svd | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| swish | UnaryKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| take | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| tanhshrink | ActivationKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| to_dense | SparseKernels | unpaired (tp failed) | | | | | TypeError: to_dense() got an unexpected keyword argument 'masked_grad' |
| to_sparse | SparseKernels | unpaired (bad inputs) | | | | | RuntimeError: dense_to_sparse: blocksize needs to be positive, but got [0, 1] |
| to_sparse.sparse_dim | SparseKernels | unpaired (tp failed) | | | | | TypeError: to_sparse: too many positional arguments |
| to_sparse_bsc | SparseKernels | unpaired (bad inputs) | | | | | RuntimeError: dense_to_sparse_bsc: blocksize needs to be positive, but got [0, 1] |
| to_sparse_bsr | SparseKernels | unpaired (bad inputs) | | | | | RuntimeError: dense_to_sparse_bsr: blocksize needs to be positive, but got [0, 1] |
| to_sparse_csr | SparseKernels | unpaired (tp failed) | | | | | TypeError: to_sparse_csr() takes 1 positional argument but 2 were given |
| topk | IndexKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| trace_backward | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: index_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| triangular_solve | MatmulKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507035 |
| unfold_backward | ShapeKernels | unpaired (bad inputs) | | | | | RuntimeError: output with shape [0, 1, 1] doesn't match the broadcast shape [0, 6, 8] |
| uniform_ | RandomKernels | unpaired (bad inputs) | | | | | RuntimeError: ACL stream synchronize failed, error code:507018 |
| unique | SelectKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| upsample_bicubic2d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected grad_output to be a tensor of dimension 4 but got: dimension 2 |
| upsample_bilinear2d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected grad_output to be a tensor of dimension 4 but got: dimension 2 |
| upsample_linear1d | ConvPoolKernels | unpaired (tp failed) | | | | | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnUpsampleLinear1d workspace query failed: [PID: 136961] 2026-12-09-11:33:21.587.042 AclNN_Parameter_Error(EZ1001): Sca |
| upsample_linear1d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected a tensor of dimension 3 and tensor.size[0] == 1 but got: dimension 2 and tensor.size[0] = 6 |
| upsample_nearest1d | ConvPoolKernels | unpaired (tp failed) | | | | | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnUpsampleNearest1d workspace query failed: [PID: 136961] 2026-12-09-11:33:21.584.002 AclNN_Parameter_Error(EZ1001): In |
| upsample_nearest1d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected a tensor of dimension 3 and tensor.size[0] == 1 but got: dimension 2 and tensor.size[0] = 6 |
| upsample_nearest2d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected grad_output to be a tensor of dimension 4 but got: dimension 2 |
| upsample_nearest3d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected grad_output to be a tensor of dimension 5 but got: dimension 2 |
| upsample_trilinear3d_backward | ConvPoolKernels | unpaired (bad inputs) | | | | | RuntimeError: Expected grad_output to be a tensor of dimension 5 but got: dimension 2 |
| xlog1py | BinaryKernels | unpaired (no reference) | | | | | the reference name has no callable entry |
| zeros | CopyKernels | unpaired (tp failed) | | | | | TypeError: zeros() received an invalid combination of arguments - got (list, dtype=None, layout=None, device=None, pin_memory=None), but expected one of:
 * zeros(int[] size, *, DType? dtype=None, Dev |
| zeros_like | CopyKernels | unpaired (tp failed) | | | | | TypeError: zeros_like() received an invalid combination of arguments - got (Tensor, dtype=None, layout=None, device=None, pin_memory=None, memory_format=None), but expected one of:
 * zeros_like(Tenso |
