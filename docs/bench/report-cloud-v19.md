# Per-operator comparison against torch_npu

- paired: 658 (parity pass)
- ahead of torch_npu: 384
- behind: 274
- tied: 0
- geometric mean: 1.125x
- paired timings without passing parity: 3
- unpaired: 493

| operator | family | variant | speedup | TP time | torch_npu time | parity | TP status | torch_npu status | reason |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| bitwise_not_ | LogicalKernels | 0 | 0.47x | 86.48us | 40.57us | pass | tp measured | torch measured |  |
| upsample_bicubic2d_backward | ConvPoolKernels | 0 | 0.48x | 86.95us | 41.39us | pass | tp measured | torch measured |  |
| bitwise_not | LogicalKernels | 0 | 0.48x | 86.82us | 41.83us | pass | tp measured | torch measured |  |
| __lshift__.Tensor | BinaryKernels | 0 | 0.49x | 86.87us | 42.48us | pass | tp measured | torch measured |  |
| cumprod_ | IndexKernels | 0 | 0.50x | 86.90us | 43.88us | pass | tp measured | torch measured |  |
| _prelu_kernel_backward | ActivationKernels | 0 | 0.52x | 54.36us | 28.09us | pass | tp measured | torch measured |  |
| cumprod | IndexKernels | 0 | 0.53x | 86.86us | 45.78us | pass | tp measured | torch measured |  |
| _foreach_addcdiv.Scalar | ForeachKernels | 0 | 0.55x | 67.02us | 36.73us | pass | tp measured | torch measured |  |
| _foreach_addcmul.Scalar | ForeachKernels | 0 | 0.55x | 67.01us | 36.95us | pass | tp measured | torch measured |  |
| bucketize.Tensor | IndexKernels | 4 | 0.56x | 86.02us | 48.32us | pass | tp measured | torch measured |  |
| slogdet | MatmulKernels | 3 | 0.58x | 86.47us | 50.14us | pass | tp measured | torch measured |  |
| _foreach_mul_.Scalar | ForeachKernels | 0 | 0.59x | 36.88us | 21.60us | pass | tp measured | torch measured |  |
| _foreach_maximum_.Scalar | ForeachKernels | 0 | 0.59x | 36.77us | 21.59us | pass | tp measured | torch measured |  |
| _foreach_sub_.List | ForeachKernels | 0 | 0.59x | 36.72us | 21.59us | pass | tp measured | torch measured |  |
| _foreach_div_.Scalar | ForeachKernels | 0 | 0.59x | 36.69us | 21.65us | pass | tp measured | torch measured |  |
| _foreach_clamp_min_.Scalar | ForeachKernels | 0 | 0.60x | 36.74us | 21.89us | pass | tp measured | torch measured |  |
| cummax | IndexKernels | 0 | 0.60x | 85.91us | 51.30us | pass | tp measured | torch measured |  |
| _foreach_lerp.List | ForeachKernels | 0 | 0.63x | 82.16us | 51.84us | pass | tp measured | torch measured |  |
| _foreach_pow.List | ForeachKernels | 0 | 0.63x | 82.45us | 52.05us | pass | tp measured | torch measured |  |
| _foreach_div.List | ForeachKernels | 0 | 0.63x | 82.17us | 51.88us | pass | tp measured | torch measured |  |
| _foreach_mul.List | ForeachKernels | 0 | 0.63x | 82.12us | 51.88us | pass | tp measured | torch measured |  |
| diag_embed | ShapeKernels | 0 | 0.65x | 93.54us | 61.05us | pass | tp measured | torch measured |  |
| bucketize.Scalar | IndexKernels | 4 | 0.66x | 86.99us | 57.85us | pass | tp measured | torch measured |  |
| searchsorted.Scalar | IndexKernels | 0 | 0.67x | 86.66us | 58.28us | pass | tp measured | torch measured |  |
| _foreach_addcmul_.ScalarList | ForeachKernels | 0 | 0.69x | 49.95us | 34.67us | pass | tp measured | torch measured |  |
| _foreach_addcdiv_.ScalarList | ForeachKernels | 0 | 0.69x | 49.79us | 34.56us | pass | tp measured | torch measured |  |
| _foreach_add_.Tensor | ForeachKernels | 0 | 0.70x | 49.74us | 34.90us | pass | tp measured | torch measured |  |
| _foreach_maximum_.List | ForeachKernels | 0 | 0.71x | 52.13us | 36.78us | pass | tp measured | torch measured |  |
| _foreach_clamp_min_.List | ForeachKernels | 0 | 0.71x | 52.02us | 36.73us | pass | tp measured | torch measured |  |
| _foreach_lerp_.List | ForeachKernels | 0 | 0.71x | 51.89us | 36.74us | pass | tp measured | torch measured |  |
| _foreach_addcdiv_.Scalar | ForeachKernels | 0 | 0.71x | 51.85us | 36.75us | pass | tp measured | torch measured |  |
| _foreach_mul_.List | ForeachKernels | 0 | 0.71x | 52.08us | 36.92us | pass | tp measured | torch measured |  |
| _foreach_div_.List | ForeachKernels | 0 | 0.71x | 52.33us | 37.10us | pass | tp measured | torch measured |  |
| _foreach_mul.Scalar | ForeachKernels | 0 | 0.71x | 51.85us | 36.77us | pass | tp measured | torch measured |  |
| _foreach_minimum_.List | ForeachKernels | 0 | 0.71x | 52.10us | 37.00us | pass | tp measured | torch measured |  |
| _foreach_div.Scalar | ForeachKernels | 0 | 0.71x | 51.88us | 36.89us | pass | tp measured | torch measured |  |
| _foreach_addcmul_.Scalar | ForeachKernels | 0 | 0.71x | 51.86us | 36.98us | pass | tp measured | torch measured |  |
| _foreach_clamp_max_.List | ForeachKernels | 0 | 0.71x | 51.89us | 37.06us | pass | tp measured | torch measured |  |
| isnan | LogicalKernels | 0 | 0.76x | 28.33us | 21.64us | pass | tp measured | torch measured |  |
| rsub.Scalar | BinaryKernels | 0 | 0.77x | 28.09us | 21.59us | pass | tp measured | torch measured |  |
| _foreach_clamp_max.List | ForeachKernels | 0 | 0.77x | 67.02us | 51.84us | pass | tp measured | torch measured |  |
| _foreach_clamp_min.List | ForeachKernels | 0 | 0.77x | 67.04us | 51.89us | pass | tp measured | torch measured |  |
| _foreach_minimum.List | ForeachKernels | 0 | 0.77x | 67.02us | 51.92us | pass | tp measured | torch measured |  |
| _foreach_maximum.List | ForeachKernels | 0 | 0.78x | 67.11us | 52.02us | pass | tp measured | torch measured |  |
| logcumsumexp | IndexKernels | 0 | 0.82x | 80.25us | 65.57us | pass | tp measured | torch measured |  |
| triplet_margin_loss | LossKernels | 0 | 0.83x | 114.94us | 95.43us | pass | tp measured | torch measured |  |
| rrelu_with_noise_ | ActivationKernels | 0 | 0.86x | 43.35us | 37.18us | pass | tp measured | torch measured |  |
| lgamma_ | UnaryKernels | 0 | 0.87x | 86.50us | 75.60us | pass | tp measured | torch measured |  |
| conv_transpose1d | ConvPoolKernels | 0 | 0.88x | 46.90us | 41.22us | pass | tp measured | torch measured |  |
| digamma_ | UnaryKernels | 0 | 0.88x | 86.42us | 76.42us | pass | tp measured | torch measured |  |
| embedding_renorm_ | NormalizationKernels | 0 | 0.91x | 84.61us | 77.34us | pass | tp measured | torch measured |  |
| _adaptive_avg_pool2d | ConvPoolKernels | 0 | 0.91x | 38.11us | 34.85us | pass | tp measured | torch measured |  |
| index_fill.Scalar | IndexKernels | 0 | 0.93x | 93.39us | 86.64us | pass | tp measured | torch measured |  |
| index_fill.int_Scalar | IndexKernels | 0 | 0.93x | 93.80us | 87.35us | pass | tp measured | torch measured |  |
| _foreach_clamp_max_.Scalar | ForeachKernels | 0 | 0.94x | 36.75us | 34.57us | pass | tp measured | torch measured |  |
| _foreach_minimum_.Scalar | ForeachKernels | 0 | 0.94x | 36.72us | 34.62us | pass | tp measured | torch measured |  |
| _foreach_minimum.Scalar | ForeachKernels | 0 | 0.94x | 36.74us | 34.68us | pass | tp measured | torch measured |  |
| _foreach_clamp_max.Scalar | ForeachKernels | 0 | 0.95x | 36.74us | 34.75us | pass | tp measured | torch measured |  |
| lgamma | UnaryKernels | 0 | 0.96x | 87.32us | 83.75us | pass | tp measured | torch measured |  |
| digamma | UnaryKernels | 0 | 0.96x | 86.61us | 83.57us | pass | tp measured | torch measured |  |
| _adaptive_avg_pool2d_backward | ConvPoolKernels | 0 | 0.97x | 46.50us | 45.01us | pass | tp measured | torch measured |  |
| sort | IndexKernels | 0 | 0.97x | 29.04us | 28.27us | pass | tp measured | torch measured |  |
| subtract_.Tensor | BinaryKernels | 0 | 0.97x | 21.94us | 21.38us | pass | tp measured | torch measured |  |
| matmul | MatmulKernels | 0 | 0.97x | 22.14us | 21.58us | pass | tp measured | torch measured |  |
| le.Scalar | BinaryKernels | 0 | 0.98x | 22.13us | 21.59us | pass | tp measured | torch measured |  |
| concatenate | IndexKernels | 0 | 0.98x | 22.03us | 21.57us | pass | tp measured | torch measured |  |
| div.Scalar_mode | BinaryKernels | 0 | 0.98x | 28.55us | 27.95us | pass | tp measured | torch measured |  |
| arccosh_ | UnaryKernels | 0 | 0.98x | 22.10us | 21.66us | pass | tp measured | torch measured |  |
| _foreach_pow.ScalarList | ForeachKernels | 0 | 0.98x | 52.99us | 51.95us | pass | tp measured | torch measured |  |
| sort.stable | IndexKernels | 0 | 0.98x | 29.00us | 28.43us | pass | tp measured | torch measured |  |
| acosh_ | UnaryKernels | 0 | 0.98x | 22.13us | 21.71us | pass | tp measured | torch measured |  |
| not_equal.Tensor | BinaryKernels | 0 | 0.98x | 22.06us | 21.68us | pass | tp measured | torch measured |  |
| _cummax_helper | IndexKernels | 0 | 0.98x | 46.47us | 45.67us | pass | tp measured | torch measured |  |
| relu6 | ActivationKernels | 0 | 0.98x | 21.98us | 21.60us | pass | tp measured | torch measured |  |
| embedding_backward | ConvPoolKernels | 5 | 0.98x | 35.16us | 34.56us | pass | tp measured | torch measured |  |
| divide.Scalar | BinaryKernels | 0 | 0.98x | 22.00us | 21.63us | pass | tp measured | torch measured |  |
| pow_.Scalar | BinaryKernels | 0 | 0.98x | 22.09us | 21.72us | pass | tp measured | torch measured |  |
| multiply_.Scalar | BinaryKernels | 0 | 0.98x | 22.04us | 21.68us | pass | tp measured | torch measured |  |
| aminmax | ReduceKernels | 0 | 0.98x | 28.56us | 28.10us | pass | tp measured | torch measured |  |
| sigmoid_ | UnaryKernels | 0 | 0.98x | 21.91us | 21.56us | pass | tp measured | torch measured |  |
| masked_fill_.Scalar | LogicalKernels | 0 | 0.98x | 21.98us | 21.64us | pass | tp measured | torch measured |  |
| fake_quantize_per_channel_affine_cachemask_backward | FakeQuantKernels | 0 | 0.98x | 28.59us | 28.14us | pass | tp measured | torch measured |  |
| isfinite | LogicalKernels | 0 | 0.98x | 21.99us | 21.65us | pass | tp measured | torch measured |  |
| true_divide_.Tensor | BinaryKernels | 0 | 0.98x | 22.33us | 21.99us | pass | tp measured | torch measured |  |
| sinh_ | UnaryKernels | 0 | 0.99x | 22.27us | 21.94us | pass | tp measured | torch measured |  |
| isposinf | LogicalKernels | 0 | 0.99x | 21.94us | 21.62us | pass | tp measured | torch measured |  |
| logical_xor | LogicalKernels | 0 | 0.99x | 21.90us | 21.59us | pass | tp measured | torch measured |  |
| acos_ | UnaryKernels | 0 | 0.99x | 22.07us | 21.76us | pass | tp measured | torch measured |  |
| mul.Tensor | BinaryKernels | 0 | 0.99x | 22.06us | 21.75us | pass | tp measured | torch measured |  |
| arctanh_ | UnaryKernels | 0 | 0.99x | 22.03us | 21.73us | pass | tp measured | torch measured |  |
| gather | IndexKernels | 0 | 0.99x | 21.96us | 21.66us | pass | tp measured | torch measured |  |
| upsample_linear1d_backward | ConvPoolKernels | 0 | 0.99x | 43.82us | 43.25us | pass | tp measured | torch measured |  |
| bitwise_xor_.Scalar | BinaryKernels | 0 | 0.99x | 21.87us | 21.60us | pass | tp measured | torch measured |  |
| fake_quantize_per_tensor_affine_cachemask_backward | FakeQuantKernels | 0 | 0.99x | 28.54us | 28.18us | pass | tp measured | torch measured |  |
| sub.Scalar | BinaryKernels | 0 | 0.99x | 21.89us | 21.62us | pass | tp measured | torch measured |  |
| celu | ActivationKernels | 0 | 0.99x | 21.83us | 21.56us | pass | tp measured | torch measured |  |
| add.Scalar | BinaryKernels | 0 | 0.99x | 22.17us | 21.90us | pass | tp measured | torch measured |  |
| bitwise_or_.Tensor | BinaryKernels | 0 | 0.99x | 21.91us | 21.65us | pass | tp measured | torch measured |  |
| log2_ | UnaryKernels | 0 | 0.99x | 22.02us | 21.76us | pass | tp measured | torch measured |  |
| asin_ | UnaryKernels | 0 | 0.99x | 22.22us | 21.96us | pass | tp measured | torch measured |  |
| lerp_.Tensor | BinaryKernels | 3 | 0.99x | 21.73us | 21.48us | pass | tp measured | torch measured |  |
| arccos_ | UnaryKernels | 0 | 0.99x | 22.12us | 21.87us | pass | tp measured | torch measured |  |
| xlogy_.Scalar_Other | BinaryKernels | 0 | 0.99x | 22.02us | 21.77us | pass | tp measured | torch measured |  |
| elu_backward | ActivationKernels | 0 | 0.99x | 21.85us | 21.61us | pass | tp measured | torch measured |  |
| rsub.Tensor | BinaryKernels | 0 | 0.99x | 21.88us | 21.64us | pass | tp measured | torch measured |  |
| exp2 | UnaryKernels | 0 | 0.99x | 21.98us | 21.75us | pass | tp measured | torch measured |  |
| hardswish | ActivationKernels | 0 | 0.99x | 21.79us | 21.57us | pass | tp measured | torch measured |  |
| divide.Tensor | BinaryKernels | 0 | 0.99x | 21.90us | 21.67us | pass | tp measured | torch measured |  |
| leaky_relu_ | ActivationKernels | 0 | 0.99x | 21.59us | 21.38us | pass | tp measured | torch measured |  |
| zeros_like | CopyKernels | 0 | 0.99x | 21.99us | 21.77us | pass | tp measured | torch measured |  |
| unique_dim_consecutive | SelectKernels | 0 | 0.99x | 924.32us | 915.32us | pass | tp measured | torch measured |  |
| atan | UnaryKernels | 0 | 0.99x | 21.83us | 21.63us | pass | tp measured | torch measured |  |
| var | ReduceKernels | 0 | 0.99x | 35.06us | 34.73us | pass | tp measured | torch measured |  |
| hardtanh_ | ActivationKernels | 0 | 0.99x | 21.76us | 21.55us | pass | tp measured | torch measured |  |
| less.Tensor | BinaryKernels | 0 | 0.99x | 21.91us | 21.71us | pass | tp measured | torch measured |  |
| full_like | CopyKernels | 0 | 0.99x | 21.82us | 21.63us | pass | tp measured | torch measured |  |
| logical_and_ | LogicalKernels | 0 | 0.99x | 21.81us | 21.62us | pass | tp measured | torch measured |  |
| pow.Scalar | BinaryKernels | 0 | 0.99x | 21.79us | 21.60us | pass | tp measured | torch measured |  |
| avg_pool1d | ConvPoolKernels | 0 | 0.99x | 34.89us | 34.59us | pass | tp measured | torch measured |  |
| conv_transpose2d | ConvPoolKernels | 0 | 0.99x | 41.36us | 41.00us | pass | tp measured | torch measured |  |
| arcsin_ | UnaryKernels | 0 | 0.99x | 22.15us | 21.96us | pass | tp measured | torch measured |  |
| pow.Tensor_Scalar | BinaryKernels | 0 | 0.99x | 21.82us | 21.63us | pass | tp measured | torch measured |  |
| subtract.Tensor | BinaryKernels | 0 | 0.99x | 21.81us | 21.63us | pass | tp measured | torch measured |  |
| index_fill.int_Tensor | IndexKernels | 0 | 0.99x | 922.81us | 915.16us | pass | tp measured | torch measured |  |
| index_fill.Tensor | IndexKernels | 0 | 0.99x | 922.48us | 914.93us | pass | tp measured | torch measured |  |
| silu_ | UnaryKernels | 0 | 0.99x | 21.46us | 21.29us | pass | tp measured | torch measured |  |
| tanh | UnaryKernels | 0 | 0.99x | 21.80us | 21.63us | pass | tp measured | torch measured |  |
| topk | IndexKernels | 0 | 0.99x | 42.85us | 42.51us | pass | tp measured | torch measured |  |
| softplus_backward | ActivationKernels | 0 | 0.99x | 21.75us | 21.58us | pass | tp measured | torch measured |  |
| divide_.Tensor | BinaryKernels | 0 | 0.99x | 22.07us | 21.89us | pass | tp measured | torch measured |  |
| masked_fill_ | LogicalKernels | 0 | 0.99x | 21.72us | 21.55us | pass | tp measured | torch measured |  |
| upsample_nearest2d_backward | ConvPoolKernels | 0 | 0.99x | 41.40us | 41.08us | pass | tp measured | torch measured |  |
| add_.Tensor | BinaryKernels | 0 | 0.99x | 21.70us | 21.53us | pass | tp measured | torch measured |  |
| conv2d | ConvPoolKernels | 0 | 0.99x | 41.73us | 41.42us | pass | tp measured | torch measured |  |
| exp_ | UnaryKernels | 0 | 0.99x | 21.82us | 21.66us | pass | tp measured | torch measured |  |
| nan_to_num | UnaryKernels | 0 | 0.99x | 21.92us | 21.76us | pass | tp measured | torch measured |  |
| atanh_ | UnaryKernels | 0 | 0.99x | 22.08us | 21.92us | pass | tp measured | torch measured |  |
| leaky_relu_backward | ActivationKernels | 0 | 0.99x | 21.72us | 21.56us | pass | tp measured | torch measured |  |
| inverse | MatmulKernels | 3 | 0.99x | 87.06us | 86.45us | pass | tp measured | torch measured |  |
| channel_shuffle | ShapeKernels | 3 | 0.99x | 21.78us | 21.63us | pass | tp measured | torch measured |  |
| multiply_.Tensor | BinaryKernels | 0 | 0.99x | 22.01us | 21.85us | pass | tp measured | torch measured |  |
| adaptive_avg_pool1d | ConvPoolKernels | 0 | 0.99x | 35.02us | 34.78us | pass | tp measured | torch measured |  |
| sgn | UnaryKernels | 0 | 0.99x | 21.83us | 21.69us | pass | tp measured | torch measured |  |
| fill_diagonal_ | ShapeKernels | 0 | 0.99x | 86.53us | 85.96us | pass | tp measured | torch measured |  |
| hardsigmoid_ | ActivationKernels | 0 | 0.99x | 21.70us | 21.56us | pass | tp measured | torch measured |  |
| ge.Scalar | BinaryKernels | 0 | 0.99x | 21.75us | 21.61us | pass | tp measured | torch measured |  |
| relu6_ | ActivationKernels | 0 | 0.99x | 21.82us | 21.68us | pass | tp measured | torch measured |  |
| ne.Scalar | BinaryKernels | 0 | 0.99x | 21.75us | 21.61us | pass | tp measured | torch measured |  |
| greater_equal.Tensor | BinaryKernels | 0 | 0.99x | 21.73us | 21.60us | pass | tp measured | torch measured |  |
| concat | IndexKernels | 0 | 0.99x | 21.78us | 21.65us | pass | tp measured | torch measured |  |
| tril_ | ShapeKernels | 0 | 0.99x | 21.75us | 21.63us | pass | tp measured | torch measured |  |
| greater | BinaryKernels | 0 | 0.99x | 21.71us | 21.58us | pass | tp measured | torch measured |  |
| maximum | BinaryKernels | 0 | 0.99x | 21.70us | 21.58us | pass | tp measured | torch measured |  |
| conv1d | ConvPoolKernels | 0 | 0.99x | 41.43us | 41.20us | pass | tp measured | torch measured |  |
| lerp_.Scalar | BinaryKernels | 0 | 0.99x | 21.76us | 21.64us | pass | tp measured | torch measured |  |
| xlogy.Scalar_Other | BinaryKernels | 0 | 0.99x | 22.05us | 21.94us | pass | tp measured | torch measured |  |
| remainder_.Tensor | BinaryKernels | 0 | 0.99x | 22.08us | 21.96us | pass | tp measured | torch measured |  |
| bitwise_or.Tensor | BinaryKernels | 0 | 0.99x | 21.70us | 21.59us | pass | tp measured | torch measured |  |
| mm | MatmulKernels | 0 | 0.99x | 21.66us | 21.55us | pass | tp measured | torch measured |  |
| sinh | UnaryKernels | 0 | 0.99x | 21.77us | 21.66us | pass | tp measured | torch measured |  |
| conv3d | ConvPoolKernels | 0 | 1.00x | 48.32us | 48.08us | pass | tp measured | torch measured |  |
| log1p | UnaryKernels | 0 | 1.00x | 22.05us | 21.94us | pass | tp measured | torch measured |  |
| cat | IndexKernels | 0 | 1.00x | 21.82us | 21.71us | pass | tp measured | torch measured |  |
| sum | ReduceKernels | 0 | 1.00x | 21.71us | 21.61us | pass | tp measured | torch measured |  |
| atanh | UnaryKernels | 0 | 1.00x | 22.04us | 21.94us | pass | tp measured | torch measured |  |
| cosh_ | UnaryKernels | 0 | 1.00x | 22.01us | 21.91us | pass | tp measured | torch measured |  |
| logit_ | UnaryKernels | 0 | 1.00x | 22.16us | 22.06us | pass | tp measured | torch measured |  |
| sub_.Tensor | BinaryKernels | 0 | 1.00x | 21.59us | 21.50us | pass | tp measured | torch measured |  |
| logical_or | LogicalKernels | 0 | 1.00x | 21.68us | 21.59us | pass | tp measured | torch measured |  |
| nanmedian | SelectKernels | 0 | 1.00x | 63.43us | 63.14us | pass | tp measured | torch measured |  |
| xlogy_.Tensor | BinaryKernels | 0 | 1.00x | 22.12us | 22.02us | pass | tp measured | torch measured |  |
| arctanh | UnaryKernels | 0 | 1.00x | 22.00us | 21.91us | pass | tp measured | torch measured |  |
| bitwise_or.Scalar_Tensor | BinaryKernels | 0 | 1.00x | 21.67us | 21.58us | pass | tp measured | torch measured |  |
| clamp_max | BinaryKernels | 0 | 1.00x | 21.67us | 21.58us | pass | tp measured | torch measured |  |
| clamp_max.Tensor | BinaryKernels | 0 | 1.00x | 21.71us | 21.62us | pass | tp measured | torch measured |  |
| rsqrt_ | UnaryKernels | 0 | 1.00x | 21.99us | 21.90us | pass | tp measured | torch measured |  |
| _foreach_lerp.Scalar | ForeachKernels | 0 | 1.00x | 52.10us | 51.91us | pass | tp measured | torch measured |  |
| negative_ | UnaryKernels | 0 | 1.00x | 21.50us | 21.42us | pass | tp measured | torch measured |  |
| _foreach_pow_.Scalar | ForeachKernels | 0 | 1.00x | 22.19us | 22.11us | pass | tp measured | torch measured |  |
| nanmedian.dim | SelectKernels | 0 | 1.00x | 77.22us | 76.94us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact3d | ConvPoolKernels | 0 | 1.00x | 36.93us | 36.80us | pass | tp measured | torch measured |  |
| sigmoid | UnaryKernels | 0 | 1.00x | 21.67us | 21.60us | pass | tp measured | torch measured |  |
| greater_equal.Scalar | BinaryKernels | 0 | 1.00x | 21.68us | 21.61us | pass | tp measured | torch measured |  |
| argsort | IndexKernels | 0 | 1.00x | 28.79us | 28.69us | pass | tp measured | torch measured |  |
| _foreach_mul_.Tensor | ForeachKernels | 0 | 1.00x | 34.73us | 34.61us | pass | tp measured | torch measured |  |
| index_copy_ | IndexKernels | 0 | 1.00x | 56.42us | 56.23us | pass | tp measured | torch measured |  |
| clamp_min.Tensor | BinaryKernels | 0 | 1.00x | 21.67us | 21.60us | pass | tp measured | torch measured |  |
| absolute | UnaryKernels | 0 | 1.00x | 21.69us | 21.62us | pass | tp measured | torch measured |  |
| xlogy_ | BinaryKernels | 0 | 1.00x | 21.99us | 21.92us | pass | tp measured | torch measured |  |
| searchsorted.Tensor | IndexKernels | 0 | 1.00x | 87.05us | 86.78us | pass | tp measured | torch measured |  |
| __rshift__.Tensor | BinaryKernels | 0 | 1.00x | 86.93us | 86.66us | pass | tp measured | torch measured |  |
| sin | UnaryKernels | 0 | 1.00x | 21.67us | 21.61us | pass | tp measured | torch measured |  |
| _foreach_neg | ForeachKernels | 0 | 1.00x | 36.89us | 36.78us | pass | tp measured | torch measured |  |
| _foreach_lerp_.ScalarList | ForeachKernels | 0 | 1.00x | 34.68us | 34.58us | pass | tp measured | torch measured |  |
| _foreach_sub_.ScalarList | ForeachKernels | 0 | 1.00x | 36.93us | 36.83us | pass | tp measured | torch measured |  |
| masked_scatter_ | LogicalKernels | 0 | 1.00x | 22.23us | 22.17us | pass | tp measured | torch measured |  |
| silu_backward | UnaryKernels | 0 | 1.00x | 21.65us | 21.59us | pass | tp measured | torch measured |  |
| div.Scalar | BinaryKernels | 0 | 1.00x | 21.68us | 21.62us | pass | tp measured | torch measured |  |
| clamp.Tensor | BinaryKernels | 0 | 1.00x | 21.63us | 21.58us | pass | tp measured | torch measured |  |
| glu_backward | ActivationKernels | 0 | 1.00x | 60.63us | 60.48us | pass | tp measured | torch measured |  |
| scatter.value | IndexKernels | 0 | 1.00x | 71.61us | 71.42us | pass | tp measured | torch measured |  |
| scatter_.value | IndexKernels | 0 | 1.00x | 65.00us | 64.84us | pass | tp measured | torch measured |  |
| logical_xor_ | LogicalKernels | 0 | 1.00x | 21.58us | 21.53us | pass | tp measured | torch measured |  |
| all | LogicalKernels | 0 | 1.00x | 28.29us | 28.23us | pass | tp measured | torch measured |  |
| divide.Tensor_mode | BinaryKernels | 0 | 1.00x | 28.10us | 28.04us | pass | tp measured | torch measured |  |
| pow.Tensor_Tensor | BinaryKernels | 0 | 1.00x | 21.66us | 21.61us | pass | tp measured | torch measured |  |
| div.Tensor_mode | BinaryKernels | 0 | 1.00x | 28.22us | 28.16us | pass | tp measured | torch measured |  |
| conv_transpose3d | ConvPoolKernels | 0 | 1.00x | 54.42us | 54.30us | pass | tp measured | torch measured |  |
| erf | UnaryKernels | 0 | 1.00x | 21.65us | 21.60us | pass | tp measured | torch measured |  |
| clamp_min_ | BinaryKernels | 0 | 1.00x | 21.68us | 21.64us | pass | tp measured | torch measured |  |
| upsample_trilinear3d_backward | ConvPoolKernels | 0 | 1.00x | 152.22us | 151.91us | pass | tp measured | torch measured |  |
| atan_ | UnaryKernels | 0 | 1.00x | 21.55us | 21.51us | pass | tp measured | torch measured |  |
| bitwise_and_.Scalar | BinaryKernels | 0 | 1.00x | 21.65us | 21.61us | pass | tp measured | torch measured |  |
| bitwise_and.Tensor | BinaryKernels | 0 | 1.00x | 21.64us | 21.60us | pass | tp measured | torch measured |  |
| trace | ShapeKernels | 0 | 1.00x | 28.19us | 28.14us | pass | tp measured | torch measured |  |
| trapezoid | MiscKernels | 0 | 1.00x | 73.76us | 73.62us | pass | tp measured | torch measured |  |
| prelu | ActivationKernels | 0 | 1.00x | 21.68us | 21.64us | pass | tp measured | torch measured |  |
| median.dim | SelectKernels | 0 | 1.00x | 97.52us | 97.35us | pass | tp measured | torch measured |  |
| max | ReduceKernels | 0 | 1.00x | 21.67us | 21.63us | pass | tp measured | torch measured |  |
| arcsin | UnaryKernels | 0 | 1.00x | 22.03us | 21.99us | pass | tp measured | torch measured |  |
| asin | UnaryKernels | 0 | 1.00x | 22.05us | 22.02us | pass | tp measured | torch measured |  |
| bitwise_and.Scalar_Tensor | BinaryKernels | 0 | 1.00x | 21.64us | 21.61us | pass | tp measured | torch measured |  |
| kthvalue | SelectKernels | 0 | 1.00x | 42.84us | 42.78us | pass | tp measured | torch measured |  |
| clamp_.Tensor | BinaryKernels | 0 | 1.00x | 21.67us | 21.64us | pass | tp measured | torch measured |  |
| index_copy | IndexKernels | 0 | 1.00x | 56.45us | 56.37us | pass | tp measured | torch measured |  |
| softplus | ActivationKernels | 0 | 1.00x | 21.63us | 21.60us | pass | tp measured | torch measured |  |
| zero_ | CopyKernels | 0 | 1.00x | 21.52us | 21.50us | pass | tp measured | torch measured |  |
| bitwise_or.Scalar | BinaryKernels | 0 | 1.00x | 21.63us | 21.60us | pass | tp measured | torch measured |  |
| leaky_relu | ActivationKernels | 0 | 1.00x | 21.65us | 21.62us | pass | tp measured | torch measured |  |
| _foreach_minimum.ScalarList | ForeachKernels | 0 | 1.00x | 51.91us | 51.85us | pass | tp measured | torch measured |  |
| _adaptive_avg_pool3d_backward | ConvPoolKernels | 0 | 1.00x | 34.85us | 34.81us | pass | tp measured | torch measured |  |
| addcmul_ | BinaryKernels | 0 | 1.00x | 21.59us | 21.57us | pass | tp measured | torch measured |  |
| amin | ReduceKernels | 0 | 1.00x | 21.63us | 21.60us | pass | tp measured | torch measured |  |
| softshrink_backward | ActivationKernels | 0 | 1.00x | 21.59us | 21.57us | pass | tp measured | torch measured |  |
| bitwise_xor.Scalar_Tensor | BinaryKernels | 0 | 1.00x | 21.59us | 21.57us | pass | tp measured | torch measured |  |
| cumulative_trapezoid | MiscKernels | 0 | 1.00x | 80.28us | 80.20us | pass | tp measured | torch measured |  |
| bitwise_xor_.Tensor | BinaryKernels | 0 | 1.00x | 21.80us | 21.78us | pass | tp measured | torch measured |  |
| clamp_max_.Tensor | BinaryKernels | 0 | 1.00x | 21.54us | 21.52us | pass | tp measured | torch measured |  |
| convolution | ConvPoolKernels | 0 | 1.00x | 41.20us | 41.16us | pass | tp measured | torch measured |  |
| hardshrink | ActivationKernels | 0 | 1.00x | 21.61us | 21.59us | pass | tp measured | torch measured |  |
| _foreach_add.Tensor | ForeachKernels | 0 | 1.00x | 50.03us | 49.99us | pass | tp measured | torch measured |  |
| upsample_bicubic2d | ConvPoolKernels | 0 | 1.00x | 86.77us | 86.70us | pass | tp measured | torch measured |  |
| add.Tensor | BinaryKernels | 0 | 1.00x | 21.84us | 21.82us | pass | tp measured | torch measured |  |
| greater_equal | BinaryKernels | 0 | 1.00x | 21.63us | 21.61us | pass | tp measured | torch measured |  |
| fmod.Tensor | BinaryKernels | 0 | 1.00x | 21.63us | 21.61us | pass | tp measured | torch measured |  |
| neg_ | UnaryKernels | 0 | 1.00x | 21.61us | 21.59us | pass | tp measured | torch measured |  |
| index_fill_.Tensor | IndexKernels | 0 | 1.00x | 915.59us | 914.93us | pass | tp measured | torch measured |  |
| sigmoid_backward | UnaryKernels | 0 | 1.00x | 21.66us | 21.64us | pass | tp measured | torch measured |  |
| tan | UnaryKernels | 0 | 1.00x | 21.63us | 21.61us | pass | tp measured | torch measured |  |
| bitwise_and.Scalar | BinaryKernels | 0 | 1.00x | 21.66us | 21.64us | pass | tp measured | torch measured |  |
| frac_ | UnaryKernels | 0 | 1.00x | 28.07us | 28.05us | pass | tp measured | torch measured |  |
| true_divide_.Scalar | BinaryKernels | 0 | 1.00x | 21.90us | 21.89us | pass | tp measured | torch measured |  |
| _foreach_clamp_max.ScalarList | ForeachKernels | 0 | 1.00x | 51.91us | 51.88us | pass | tp measured | torch measured |  |
| unique_dim | SelectKernels | 0 | 1.00x | 924.98us | 924.46us | pass | tp measured | torch measured |  |
| tanh_ | UnaryKernels | 0 | 1.00x | 21.60us | 21.58us | pass | tp measured | torch measured |  |
| eq.Tensor | BinaryKernels | 0 | 1.00x | 21.59us | 21.58us | pass | tp measured | torch measured |  |
| _foreach_maximum.ScalarList | ForeachKernels | 0 | 1.00x | 51.87us | 51.85us | pass | tp measured | torch measured |  |
| index_fill_.int_Tensor | IndexKernels | 0 | 1.00x | 915.65us | 915.19us | pass | tp measured | torch measured |  |
| _foreach_pow.ScalarAndTensor | ForeachKernels | 0 | 1.00x | 37.04us | 37.02us | pass | tp measured | torch measured |  |
| reciprocal | UnaryKernels | 0 | 1.00x | 21.62us | 21.61us | pass | tp measured | torch measured |  |
| logical_not | LogicalKernels | 0 | 1.00x | 21.82us | 21.81us | pass | tp measured | torch measured |  |
| amax | ReduceKernels | 0 | 1.00x | 21.59us | 21.58us | pass | tp measured | torch measured |  |
| upsample_nearest3d_backward | ConvPoolKernels | 0 | 1.00x | 282.25us | 282.15us | pass | tp measured | torch measured |  |
| embedding | ConvPoolKernels | 0 | 1.00x | 21.60us | 21.59us | pass | tp measured | torch measured |  |
| silu | UnaryKernels | 0 | 1.00x | 21.59us | 21.58us | pass | tp measured | torch measured |  |
| _unique | SelectKernels | 0 | 1.00x | 924.62us | 924.38us | pass | tp measured | torch measured |  |
| avg_pool3d | ConvPoolKernels | 0 | 1.00x | 100.08us | 100.06us | pass | tp measured | torch measured |  |
| _log_softmax | ReduceKernels | 0 | 1.00x | 21.57us | 21.56us | pass | tp measured | torch measured |  |
| eq.Scalar | BinaryKernels | 0 | 1.00x | 21.64us | 21.63us | pass | tp measured | torch measured |  |
| log1p_ | UnaryKernels | 0 | 1.00x | 21.75us | 21.75us | pass | tp measured | torch measured |  |
| logaddexp2 | BinaryKernels | 0 | 1.00x | 21.62us | 21.62us | pass | tp measured | torch measured |  |
| _foreach_add_.List | ForeachKernels | 0 | 1.00x | 36.73us | 36.73us | pass | tp measured | torch measured |  |
| _unique2 | SelectKernels | 0 | 1.00x | 924.31us | 924.30us | pass | tp measured | torch measured |  |
| grid_sampler_2d_backward | ConvPoolKernels | 0 | 1.00x | 113.12us | 113.12us | pass | tp measured | torch measured |  |
| std_mean | ReduceKernels | 0 | 1.00x | 34.84us | 34.84us | pass | tp measured | torch measured |  |
| pdist | ReduceKernels | 0 | 1.00x | 86.87us | 86.87us | pass | tp measured | torch measured |  |
| logical_and | LogicalKernels | 0 | 1.00x | 21.58us | 21.58us | pass | tp measured | torch measured |  |
| _foreach_pow_.List | ForeachKernels | 0 | 1.00x | 36.97us | 36.97us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact3d_backward | ConvPoolKernels | 0 | 1.00x | 282.31us | 282.35us | pass | tp measured | torch measured |  |
| dist | ReduceKernels | 0 | 1.00x | 28.19us | 28.19us | pass | tp measured | torch measured |  |
| _foreach_sqrt | ForeachKernels | 0 | 1.00x | 37.18us | 37.19us | pass | tp measured | torch measured |  |
| floor_divide_.Tensor | BinaryKernels | 0 | 1.00x | 21.98us | 21.99us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact1d_backward | ConvPoolKernels | 0 | 1.00x | 41.18us | 41.19us | pass | tp measured | torch measured |  |
| hardswish_ | ActivationKernels | 0 | 1.00x | 21.64us | 21.65us | pass | tp measured | torch measured |  |
| min | ReduceKernels | 0 | 1.00x | 21.60us | 21.60us | pass | tp measured | torch measured |  |
| _foreach_clamp_min.ScalarList | ForeachKernels | 0 | 1.00x | 51.86us | 51.88us | pass | tp measured | torch measured |  |
| less_equal.Scalar | BinaryKernels | 0 | 1.00x | 21.56us | 21.56us | pass | tp measured | torch measured |  |
| addr_ | BinaryKernels | 0 | 1.00x | 28.10us | 28.11us | pass | tp measured | torch measured |  |
| _foreach_add.List | ForeachKernels | 0 | 1.00x | 36.74us | 36.75us | pass | tp measured | torch measured |  |
| sub.Tensor | BinaryKernels | 0 | 1.00x | 21.60us | 21.61us | pass | tp measured | torch measured |  |
| sinc_ | UnaryKernels | 0 | 1.00x | 67.09us | 67.12us | pass | tp measured | torch measured |  |
| masked_select | SelectKernels | 0 | 1.00x | 915.08us | 915.51us | pass | tp measured | torch measured |  |
| mean | ReduceKernels | 0 | 1.00x | 21.65us | 21.66us | pass | tp measured | torch measured |  |
| cummin | IndexKernels | 0 | 1.00x | 47.75us | 47.77us | pass | tp measured | torch measured |  |
| logsumexp | ReduceKernels | 0 | 1.00x | 60.63us | 60.66us | pass | tp measured | torch measured |  |
| var.dim | ReduceKernels | 0 | 1.00x | 34.56us | 34.58us | pass | tp measured | torch measured |  |
| lt.Scalar | BinaryKernels | 0 | 1.00x | 21.71us | 21.72us | pass | tp measured | torch measured |  |
| all.dim | LogicalKernels | 0 | 1.00x | 28.07us | 28.09us | pass | tp measured | torch measured |  |
| addcmul | BinaryKernels | 0 | 1.00x | 21.61us | 21.62us | pass | tp measured | torch measured |  |
| div.Tensor | BinaryKernels | 0 | 1.00x | 21.63us | 21.64us | pass | tp measured | torch measured |  |
| _cummin_helper | IndexKernels | 0 | 1.00x | 47.86us | 47.90us | pass | tp measured | torch measured |  |
| gelu | UnaryKernels | 0 | 1.00x | 21.69us | 21.71us | pass | tp measured | torch measured |  |
| less_equal | BinaryKernels | 0 | 1.00x | 21.58us | 21.59us | pass | tp measured | torch measured |  |
| sqrt | UnaryKernels | 0 | 1.00x | 21.93us | 21.95us | pass | tp measured | torch measured |  |
| round_ | UnaryKernels | 0 | 1.00x | 21.57us | 21.59us | pass | tp measured | torch measured |  |
| isneginf | LogicalKernels | 0 | 1.00x | 21.58us | 21.60us | pass | tp measured | torch measured |  |
| _foreach_clamp_min.Scalar | ForeachKernels | 0 | 1.00x | 36.80us | 36.84us | pass | tp measured | torch measured |  |
| acosh | UnaryKernels | 0 | 1.00x | 22.00us | 22.02us | pass | tp measured | torch measured |  |
| native_batch_norm | NormalizationKernels | 0 | 1.00x | 37.12us | 37.15us | pass | tp measured | torch measured |  |
| embedding_dense_backward | ConvPoolKernels | 5 | 1.00x | 34.61us | 34.64us | pass | tp measured | torch measured |  |
| arccos | UnaryKernels | 0 | 1.00x | 21.98us | 22.00us | pass | tp measured | torch measured |  |
| not_equal | BinaryKernels | 0 | 1.00x | 21.59us | 21.61us | pass | tp measured | torch measured |  |
| divide.Scalar_mode | BinaryKernels | 0 | 1.00x | 28.08us | 28.11us | pass | tp measured | torch measured |  |
| mul.Scalar | BinaryKernels | 0 | 1.00x | 21.57us | 21.59us | pass | tp measured | torch measured |  |
| masked_scatter | LogicalKernels | 0 | 1.00x | 44.13us | 44.18us | pass | tp measured | torch measured |  |
| multiply.Tensor | BinaryKernels | 0 | 1.00x | 21.60us | 21.62us | pass | tp measured | torch measured |  |
| trunc | UnaryKernels | 0 | 1.00x | 21.59us | 21.62us | pass | tp measured | torch measured |  |
| std | ReduceKernels | 0 | 1.00x | 34.60us | 34.65us | pass | tp measured | torch measured |  |
| divide_.Scalar | BinaryKernels | 0 | 1.00x | 21.87us | 21.90us | pass | tp measured | torch measured |  |
| relu_ | UnaryKernels | 0 | 1.00x | 21.61us | 21.64us | pass | tp measured | torch measured |  |
| dot | MatmulKernels | 4 | 1.00x | 21.60us | 21.63us | pass | tp measured | torch measured |  |
| le.Tensor | BinaryKernels | 0 | 1.00x | 21.59us | 21.62us | pass | tp measured | torch measured |  |
| addr | BinaryKernels | 0 | 1.00x | 28.17us | 28.21us | pass | tp measured | torch measured |  |
| log_sigmoid | ActivationKernels | 0 | 1.00x | 21.56us | 21.59us | pass | tp measured | torch measured |  |
| avg_pool3d_backward | ConvPoolKernels | 0 | 1.00x | 99.73us | 99.87us | pass | tp measured | torch measured |  |
| abs | UnaryKernels | 0 | 1.00x | 21.59us | 21.62us | pass | tp measured | torch measured |  |
| _foreach_pow.Scalar | ForeachKernels | 0 | 1.00x | 36.72us | 36.78us | pass | tp measured | torch measured |  |
| threshold_backward | UnaryKernels | 0 | 1.00x | 21.56us | 21.59us | pass | tp measured | torch measured |  |
| gt.Scalar | BinaryKernels | 0 | 1.00x | 21.59us | 21.63us | pass | tp measured | torch measured |  |
| ceil_ | UnaryKernels | 0 | 1.00x | 21.62us | 21.65us | pass | tp measured | torch measured |  |
| _foreach_addcdiv.ScalarList | ForeachKernels | 0 | 1.00x | 49.69us | 49.77us | pass | tp measured | torch measured |  |
| log10 | UnaryKernels | 0 | 1.00x | 21.99us | 22.02us | pass | tp measured | torch measured |  |
| log2 | UnaryKernels | 0 | 1.00x | 22.00us | 22.03us | pass | tp measured | torch measured |  |
| erfc_ | UnaryKernels | 0 | 1.00x | 21.63us | 21.66us | pass | tp measured | torch measured |  |
| atan2 | BinaryKernels | 0 | 1.00x | 21.55us | 21.59us | pass | tp measured | torch measured |  |
| median | SelectKernels | 0 | 1.00x | 49.63us | 49.71us | pass | tp measured | torch measured |  |
| neg | UnaryKernels | 0 | 1.00x | 21.89us | 21.93us | pass | tp measured | torch measured |  |
| elu | ActivationKernels | 0 | 1.00x | 21.68us | 21.72us | pass | tp measured | torch measured |  |
| _foreach_add_.ScalarList | ForeachKernels | 0 | 1.00x | 36.66us | 36.72us | pass | tp measured | torch measured |  |
| prod | ReduceKernels | 0 | 1.00x | 21.56us | 21.59us | pass | tp measured | torch measured |  |
| erf_ | UnaryKernels | 0 | 1.00x | 21.59us | 21.62us | pass | tp measured | torch measured |  |
| nonzero | SelectKernels | 0 | 1.00x | 921.98us | 923.63us | pass | tp measured | torch measured |  |
| elu_ | ActivationKernels | 0 | 1.00x | 21.75us | 21.79us | pass | tp measured | torch measured |  |
| randn_like | RandomKernels | 0 | 1.00x | 45.79us | 45.88us | fail: max/diff/=3.59 | tp measured | torch measured |  |
| log | UnaryKernels | 0 | 1.00x | 21.93us | 21.98us | pass | tp measured | torch measured |  |
| sub_.Scalar | BinaryKernels | 0 | 1.00x | 21.63us | 21.67us | pass | tp measured | torch measured |  |
| sign_ | UnaryKernels | 0 | 1.00x | 21.62us | 21.66us | pass | tp measured | torch measured |  |
| arctan2_ | BinaryKernels | 0 | 1.00x | 21.81us | 21.86us | pass | tp measured | torch measured |  |
| fill_.Scalar | CopyKernels | 0 | 1.00x | 21.59us | 21.63us | pass | tp measured | torch measured |  |
| true_divide.Scalar | BinaryKernels | 0 | 1.00x | 21.60us | 21.65us | pass | tp measured | torch measured |  |
| arcsinh | UnaryKernels | 0 | 1.00x | 21.57us | 21.62us | pass | tp measured | torch measured |  |
| multiply.Scalar | BinaryKernels | 0 | 1.00x | 21.57us | 21.62us | pass | tp measured | torch measured |  |
| softshrink | ActivationKernels | 0 | 1.00x | 21.53us | 21.58us | pass | tp measured | torch measured |  |
| clamp_min | BinaryKernels | 0 | 1.00x | 21.57us | 21.62us | pass | tp measured | torch measured |  |
| triu_ | ShapeKernels | 0 | 1.00x | 21.86us | 21.91us | pass | tp measured | torch measured |  |
| mish | ActivationKernels | 0 | 1.00x | 21.55us | 21.60us | pass | tp measured | torch measured |  |
| upsample_trilinear3d | ConvPoolKernels | 0 | 1.00x | 87.09us | 87.30us | pass | tp measured | torch measured |  |
| convolution_backward | ConvPoolKernels | 0 | 1.00x | 73.51us | 73.68us | pass | tp measured | torch measured |  |
| upsample_nearest1d | ConvPoolKernels | 0 | 1.00x | 21.58us | 21.63us | pass | tp measured | torch measured |  |
| max.dim | ReduceKernels | 0 | 1.00x | 27.86us | 27.93us | pass | tp measured | torch measured |  |
| _foreach_div.Tensor | ForeachKernels | 0 | 1.00x | 49.62us | 49.74us | pass | tp measured | torch measured |  |
| sqrt_ | UnaryKernels | 0 | 1.00x | 21.63us | 21.68us | pass | tp measured | torch measured |  |
| index_fill_.Scalar | IndexKernels | 0 | 1.00x | 86.96us | 87.17us | pass | tp measured | torch measured |  |
| isclose | LogicalKernels | 0 | 1.00x | 21.53us | 21.59us | pass | tp measured | torch measured |  |
| subtract_.Scalar | BinaryKernels | 0 | 1.00x | 21.71us | 21.77us | pass | tp measured | torch measured |  |
| bitwise_and_.Tensor | BinaryKernels | 0 | 1.00x | 21.57us | 21.63us | pass | tp measured | torch measured |  |
| round | UnaryKernels | 0 | 1.00x | 21.58us | 21.64us | pass | tp measured | torch measured |  |
| true_divide.Tensor | BinaryKernels | 0 | 1.00x | 21.65us | 21.72us | pass | tp measured | torch measured |  |
| erfc | UnaryKernels | 0 | 1.00x | 21.77us | 21.84us | pass | tp measured | torch measured |  |
| bitwise_or_.Scalar | BinaryKernels | 0 | 1.00x | 21.56us | 21.63us | pass | tp measured | torch measured |  |
| remainder.Scalar_Tensor | BinaryKernels | 0 | 1.00x | 27.98us | 28.07us | pass | tp measured | torch measured |  |
| xlogy.Tensor | BinaryKernels | 0 | 1.00x | 21.97us | 22.04us | pass | tp measured | torch measured |  |
| where.self | LogicalKernels | 0 | 1.00x | 21.80us | 21.88us | pass | tp measured | torch measured |  |
| trunc_ | UnaryKernels | 0 | 1.00x | 21.65us | 21.72us | pass | tp measured | torch measured |  |
| bitwise_xor.Tensor | BinaryKernels | 0 | 1.00x | 21.53us | 21.60us | pass | tp measured | torch measured |  |
| nan_to_num_ | UnaryKernels | 0 | 1.00x | 21.57us | 21.65us | pass | tp measured | torch measured |  |
| rsqrt | UnaryKernels | 0 | 1.00x | 21.97us | 22.05us | pass | tp measured | torch measured |  |
| _foreach_add.Scalar | ForeachKernels | 0 | 1.00x | 36.90us | 37.03us | pass | tp measured | torch measured |  |
| logaddexp | BinaryKernels | 0 | 1.00x | 21.57us | 21.65us | pass | tp measured | torch measured |  |
| sin_ | UnaryKernels | 0 | 1.00x | 21.52us | 21.61us | pass | tp measured | torch measured |  |
| any.dim | LogicalKernels | 0 | 1.00x | 28.03us | 28.13us | pass | tp measured | torch measured |  |
| floor | UnaryKernels | 0 | 1.00x | 21.63us | 21.71us | pass | tp measured | torch measured |  |
| rand_like | RandomKernels | 0 | 1.00x | 45.77us | 45.95us | fail: max/diff/=0.91 | tp measured | torch measured |  |
| norm | ReduceKernels | 0 | 1.00x | 21.59us | 21.67us | pass | tp measured | torch measured |  |
| tril | ShapeKernels | 0 | 1.00x | 21.83us | 21.92us | pass | tp measured | torch measured |  |
| negative | UnaryKernels | 0 | 1.00x | 21.50us | 21.59us | pass | tp measured | torch measured |  |
| diff | ShapeKernels | 0 | 1.00x | 99.82us | 100.23us | pass | tp measured | torch measured |  |
| ones_like | CopyKernels | 0 | 1.00x | 21.68us | 21.77us | pass | tp measured | torch measured |  |
| abs_ | UnaryKernels | 0 | 1.00x | 21.63us | 21.72us | pass | tp measured | torch measured |  |
| upsample_nearest2d | ConvPoolKernels | 0 | 1.00x | 40.99us | 41.16us | pass | tp measured | torch measured |  |
| add_.Scalar | BinaryKernels | 0 | 1.00x | 21.58us | 21.67us | pass | tp measured | torch measured |  |
| ceil | UnaryKernels | 0 | 1.00x | 21.76us | 21.85us | pass | tp measured | torch measured |  |
| div_.Scalar | BinaryKernels | 0 | 1.00x | 21.69us | 21.79us | pass | tp measured | torch measured |  |
| index_fill_.int_Scalar | IndexKernels | 0 | 1.00x | 86.66us | 87.04us | pass | tp measured | torch measured |  |
| expm1 | UnaryKernels | 0 | 1.00x | 21.68us | 21.77us | pass | tp measured | torch measured |  |
| _foreach_add_.Scalar | ForeachKernels | 0 | 1.00x | 21.57us | 21.67us | pass | tp measured | torch measured |  |
| selu | ActivationKernels | 0 | 1.00x | 21.53us | 21.63us | pass | tp measured | torch measured |  |
| floor_divide | BinaryKernels | 0 | 1.00x | 21.50us | 21.60us | pass | tp measured | torch measured |  |
| fmod_.Tensor | BinaryKernels | 0 | 1.00x | 21.82us | 21.93us | pass | tp measured | torch measured |  |
| erfinv | UnaryKernels | 0 | 1.00x | 21.90us | 22.01us | pass | tp measured | torch measured |  |
| take | IndexKernels | 0 | 1.00x | 21.72us | 21.83us | pass | tp measured | torch measured |  |
| gt.Tensor | BinaryKernels | 0 | 1.00x | 21.59us | 21.70us | pass | tp measured | torch measured |  |
| _prelu_kernel | ActivationKernels | 0 | 1.00x | 21.52us | 21.62us | pass | tp measured | torch measured |  |
| hardsigmoid_backward | ActivationKernels | 0 | 1.00x | 21.65us | 21.76us | pass | tp measured | torch measured |  |
| addcdiv_ | BinaryKernels | 0 | 1.01x | 21.58us | 21.69us | pass | tp measured | torch measured |  |
| tan_ | UnaryKernels | 0 | 1.01x | 21.87us | 21.98us | pass | tp measured | torch measured |  |
| cos | UnaryKernels | 0 | 1.01x | 21.62us | 21.73us | pass | tp measured | torch measured |  |
| ne.Tensor | BinaryKernels | 0 | 1.01x | 21.53us | 21.64us | pass | tp measured | torch measured |  |
| greater.Scalar | BinaryKernels | 0 | 1.01x | 21.52us | 21.63us | pass | tp measured | torch measured |  |
| rrelu_with_noise_backward | ActivationKernels | 0 | 1.01x | 21.58us | 21.70us | pass | tp measured | torch measured |  |
| ge.Tensor | BinaryKernels | 0 | 1.01x | 21.61us | 21.73us | pass | tp measured | torch measured |  |
| _aminmax | ReduceKernels | 0 | 1.01x | 28.11us | 28.27us | pass | tp measured | torch measured |  |
| not_equal.Scalar | BinaryKernels | 0 | 1.01x | 21.59us | 21.71us | pass | tp measured | torch measured |  |
| cumsum_ | IndexKernels | 0 | 1.01x | 49.85us | 50.14us | pass | tp measured | torch measured |  |
| std.dim | ReduceKernels | 0 | 1.01x | 34.45us | 34.66us | pass | tp measured | torch measured |  |
| mish_backward | ActivationKernels | 0 | 1.01x | 21.52us | 21.65us | pass | tp measured | torch measured |  |
| cosh | UnaryKernels | 0 | 1.01x | 21.60us | 21.73us | pass | tp measured | torch measured |  |
| minimum | BinaryKernels | 0 | 1.01x | 21.58us | 21.71us | pass | tp measured | torch measured |  |
| lt.Tensor | BinaryKernels | 0 | 1.01x | 21.54us | 21.67us | pass | tp measured | torch measured |  |
| arccosh | UnaryKernels | 0 | 1.01x | 21.92us | 22.05us | pass | tp measured | torch measured |  |
| _foreach_mul.Tensor | ForeachKernels | 0 | 1.01x | 49.67us | 49.97us | pass | tp measured | torch measured |  |
| atan2_ | BinaryKernels | 0 | 1.01x | 21.80us | 21.94us | pass | tp measured | torch measured |  |
| exp | UnaryKernels | 0 | 1.01x | 21.73us | 21.87us | pass | tp measured | torch measured |  |
| clamp_min_.Tensor | BinaryKernels | 0 | 1.01x | 21.61us | 21.75us | pass | tp measured | torch measured |  |
| glu | ActivationKernels | 0 | 1.01x | 21.48us | 21.62us | pass | tp measured | torch measured |  |
| remainder.Scalar | BinaryKernels | 0 | 1.01x | 28.12us | 28.30us | pass | tp measured | torch measured |  |
| poisson_nll_loss | LossKernels | 3 | 1.01x | 56.32us | 56.70us | pass | tp measured | torch measured |  |
| remainder_.Scalar | BinaryKernels | 0 | 1.01x | 27.99us | 28.17us | pass | tp measured | torch measured |  |
| absolute_ | UnaryKernels | 0 | 1.01x | 21.51us | 21.65us | pass | tp measured | torch measured |  |
| grid_sampler_2d | ConvPoolKernels | 0 | 1.01x | 28.52us | 28.72us | pass | tp measured | torch measured |  |
| erfinv_ | UnaryKernels | 0 | 1.01x | 21.60us | 21.75us | pass | tp measured | torch measured |  |
| remainder.Tensor | BinaryKernels | 0 | 1.01x | 21.65us | 21.80us | pass | tp measured | torch measured |  |
| less | BinaryKernels | 0 | 1.01x | 21.65us | 21.80us | pass | tp measured | torch measured |  |
| _foreach_lerp.ScalarList | ForeachKernels | 0 | 1.01x | 49.67us | 50.03us | pass | tp measured | torch measured |  |
| _adaptive_avg_pool3d | ConvPoolKernels | 0 | 1.01x | 34.54us | 34.79us | pass | tp measured | torch measured |  |
| argmin | IndexKernels | 0 | 1.01x | 21.42us | 21.57us | pass | tp measured | torch measured |  |
| rad2deg_ | UnaryKernels | 0 | 1.01x | 21.73us | 21.89us | pass | tp measured | torch measured |  |
| any | LogicalKernels | 0 | 1.01x | 28.09us | 28.30us | pass | tp measured | torch measured |  |
| pow_.Tensor | BinaryKernels | 0 | 1.01x | 21.67us | 21.83us | pass | tp measured | torch measured |  |
| relu | UnaryKernels | 0 | 1.01x | 21.63us | 21.79us | pass | tp measured | torch measured |  |
| arctan | UnaryKernels | 0 | 1.01x | 21.64us | 21.80us | pass | tp measured | torch measured |  |
| expm1_ | UnaryKernels | 0 | 1.01x | 21.62us | 21.79us | pass | tp measured | torch measured |  |
| hardtanh | ActivationKernels | 0 | 1.01x | 21.42us | 21.59us | pass | tp measured | torch measured |  |
| _foreach_addcmul.ScalarList | ForeachKernels | 0 | 1.01x | 49.65us | 50.03us | pass | tp measured | torch measured |  |
| isreal | MiscKernels | 0 | 1.01x | 21.58us | 21.75us | pass | tp measured | torch measured |  |
| index_select | IndexKernels | 0 | 1.01x | 21.42us | 21.59us | pass | tp measured | torch measured |  |
| arcsinh_ | UnaryKernels | 0 | 1.01x | 21.40us | 21.57us | pass | tp measured | torch measured |  |
| bitwise_xor.Scalar | BinaryKernels | 0 | 1.01x | 21.55us | 21.72us | pass | tp measured | torch measured |  |
| _foreach_sub.List | ForeachKernels | 0 | 1.01x | 36.72us | 37.02us | pass | tp measured | torch measured |  |
| asinh | UnaryKernels | 0 | 1.01x | 21.40us | 21.58us | pass | tp measured | torch measured |  |
| exp2_ | UnaryKernels | 0 | 1.01x | 21.58us | 21.76us | pass | tp measured | torch measured |  |
| acos | UnaryKernels | 0 | 1.01x | 21.82us | 22.01us | pass | tp measured | torch measured |  |
| lerp | BinaryKernels | 0 | 1.01x | 21.75us | 21.94us | pass | tp measured | torch measured |  |
| grid_sampler_3d_backward | ConvPoolKernels | 0 | 1.01x | 111.99us | 113.06us | pass | tp measured | torch measured |  |
| xlogy.Scalar_Self | BinaryKernels | 0 | 1.01x | 21.84us | 22.05us | pass | tp measured | torch measured |  |
| addmm | MatmulKernels | 0 | 1.01x | 28.06us | 28.33us | pass | tp measured | torch measured |  |
| hardsigmoid | ActivationKernels | 0 | 1.01x | 21.60us | 21.82us | pass | tp measured | torch measured |  |
| _foreach_sub_.Scalar | ForeachKernels | 0 | 1.01x | 21.43us | 21.65us | pass | tp measured | torch measured |  |
| adaptive_avg_pool2d | ConvPoolKernels | 0 | 1.01x | 35.03us | 35.38us | pass | tp measured | torch measured |  |
| addmm_ | MatmulKernels | 0 | 1.01x | 28.06us | 28.34us | pass | tp measured | torch measured |  |
| less.Scalar | BinaryKernels | 0 | 1.01x | 21.46us | 21.68us | pass | tp measured | torch measured |  |
| _aminmax.dim | ReduceKernels | 0 | 1.01x | 28.10us | 28.40us | pass | tp measured | torch measured |  |
| celu_ | ActivationKernels | 0 | 1.01x | 21.43us | 21.66us | pass | tp measured | torch measured |  |
| upsample_nearest1d_backward | ConvPoolKernels | 0 | 1.01x | 41.12us | 41.56us | pass | tp measured | torch measured |  |
| deg2rad_ | UnaryKernels | 0 | 1.01x | 21.65us | 21.88us | pass | tp measured | torch measured |  |
| div_.Tensor | BinaryKernels | 0 | 1.01x | 21.60us | 21.84us | pass | tp measured | torch measured |  |
| triu | ShapeKernels | 0 | 1.01x | 21.56us | 21.79us | pass | tp measured | torch measured |  |
| reciprocal_ | UnaryKernels | 0 | 1.01x | 21.47us | 21.71us | pass | tp measured | torch measured |  |
| l1_loss | LossKernels | 3 | 1.01x | 28.03us | 28.34us | pass | tp measured | torch measured |  |
| sign | UnaryKernels | 0 | 1.01x | 21.38us | 21.62us | pass | tp measured | torch measured |  |
| argmax | IndexKernels | 0 | 1.01x | 28.11us | 28.43us | pass | tp measured | torch measured |  |
| _foreach_maximum.Scalar | ForeachKernels | 0 | 1.01x | 36.71us | 37.12us | pass | tp measured | torch measured |  |
| count_nonzero | SelectKernels | 0 | 1.01x | 41.06us | 41.53us | pass | tp measured | torch measured |  |
| hardswish_backward | ActivationKernels | 0 | 1.01x | 21.55us | 21.80us | pass | tp measured | torch measured |  |
| vdot | MatmulKernels | 4 | 1.01x | 21.50us | 21.76us | pass | tp measured | torch measured |  |
| cumsum | IndexKernels | 0 | 1.01x | 28.08us | 28.42us | pass | tp measured | torch measured |  |
| asinh_ | UnaryKernels | 0 | 1.01x | 21.58us | 21.84us | pass | tp measured | torch measured |  |
| less_equal.Tensor | BinaryKernels | 0 | 1.01x | 21.65us | 21.92us | pass | tp measured | torch measured |  |
| frac | UnaryKernels | 0 | 1.01x | 28.05us | 28.40us | pass | tp measured | torch measured |  |
| _foreach_div_.Tensor | ForeachKernels | 0 | 1.01x | 34.80us | 35.25us | pass | tp measured | torch measured |  |
| cos_ | UnaryKernels | 0 | 1.01x | 21.37us | 21.65us | pass | tp measured | torch measured |  |
| selu_ | ActivationKernels | 0 | 1.01x | 21.38us | 21.66us | pass | tp measured | torch measured |  |
| xlogy | BinaryKernels | 0 | 1.01x | 21.94us | 22.23us | pass | tp measured | torch measured |  |
| sinc | UnaryKernels | 0 | 1.01x | 66.84us | 67.74us | pass | tp measured | torch measured |  |
| square_ | UnaryKernels | 0 | 1.01x | 22.02us | 22.32us | pass | tp measured | torch measured |  |
| lerp.Tensor | BinaryKernels | 3 | 1.01x | 21.61us | 21.91us | pass | tp measured | torch measured |  |
| log_ | UnaryKernels | 0 | 1.01x | 21.46us | 21.75us | pass | tp measured | torch measured |  |
| gelu_ | UnaryKernels | 0 | 1.01x | 21.61us | 21.91us | pass | tp measured | torch measured |  |
| avg_pool2d_backward | ConvPoolKernels | 0 | 1.01x | 49.76us | 50.44us | pass | tp measured | torch measured |  |
| sgn_ | UnaryKernels | 0 | 1.01x | 21.65us | 21.95us | pass | tp measured | torch measured |  |
| threshold_ | ActivationKernels | 0 | 1.01x | 21.55us | 21.85us | pass | tp measured | torch measured |  |
| adaptive_avg_pool3d | ConvPoolKernels | 0 | 1.01x | 34.69us | 35.19us | pass | tp measured | torch measured |  |
| multilabel_margin_loss_forward | LossKernels | 4 | 1.02x | 41.11us | 41.74us | pass | tp measured | torch measured |  |
| hardshrink_backward | ActivationKernels | 0 | 1.02x | 21.52us | 21.85us | pass | tp measured | torch measured |  |
| square | UnaryKernels | 0 | 1.02x | 21.50us | 21.84us | pass | tp measured | torch measured |  |
| mul_.Scalar | BinaryKernels | 0 | 1.02x | 21.59us | 21.94us | pass | tp measured | torch measured |  |
| addcdiv | BinaryKernels | 0 | 1.02x | 21.26us | 21.62us | pass | tp measured | torch measured |  |
| tanh_backward | UnaryKernels | 0 | 1.02x | 21.24us | 21.60us | pass | tp measured | torch measured |  |
| logical_or_ | LogicalKernels | 0 | 1.02x | 21.58us | 21.95us | pass | tp measured | torch measured |  |
| _foreach_pow_.ScalarList | ForeachKernels | 0 | 1.02x | 43.19us | 43.96us | pass | tp measured | torch measured |  |
| threshold | ActivationKernels | 0 | 1.02x | 21.42us | 21.80us | pass | tp measured | torch measured |  |
| masked_fill.Scalar | LogicalKernels | 0 | 1.02x | 42.53us | 43.30us | pass | tp measured | torch measured |  |
| upsample_bilinear2d | ConvPoolKernels | 0 | 1.02x | 47.53us | 48.42us | pass | tp measured | torch measured |  |
| floor_ | UnaryKernels | 0 | 1.02x | 21.56us | 21.99us | pass | tp measured | torch measured |  |
| mul_.Tensor | BinaryKernels | 0 | 1.02x | 21.45us | 21.87us | pass | tp measured | torch measured |  |
| _softmax | ReduceKernels | 0 | 1.02x | 21.50us | 21.93us | pass | tp measured | torch measured |  |
| logical_not_ | LogicalKernels | 0 | 1.02x | 21.28us | 21.71us | pass | tp measured | torch measured |  |
| subtract.Scalar | BinaryKernels | 0 | 1.02x | 21.21us | 21.65us | pass | tp measured | torch measured |  |
| greater.Tensor | BinaryKernels | 0 | 1.02x | 21.56us | 22.00us | pass | tp measured | torch measured |  |
| min.dim | ReduceKernels | 0 | 1.02x | 28.07us | 28.64us | pass | tp measured | torch measured |  |
| mish_ | ActivationKernels | 0 | 1.02x | 21.56us | 22.08us | pass | tp measured | torch measured |  |
| log10_ | UnaryKernels | 0 | 1.02x | 21.18us | 21.69us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact2d | ConvPoolKernels | 0 | 1.03x | 41.25us | 42.32us | pass | tp measured | torch measured |  |
| softmax | ReduceKernels | 0 | 1.03x | 21.68us | 22.29us | pass | tp measured | torch measured |  |
| _foreach_sub.Scalar | ForeachKernels | 0 | 1.03x | 35.99us | 37.05us | pass | tp measured | torch measured |  |
| clamp_max_ | BinaryKernels | 0 | 1.03x | 21.60us | 22.29us | pass | tp measured | torch measured |  |
| scaled_dot_product_attention | FusionKernels | 3 | 1.03x | 155.90us | 160.94us | pass | tp measured | torch measured |  |
| signbit | UnaryKernels | 0 | 1.04x | 21.61us | 22.47us | pass | tp measured | torch measured |  |
| arctan_ | UnaryKernels | 0 | 1.04x | 21.07us | 21.94us | pass | tp measured | torch measured |  |
| stack | ShapeKernels | 0 | 1.04x | 20.96us | 21.85us | pass | tp measured | torch measured |  |
| _foreach_copy_ | ForeachKernels | 0 | 1.06x | 34.73us | 36.72us | pass | tp measured | torch measured |  |
| flip | ShapeKernels | 0 | 1.07x | 21.72us | 23.35us | pass | tp measured | torch measured |  |
| huber_loss | LossKernels | 3 | 1.08x | 95.48us | 103.38us | pass | tp measured | torch measured |  |
| scatter_reduce_.two | IndexKernels | 0 | 1.09x | 117.97us | 128.80us | pass | tp measured | torch measured |  |
| max_pool3d_with_indices | ConvPoolKernels | 0 | 1.09x | 36.79us | 40.18us | pass | tp measured | torch measured |  |
| hinge_embedding_loss | LossKernels | 3 | 1.11x | 99.77us | 110.57us | pass | tp measured | torch measured |  |
| bitwise_right_shift_.Tensor | BinaryKernels | 0 | 1.12x | 86.77us | 97.16us | pass | tp measured | torch measured |  |
| avg_pool2d | ConvPoolKernels | 0 | 1.12x | 66.22us | 74.48us | pass | tp measured | torch measured |  |
| margin_ranking_loss | LossKernels | 3 | 1.13x | 67.49us | 76.08us | pass | tp measured | torch measured |  |
| bitwise_left_shift_.Tensor | BinaryKernels | 0 | 1.13x | 87.11us | 98.78us | pass | tp measured | torch measured |  |
| max_pool3d | ConvPoolKernels | 0 | 1.16x | 35.46us | 40.96us | pass | tp measured | torch measured |  |
| var_mean | ReduceKernels | 0 | 1.19x | 34.53us | 41.01us | pass | tp measured | torch measured |  |
| roll | ShapeKernels | 0 | 1.20x | 34.92us | 41.78us | pass | tp measured | torch measured |  |
| grid_sampler_3d | ConvPoolKernels | 0 | 1.22x | 28.17us | 34.34us | pass | tp measured | torch measured |  |
| gcd | IndexKernels | 1 | 1.23x | 27.91us | 34.40us | pass | tp measured | torch measured |  |
| item | CopyKernels | 0 | 1.25x | 17.60us | 22.06us | pass | tp measured | torch measured |  |
| bitwise_left_shift.Tensor | BinaryKernels | 0 | 1.25x | 86.68us | 108.72us | pass | tp measured | torch measured |  |
| bitwise_right_shift.Tensor | BinaryKernels | 0 | 1.25x | 86.24us | 108.22us | pass | tp measured | torch measured |  |
| renorm_ | NormalizationKernels | 0 | 1.27x | 35.13us | 44.45us | pass | tp measured | torch measured |  |
| _local_scalar_dense | CopyKernels | 0 | 1.27x | 17.26us | 21.95us | pass | tp measured | torch measured |  |
| isinf | LogicalKernels | 0 | 1.29x | 21.72us | 28.02us | pass | tp measured | torch measured |  |
| scatter.src | IndexKernels | 0 | 1.30x | 49.87us | 64.92us | pass | tp measured | torch measured |  |
| adaptive_max_pool3d | ConvPoolKernels | 0 | 1.31x | 28.11us | 36.88us | pass | tp measured | torch measured |  |
| _foreach_norm.Scalar | ForeachKernels | 0 | 1.34x | 37.06us | 49.83us | pass | tp measured | torch measured |  |
| scatter_.src | IndexKernels | 0 | 1.35x | 43.21us | 58.37us | pass | tp measured | torch measured |  |
| scatter_add_ | IndexKernels | 0 | 1.35x | 43.21us | 58.44us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact1d | ConvPoolKernels | 0 | 1.35x | 36.70us | 49.70us | pass | tp measured | torch measured |  |
| gcd_ | IndexKernels | 1 | 1.36x | 22.04us | 29.98us | pass | tp measured | torch measured |  |
| index_add | IndexKernels | 0 | 1.37x | 58.52us | 80.42us | pass | tp measured | torch measured |  |
| fft_fft | SpectralKernels | 0 | 1.38x | 52.11us | 72.02us | pass | tp measured | torch measured |  |
| fft_rfft | SpectralKernels | 0 | 1.39x | 51.46us | 71.71us | pass | tp measured | torch measured |  |
| copysign.Tensor | BinaryKernels | 0 | 1.41x | 73.70us | 103.94us | pass | tp measured | torch measured |  |
| _foreach_sub.ScalarList | ForeachKernels | 0 | 1.41x | 36.78us | 51.88us | pass | tp measured | torch measured |  |
| _foreach_mul.ScalarList | ForeachKernels | 0 | 1.41x | 36.81us | 51.93us | pass | tp measured | torch measured |  |
| _foreach_div.ScalarList | ForeachKernels | 0 | 1.41x | 36.84us | 52.10us | pass | tp measured | torch measured |  |
| _foreach_add.ScalarList | ForeachKernels | 0 | 1.42x | 36.80us | 52.11us | pass | tp measured | torch measured |  |
| index_add_ | IndexKernels | 0 | 1.42x | 36.58us | 51.84us | pass | tp measured | torch measured |  |
| pairwise_distance | ReduceKernels | 0 | 1.43x | 34.73us | 49.75us | pass | tp measured | torch measured |  |
| _foreach_max | ForeachKernels | 0 | 1.44x | 34.83us | 50.03us | pass | tp measured | torch measured |  |
| where.Scalar | LogicalKernels | 0 | 1.44x | 34.56us | 49.73us | pass | tp measured | torch measured |  |
| renorm | NormalizationKernels | 0 | 1.45x | 34.92us | 50.57us | pass | tp measured | torch measured |  |
| fft_ifft | SpectralKernels | 0 | 1.51x | 51.73us | 78.28us | pass | tp measured | torch measured |  |
| masked_fill | LogicalKernels | 0 | 1.52x | 28.56us | 43.27us | pass | tp measured | torch measured |  |
| vander | ShapeKernels | 4 | 1.53x | 28.29us | 43.31us | pass | tp measured | torch measured |  |
| scatter_reduce.two | IndexKernels | 0 | 1.54x | 90.31us | 138.82us | pass | tp measured | torch measured |  |
| _assert_async | MiscKernels | 0 | 1.54x | 18.54us | 28.56us | pass | tp measured | torch measured |  |
| where.ScalarSelf | LogicalKernels | 0 | 1.54x | 28.12us | 43.38us | pass | tp measured | torch measured |  |
| scatter_reduce | IndexKernels | 0 | 1.55x | 89.76us | 138.73us | pass | tp measured | torch measured |  |
| where.ScalarOther | LogicalKernels | 0 | 1.57x | 27.70us | 43.56us | pass | tp measured | torch measured |  |
| lcm | IndexKernels | 1 | 1.58x | 66.63us | 105.42us | pass | tp measured | torch measured |  |
| hypot | BinaryKernels | 0 | 1.59x | 66.22us | 105.00us | pass | tp measured | torch measured |  |
| scatter_add | IndexKernels | 0 | 1.61x | 49.86us | 80.39us | pass | tp measured | torch measured |  |
| hypot_ | BinaryKernels | 0 | 1.62x | 59.89us | 96.98us | pass | tp measured | torch measured |  |
| lcm_ | IndexKernels | 1 | 1.65x | 59.16us | 97.75us | pass | tp measured | torch measured |  |
| ger | MatmulKernels | 4 | 1.68x | 21.52us | 36.12us | pass | tp measured | torch measured |  |
| linalg_vector_norm | ReduceKernels | 0 | 1.68x | 21.87us | 36.72us | pass | tp measured | torch measured |  |
| linalg_norm | ReduceKernels | 0 | 1.68x | 21.85us | 36.80us | pass | tp measured | torch measured |  |
| logit_backward | UnaryKernels | 0 | 1.69x | 22.05us | 37.16us | pass | tp measured | torch measured |  |
| rot90 | ShapeKernels | 0 | 1.69x | 21.84us | 36.85us | pass | tp measured | torch measured |  |
| bitwise_right_shift.Scalar_Tensor | BinaryKernels | 0 | 1.69x | 52.82us | 89.14us | pass | tp measured | torch measured |  |
| deg2rad | UnaryKernels | 0 | 1.69x | 21.80us | 36.82us | pass | tp measured | torch measured |  |
| copy_ | CopyKernels | 0 | 1.69x | 21.76us | 36.75us | pass | tp measured | torch measured |  |
| frobenius_norm.dim | ReduceKernels | 0 | 1.69x | 21.71us | 36.70us | pass | tp measured | torch measured |  |
| clone | CopyKernels | 0 | 1.69x | 21.73us | 36.76us | pass | tp measured | torch measured |  |
| _foreach_clamp_max_.ScalarList | ForeachKernels | 0 | 1.69x | 21.68us | 36.72us | pass | tp measured | torch measured |  |
| logit | UnaryKernels | 0 | 1.70x | 21.98us | 37.26us | pass | tp measured | torch measured |  |
| diag | ShapeKernels | 0 | 1.70x | 21.74us | 36.88us | pass | tp measured | torch measured |  |
| angle | UnaryKernels | 0 | 1.70x | 21.86us | 37.09us | pass | tp measured | torch measured |  |
| _amp_update_scale_ | AmpKernels | 0 | 1.70x | 21.75us | 36.90us | pass | tp measured | torch measured |  |
| linalg_cross | MatmulKernels | 3 | 1.70x | 21.71us | 36.83us | pass | tp measured | torch measured |  |
| rad2deg | UnaryKernels | 0 | 1.70x | 21.69us | 36.81us | pass | tp measured | torch measured |  |
| im2col | ShapeKernels | 3 | 1.70x | 21.64us | 36.75us | pass | tp measured | torch measured |  |
| _foreach_minimum_.ScalarList | ForeachKernels | 0 | 1.70x | 21.65us | 36.78us | pass | tp measured | torch measured |  |
| _foreach_lerp_.Scalar | ForeachKernels | 0 | 1.70x | 21.61us | 36.73us | pass | tp measured | torch measured |  |
| _foreach_maximum_.ScalarList | ForeachKernels | 0 | 1.70x | 21.63us | 36.77us | pass | tp measured | torch measured |  |
| nansum | ReduceKernels | 0 | 1.70x | 21.69us | 36.88us | pass | tp measured | torch measured |  |
| log_softmax | ReduceKernels | 0 | 1.70x | 21.60us | 36.73us | pass | tp measured | torch measured |  |
| mean.dim | ReduceKernels | 0 | 1.70x | 21.59us | 36.74us | pass | tp measured | torch measured |  |
| upsample_nearest3d | ConvPoolKernels | 0 | 1.70x | 21.73us | 37.04us | pass | tp measured | torch measured |  |
| sum.dim_IntList | ReduceKernels | 0 | 1.70x | 21.59us | 36.80us | pass | tp measured | torch measured |  |
| _foreach_zero_ | ForeachKernels | 0 | 1.71x | 21.59us | 36.84us | pass | tp measured | torch measured |  |
| _foreach_div_.ScalarList | ForeachKernels | 0 | 1.71x | 21.66us | 36.95us | pass | tp measured | torch measured |  |
| _foreach_clamp_min_.ScalarList | ForeachKernels | 0 | 1.71x | 21.57us | 36.81us | pass | tp measured | torch measured |  |
| _foreach_neg_ | ForeachKernels | 0 | 1.71x | 21.64us | 36.98us | pass | tp measured | torch measured |  |
| hardtanh_backward | ActivationKernels | 0 | 1.71x | 21.58us | 36.89us | pass | tp measured | torch measured |  |
| constant_pad_nd | ShapeKernels | 0 | 1.71x | 21.52us | 36.83us | pass | tp measured | torch measured |  |
| bitwise_left_shift.Scalar_Tensor | BinaryKernels | 0 | 1.72x | 52.65us | 90.38us | pass | tp measured | torch measured |  |
| _foreach_sqrt_ | ForeachKernels | 0 | 1.72x | 21.66us | 37.23us | pass | tp measured | torch measured |  |
| _foreach_mul_.ScalarList | ForeachKernels | 0 | 1.72x | 21.46us | 36.90us | pass | tp measured | torch measured |  |
| gelu_backward | UnaryKernels | 0 | 1.72x | 21.62us | 37.17us | pass | tp measured | torch measured |  |
| bitwise_left_shift_.Tensor_Scalar | BinaryKernels | 0 | 1.76x | 44.21us | 77.87us | pass | tp measured | torch measured |  |
| bitwise_right_shift_.Tensor_Scalar | BinaryKernels | 0 | 1.83x | 41.75us | 76.29us | pass | tp measured | torch measured |  |
| upsample_bilinear2d_backward | ConvPoolKernels | 0 | 1.83x | 47.39us | 86.77us | pass | tp measured | torch measured |  |
| fake_quantize_per_tensor_affine_cachemask | FakeQuantKernels | 0 | 1.85x | 49.94us | 92.26us | pass | tp measured | torch measured |  |
| fake_quantize_per_tensor_affine | FakeQuantKernels | 0 | 1.86x | 49.57us | 91.96us | pass | tp measured | torch measured |  |
| bitwise_right_shift.Tensor_Scalar | BinaryKernels | 0 | 1.93x | 46.44us | 89.48us | pass | tp measured | torch measured |  |
| is_pinned | ShapeKernels | 0 | 1.97x | 1.06us | 2.09us | pass | tp measured | torch measured |  |
| _choose_qparams_per_tensor | QuantizerKernels | 0 | 1.99x | 922.08us | 1830.97us | pass | tp measured | torch measured |  |
| diagflat | ShapeKernels | 0 | 2.00x | 21.65us | 43.21us | pass | tp measured | torch measured |  |
| any.dims | LogicalKernels | 0 | 2.01x | 28.09us | 56.47us | pass | tp measured | torch measured |  |
| all.dims | LogicalKernels | 0 | 2.01x | 28.07us | 56.47us | pass | tp measured | torch measured |  |
| permute | ShapeKernels | 0 | 2.05x | 3.13us | 6.40us | pass | tp measured | torch measured |  |
| to_sparse_csc | SparseKernels | 3 | 2.06x | 86.06us | 177.14us | pass | tp measured | torch measured |  |
| bitwise_left_shift.Tensor_Scalar | BinaryKernels | 0 | 2.06x | 44.45us | 91.60us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact2d_backward | ConvPoolKernels | 0 | 2.10x | 41.24us | 86.73us | pass | tp measured | torch measured |  |
| slice_scatter | ShapeKernels | 0 | 2.12x | 28.06us | 59.44us | pass | tp measured | torch measured |  |
| heaviside_ | BinaryKernels | 0 | 2.21x | 43.65us | 96.28us | pass | tp measured | torch measured |  |
| diagonal | ShapeKernels | 3 | 2.37x | 2.80us | 6.64us | pass | tp measured | torch measured |  |
| max_pool2d_with_indices | ConvPoolKernels | 0 | 2.40x | 28.23us | 67.62us | pass | tp measured | torch measured |  |
| rrelu_with_noise | ActivationKernels | 0 | 2.40x | 21.59us | 51.91us | pass | tp measured | torch measured |  |
| is_signed | ShapeKernels | 0 | 2.43x | 0.71us | 1.72us | pass | tp measured | torch measured |  |
| is_distributed | ShapeKernels | 0 | 2.44x | 0.69us | 1.68us | pass | tp measured | torch measured |  |
| is_contiguous | ShapeKernels | 0 | 2.45x | 0.70us | 1.71us | pass | tp measured | torch measured |  |
| empty_like | CopyKernels | 0 | 2.53x | 3.24us | 8.19us | fail: max/diff/=4.09e+31 | tp measured | torch measured |  |
| fmin | BinaryKernels | 0 | 2.55x | 41.10us | 104.95us | pass | tp measured | torch measured |  |
| fmax | BinaryKernels | 0 | 2.57x | 41.07us | 105.46us | pass | tp measured | torch measured |  |
| size | ShapeKernels | 0 | 2.85x | 0.69us | 1.98us | pass | tp measured | torch measured |  |
| is_complex | ShapeKernels | 0 | 2.90x | 0.59us | 1.73us | pass | tp measured | torch measured |  |
| dim | ShapeKernels | 0 | 2.91x | 0.54us | 1.58us | pass | tp measured | torch measured |  |
| is_floating_point | ShapeKernels | 0 | 2.92x | 0.60us | 1.75us | pass | tp measured | torch measured |  |
| max_pool1d_with_indices | ConvPoolKernels | 0 | 2.92x | 28.08us | 82.13us | pass | tp measured | torch measured |  |
| max_pool1d | ConvPoolKernels | 0 | 2.93x | 28.04us | 82.22us | pass | tp measured | torch measured |  |
| stride | ShapeKernels | 0 | 3.00x | 0.65us | 1.94us | pass | tp measured | torch measured |  |
| numel | ShapeKernels | 0 | 3.00x | 0.55us | 1.66us | pass | tp measured | torch measured |  |
| linalg_diagonal | ShapeKernels | 3 | 3.06x | 2.78us | 8.49us | pass | tp measured | torch measured |  |
| max_pool2d | ConvPoolKernels | 0 | 3.07x | 21.80us | 67.01us | pass | tp measured | torch measured |  |
| _foreach_copy | ForeachKernels | 0 | 4.18x | 34.72us | 145.01us | pass | tp measured | torch measured |  |
| copysign.Scalar | BinaryKernels | 0 | 4.42x | 21.58us | 95.27us | pass | tp measured | torch measured |  |
| heaviside | BinaryKernels | 0 | 4.86x | 21.63us | 105.02us | pass | tp measured | torch measured |  |
| fake_quantize_per_channel_affine | FakeQuantKernels | 4 | 6.40x | 22.07us | 141.26us | pass | tp measured | torch measured |  |
| fake_quantize_per_channel_affine_cachemask | FakeQuantKernels | 4 | 6.42x | 22.01us | 141.28us | pass | tp measured | torch measured |  |
| repeat | ShapeKernels | 0 | 6.50x | 3.00us | 19.48us | pass | tp measured | torch measured |  |
| pixel_unshuffle | ShapeKernels | 3 | 6.88x | 5.35us | 36.75us | pass | tp measured | torch measured |  |
| pixel_shuffle | ShapeKernels | 3 | 7.06x | 5.21us | 36.76us | pass | tp measured | torch measured |  |
| fmod.Scalar | BinaryKernels | 0 | 13.19x | 21.66us | 285.70us | pass | tp measured | torch measured |  |
| floor_divide.Scalar | BinaryKernels | 0 | 13.21x | 21.99us | 290.55us | pass | tp measured | torch measured |  |
| fmod_.Scalar | BinaryKernels | 0 | 13.48x | 21.76us | 293.36us | pass | tp measured | torch measured |  |
| floor_divide_.Scalar | BinaryKernels | 0 | 13.50x | 21.66us | 292.39us | pass | tp measured | torch measured |  |
| corrcoef | MiscKernels | 0 | 14.06x | 73.99us | 1040.25us | pass | tp measured | torch measured |  |
| linalg_slogdet | MatmulKernels | 3 | 21.21x | 86.34us | 1831.06us | pass | tp measured | torch measured |  |
| dequantize.self | QuantizerKernels | 0 | 67.25x | 0.85us | 56.92us | pass | tp measured | torch measured |  |
| log_sigmoid_backward | ActivationKernels | 0 |  |  | 21.61us |  | tp failed | torch measured | TypeError: log_sigmoid_backward() takes 2 positional arguments but 3 were given |
| tanhshrink | ActivationKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| choose_scale_float8 | AffineQuantKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| dequantize_affine | AffineQuantKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantize_affine | AffineQuantKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _scaled_dot_product_attention_math | AttentionKernels | 3 |  |  | 185.50us |  | tp failed | torch measured | TypeError: where condition must be a boolean tensor |
| _transform_bias_rescale_qkv | AttentionKernels |  |  |  |  |  | bad inputs |  | RuntimeError: Expected D % num_head == 0 to be true, but got false. (Could this error message be improved? If so, please report an enhancement request to PyTorch.) |
| _transform_bias_rescale_qkv | AttentionKernels | 3 |  |  | 26.64us |  |  | torch measured | missing TensorPlay case |
| fused_rope | AttentionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| rotary_embedding | AttentionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| rotary_embedding_backward | AttentionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| scaled_dot_product_attention_backward | AttentionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| __iand__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "bitwise_and_cpu" not implemented for 'Float' |
| __iand__.Tensor | BinaryKernels | 1 |  |  | 21.92us |  | no reference | torch measured | no binding on this side |
| __ilshift__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "lshift_cpu" not implemented for 'Float' |
| __ilshift__.Tensor | BinaryKernels | 1 |  |  | 41.10us |  | no reference | torch measured | no binding on this side |
| __ior__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "bitwise_or_cpu" not implemented for 'Float' |
| __ior__.Tensor | BinaryKernels | 1 |  |  | 21.66us |  | no reference | torch measured | no binding on this side |
| __irshift__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: "rshift_cpu" not implemented for 'Float' |
| __irshift__.Scalar | BinaryKernels | 1 |  |  | 71.74us |  |  | torch measured | missing TensorPlay case |
| __irshift__.Tensor | BinaryKernels | 1 |  |  | 85.58us |  | no reference | torch measured | no binding on this side |
| __ixor__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "bitwise_xor_cpu" not implemented for 'Float' |
| __ixor__.Tensor | BinaryKernels | 1 |  |  | 21.62us |  | no reference | torch measured | no binding on this side |
| __lshift__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "lshift_cpu" not implemented for 'Float' |
| __rshift__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: "rshift_cpu" not implemented for 'Float' |
| __rshift__.Scalar | BinaryKernels | 0 |  |  | 82.72us |  |  | torch measured | missing TensorPlay case |
| clamp | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: torch.clamp: At least one of 'min' or 'max' must not be None |
| clamp_ | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: torch.clamp: At least one of 'min' or 'max' must not be None |
| clamp_backward | BinaryKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| clip_ | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: torch.clamp: At least one of 'min' or 'max' must not be None |
| float_power_.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: the base given to float_power_ has dtype Float but the operation's result requires dtype Double |
| float_power_.Tensor | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: the base given to float_power_ has dtype Float but the operation's result requires dtype Double |
| fused_mul_add | BinaryKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fused_mul_add.Scalar | BinaryKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| squared_difference | BinaryKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| xlog1py | BinaryKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _conv_depthwise2d | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::_conv_depthwise2d' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selecti |
| adaptive_avg_pool2d_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| adaptive_avg_pool3d_backward | ConvPoolKernels | 3 |  |  | 34.47us |  | tp failed | torch measured | TypeError: adaptive_avg_pool3d_backward() got an unexpected keyword argument 'grad_input' |
| adaptive_max_pool1d | ConvPoolKernels | 0 |  |  | 43.18us |  | tp failed | torch measured | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnAdaptiveMaxPool2d workspace query failed: [PID: 439332] 2026-12-10-21:26:45.950.733 AclNN_Parameter_Error(EZ1001): Te |
| adaptive_max_pool2d | ConvPoolKernels | 0 |  |  | 28.44us |  | tp failed | torch measured | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnAdaptiveMaxPool2d workspace query failed: [PID: 439332] 2026-12-10-21:26:45.946.941 AclNN_Parameter_Error(EZ1001): Te |
| adaptive_max_pool2d_backward | ConvPoolKernels | 3 |  |  | 28.09us |  | tp failed | torch measured | TypeError: adaptive_max_pool2d_backward() takes 2 positional arguments but 3 were given |
| adaptive_max_pool2d_with_indices | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| adaptive_max_pool2d_with_indices_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| adaptive_max_pool3d_backward | ConvPoolKernels | 3 |  | 83.00us |  | pass | tp measured |  | missing torch_npu case |
| adaptive_max_pool3d_backward | ConvPoolKernels |  |  |  |  |  |  | bad inputs | RuntimeError: adaptive_max_pool3d_backward:../third_party/op-plugin/op_plugin/ops/opapi/AdaptiveMaxPool3dBackwardKernelNpuOpApi.cpp:67 NPU function error: call aclnnAdaptiveMaxPool3dBackward failed, e |
| conv1d_grad_bias | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv1d_grad_input | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv1d_grad_weight | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv2d_grad_bias | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv2d_grad_input | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv2d_grad_weight | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv2d_relu | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv3d_grad_bias | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv3d_grad_input | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv3d_grad_weight | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_depthwise3d | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::conv_depthwise3d' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selectiv |
| conv_transpose1d_grad_bias | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose1d_grad_input | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose1d_grad_weight | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose2d_grad_bias | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose2d_grad_input | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose2d_grad_weight | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose3d_grad_bias | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose3d_grad_input | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose3d_grad_weight | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| convolution_backward_overrideable | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: convolution_backward_overrideable: You are likely triggering this with tensor backend other than CPU/CUDA/MKLDNN, if this is intended, please use TORCH_LIBRARY_IMPL to override th |
| convolution_overrideable | ConvPoolKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: convolution_overrideable not implemented. You are likely triggering this with tensor backend other than CPU/CUDA/MKLDNN, if this is intended, please use TORCH_LIBRARY_IMPL to over |
| convolution_overrideable | ConvPoolKernels | 0 |  |  | 41.51us |  |  | torch measured | missing TensorPlay case |
| deform_conv2d | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| deform_conv2d_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| max_pool2d_backward | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::max_pool2d_backward' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selec |
| max_pool2d_with_indices_backward | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected a tensor of dimension 4 and tensor.size[2] == 7 but got: dimension 4 and tensor.size[2] = 4 |
| max_pool3d_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| max_pool3d_with_indices_backward | ConvPoolKernels | 3 |  | 86.03us |  | pass | tp measured |  | missing torch_npu case |
| max_pool3d_with_indices_backward | ConvPoolKernels |  |  |  |  |  |  | bad inputs | RuntimeError: max_pool3d_with_indices_backward:../third_party/op-plugin/op_plugin/ops/opapi/MaxPool3dWithIndicesBackwardKernelNpuOpApi.cpp:86 NPU function error: call aclnnMaxPool3dWithArgmaxBackward |
| max_unpool2d | ConvPoolKernels | 3 |  |  |  |  | tp failed |  | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnMaxUnpool2d workspace query failed: [PID: 439332] 2026-12-10-21:26:45.890.865 AclNN_Parameter_Error(EZ1001): The outp |
| max_unpool2d | ConvPoolKernels | 5 |  |  | 29.08us |  |  | torch measured | missing TensorPlay case |
| max_unpool2d_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| max_unpool3d | ConvPoolKernels | 3 |  | 64.26us |  | fail: max/diff/=2.34 | tp measured |  | missing torch_npu case |
| max_unpool3d | ConvPoolKernels |  |  |  |  |  |  | bad inputs | RuntimeError: max_unpool3d:../third_party/op-plugin/op_plugin/ops/opapi/StructKernelNpuOpApi.cpp:2256 NPU function error: call aclnnMaxUnpool3d failed, error code is 161002 [ERROR] 2026-12-10-21:26:55 |
| max_unpool3d_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| upsample_linear1d | ConvPoolKernels | 0 |  |  | 28.14us |  | tp failed | torch measured | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnUpsampleLinear1d workspace query failed: [PID: 439332] 2026-12-10-21:26:46.115.472 AclNN_Parameter_Error(EZ1001): Sca |
| contiguous | CopyKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::contiguous() Expected a value of type 'int' for argument 'memory_format' but instead found type 'NoneType'. Position: 1 Value: None Declaration: aten::contiguous(Tensor(a) self, *, |
| empty | CopyKernels | 0 |  |  | 5.94us |  | host fallback | torch measured | result left the device; the call ran on the host |
| empty.memory_format | CopyKernels | 0 |  |  | 5.97us |  | host fallback | torch measured | result left the device; the call ran on the host |
| full | CopyKernels | 0 |  |  | 8.03us |  | host fallback | torch measured | result left the device; the call ran on the host |
| ones | CopyKernels | 0 |  |  | 7.73us |  | host fallback | torch measured | result left the device; the call ran on the host |
| zeros | CopyKernels | 0 |  |  | 7.72us |  | host fallback | torch measured | result left the device; the call ran on the host |
| einsum | EinsumKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: einsum(): expected contraction path given in path parameter to have size 4 but got 2 |
| embedding_bag | EmbeddingKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int; but got torch.FloatTensor instead (while checking arguments for embedding_bag) |
| embedding_bag.padding_idx | EmbeddingKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int; but got torch.FloatTensor instead (while checking arguments for embedding_bag) |
| _fake_quantize_per_tensor_affine_cachemask_tensor_qparams | FakeQuantKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: a Tensor with 48 elements cannot be converted to Scalar |
| _fused_moving_avg_obs_fq_helper | FakeQuantKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Error in fused_moving_avg_obs_fake_quant_cpu: ch_axis must be < self.dim() |
| fake_quantize_per_tensor_affine.tensor_qparams | FakeQuantKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: a Tensor with 4 elements cannot be converted to Scalar |
| fused_moving_avg_obs_fake_quant | FakeQuantKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Error in fused_moving_avg_obs_fake_quant_cpu: ch_axis must be < self.dim() |
| _amp_foreach_non_finite_check_and_unscale_ | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: inv_scale must be a 1-element tensor. |
| _foreach_ | ForeachKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _foreach_addcdiv.Tensor | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | TypeError: 'float' object cannot be interpreted as an integer |
| _foreach_addcdiv_.Tensor | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | TypeError: 'float' object cannot be interpreted as an integer |
| _foreach_addcmul.Tensor | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | TypeError: 'float' object cannot be interpreted as an integer |
| _foreach_addcmul_.Tensor | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | TypeError: 'float' object cannot be interpreted as an integer |
| _foreach_clone | ForeachKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _foreach_mm | ForeachKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _foreach_powsum.Scalar | ForeachKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _foreach_sub.Tensor | ForeachKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _foreach_sub_.Tensor | ForeachKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_add | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_cos | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_div | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_exp | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_log | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_mm | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_mul | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_neg | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_pow | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_relu | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_sigmoid | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_sin | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_sqrt | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_sub | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| forward_tanh | ForwardKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| add_relu | FusionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fused_swiglu | FusionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fused_swiglu_backward | FusionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| silu_and_mul | FusionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| silu_and_mul_backward | FusionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| silu_mul | FusionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| silu_mul_backward | FusionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _index_put_impl_ | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::_index_put_impl_() Expected a value of type 'List[Optional[Tensor]]' for argument 'indices' but instead found type 'list'. Position: 1 Value: [0, 1] Declaration: aten::_index_put_i |
| index_put | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::index_put() Expected a value of type 'List[Optional[Tensor]]' for argument 'indices' but instead found type 'list'. Position: 1 Value: [0, 1] Declaration: aten::index_put(Tensor se |
| index_put_ | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::index_put_() Expected a value of type 'List[Optional[Tensor]]' for argument 'indices' but instead found type 'list'. Position: 1 Value: [0, 1] Declaration: aten::index_put_(Tensor( |
| repeat_interleave.Tensor | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "repeat_interleave_cpu" not implemented for 'Float' |
| masked_fill.Tensor | LogicalKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: masked_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| masked_fill_.Tensor | LogicalKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: masked_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| _ctc_loss | LossKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected 3-dimensional tensor, but got 2-dimensional tensor for argument #1 'log_probs' (while checking arguments for ctc_loss_allocate_outputs) |
| binary_cross_entropy | LossKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| binary_cross_entropy_backward | LossKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| binary_cross_entropy_with_logits | LossKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| binary_cross_entropy_with_logits_backward | LossKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| binary_cross_entropy_with_logits_target_backward | LossKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| cosine_embedding_loss | LossKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: The size of tensor a (4) must match the size of tensor b (6) at non-singleton dimension 0 |
| cosine_embedding_loss_backward | LossKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| ctc_loss.IntList | LossKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: input_lengths must be of size batch_size |
| ctc_loss.Tensor | LossKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: input_lengths must be integral |
| hinge_embedding_loss_backward | LossKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| huber_loss_backward | LossKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| kl_div | LossKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: kl_div: Integral inputs not supported. |
| kl_div_backward | LossKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| l1_loss_backward | LossKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| margin_ranking_loss_backward | LossKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| mse_loss_backward | LossKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| multi_margin_loss | LossKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: inconsistent target size, expected 6 but got [4] |
| multi_margin_loss_backward | LossKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: inconsistent target size, expected 6 but got [4, 4] |
| multilabel_soft_margin_loss | LossKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| multilabel_soft_margin_loss_backward | LossKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| multilabel_soft_margin_loss_target_backward | LossKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| poisson_nll_loss_backward | LossKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| smooth_l1_loss | LossKernels | 3 |  | 28.42us |  | pass | tp measured |  | missing torch_npu case |
| smooth_l1_loss | LossKernels |  |  |  |  |  |  | bad inputs | RuntimeError: smooth_l1_loss:../third_party/op-plugin/op_plugin/ops/opapi/SmoothL1LossKernelNpuOpApi.cpp:42 NPU function error: call aclnnSmoothL1Loss failed, error code is 161002 [ERROR] 2026-12-10-2 |
| smooth_l1_loss_backward | LossKernels | 3 |  | 111.43us |  | pass | tp measured |  | missing torch_npu case |
| smooth_l1_loss_backward | LossKernels |  |  |  |  |  |  | bad inputs | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| soft_margin_loss | LossKernels | 3 |  | 28.60us |  | pass | tp measured |  | missing torch_npu case |
| soft_margin_loss | LossKernels |  |  |  |  |  |  | bad inputs | RuntimeError: soft_margin_loss:../third_party/op-plugin/op_plugin/ops/opapi/StructKernelNpuOpApi.cpp:3176 NPU function error: call aclnnSoftMarginLoss failed, error code is 161002 [ERROR] 2026-12-10-2 |
| soft_margin_loss_backward | LossKernels | 3 |  | 107.49us |  | pass | tp measured |  | missing torch_npu case |
| soft_margin_loss_backward | LossKernels |  |  |  |  |  |  | bad inputs | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| _cholesky_solve_helper | MatmulKernels | 0 |  | 151.32us |  | fail: max/diff/=4.76e+16 | tp measured |  | missing torch_npu case |
| _cholesky_solve_helper | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| _compute_linear_combination | MatmulKernels | 0 |  | 67.91us |  | fail: max/diff/=1.92e+30 | tp measured |  | missing torch_npu case |
| _compute_linear_combination | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| _linalg_svd | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: torch.linalg.svd: keyword argument `driver=` is only supported on CUDA inputs with cuSOLVER backend. |
| _linalg_svd.U | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: torch.linalg.svd: keyword argument `driver=` is only supported on CUDA inputs with cuSOLVER backend. |
| addbmm | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2) |
| addbmm_ | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2) |
| addmv | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: vector + matrix @ vector expected, got 2, 2, 1 |
| addmv_ | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: vector + matrix @ vector expected, got 2, 2, 1 |
| baddbmm | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: The expanded size of the tensor (3) must match the existing size (4) at non-singleton dimension 2. Target sizes: [2, 4, 3]. Tensor sizes: [6, 4] |
| baddbmm_ | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: The expanded size of the tensor (3) must match the existing size (4) at non-singleton dimension 2. Target sizes: [2, 4, 3]. Tensor sizes: [6, 4] |
| bmm | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: batch1 must be a 3D tensor |
| chain_matmul | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: multi_dot(): tensors 0 and 1 with shapes [4, 5] and [4, 5] cannot be multiplied |
| chain_matmul.out | MatmulKernels |  |  |  |  |  | no reference | no reference | out variant, covered by its functional form |
| cholesky | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: cholesky: A must be batches of square matrices, but they are 6 by 8 matrices |
| cholesky_inverse | MatmulKernels | 3 |  | 92.74us |  | pass | tp measured |  | missing torch_npu case |
| cholesky_inverse | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| cholesky_solve | MatmulKernels | 3 |  | 108.38us |  | pass | tp measured |  | missing torch_npu case |
| cholesky_solve | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| cross | MatmulKernels | 3 |  | 21.81us |  | pass | tp measured |  | missing torch_npu case |
| cross | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| grouped_mm | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| inner | MatmulKernels | 0 |  | 21.56us |  | pass | tp measured |  | missing torch_npu case |
| inner | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| inner_backward_other | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| inner_backward_self | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| kron | MatmulKernels | 0 |  | 21.83us |  | pass | tp measured |  | missing torch_npu case |
| kron | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_cholesky | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: linalg.cholesky: A must be batches of square matrices, but they are 6 by 8 matrices |
| linalg_cholesky_ex | MatmulKernels | 3 |  |  |  |  | tp failed |  | RuntimeError: Calling linalg.cholesky on a CPU tensor requires a LAPACK library. TensorPlay resolves one at runtime from numpy's bundled OpenBLAS (install numpy and import it first, or set TP_LAPACK_L |
| linalg_cholesky_ex | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_cond | MatmulKernels | 0 |  | 105.98us |  | pass | tp measured |  | missing torch_npu case |
| linalg_cond | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_cond.p_str | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: linalg.cond(ord=sum): A must be batches of square matrices, but they are 6 by 8 matrices |
| linalg_matrix_norm | MatmulKernels | 0 |  | 34.61us |  | pass | tp measured |  | missing torch_npu case |
| linalg_matrix_norm | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_norm.str_ord | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: linalg.matrix_norm: Order sum not supported. |
| linalg_matrix_power | MatmulKernels | 3 |  | 28.08us |  | pass | tp measured |  | missing torch_npu case |
| linalg_matrix_power | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank | MatmulKernels | 0 |  | 95.24us |  | pass | tp measured |  | missing torch_npu case |
| linalg_matrix_rank | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank.atol_rtol_float | MatmulKernels | 0 |  | 95.32us |  | pass | tp measured |  | missing torch_npu case |
| linalg_matrix_rank.atol_rtol_float | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank.atol_rtol_tensor | MatmulKernels | 0 |  |  |  |  | tp failed |  | RuntimeError: Calling linalg.svd on a CPU tensor requires a LAPACK library. TensorPlay resolves one at runtime from numpy's bundled OpenBLAS (install numpy and import it first, or set TP_LAPACK_LIB to |
| linalg_matrix_rank.atol_rtol_tensor | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank.tol_tensor | MatmulKernels | 0 |  |  |  |  | tp failed |  | RuntimeError: Calling linalg.svd on a CPU tensor requires a LAPACK library. TensorPlay resolves one at runtime from numpy's bundled OpenBLAS (install numpy and import it first, or set TP_LAPACK_LIB to |
| linalg_matrix_rank.tol_tensor | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_sqrth | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| linalg_multi_dot | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: multi_dot(): tensors 0 and 1 with shapes [4, 5] and [4, 5] cannot be multiplied |
| linalg_polar | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| linalg_qr | MatmulKernels | 0 |  | 86.48us |  | pass | tp measured |  | missing torch_npu case |
| linalg_qr | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_solve_triangular | MatmulKernels | 3 |  | 63.88us |  | pass | tp measured |  | missing torch_npu case |
| linalg_solve_triangular | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_tensorinv | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected self to satisfy the requirement prod(self.shape[ind:]) == prod(self.shape[:ind]), but got 8 != 6 |
| linalg_tensorsolve | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected self to satisfy the requirement prod(self.shape[other.ndim:]) == prod(self.shape[:other.ndim]), but got 1 != 48 |
| linear | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x4 and 5x6) |
| matmul_backward_other | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| matmul_backward_self | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| matrix_power | MatmulKernels | 3 |  | 28.09us |  | pass | tp measured |  | missing torch_npu case |
| matrix_power | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| mv | MatmulKernels | 0 |  | 21.62us |  | pass | tp measured |  | missing torch_npu case |
| mv | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| nuclear_norm | MatmulKernels | 0 |  | 93.74us |  | pass | tp measured |  | missing torch_npu case |
| nuclear_norm | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| outer | MatmulKernels | 4 |  | 21.45us |  | pass | tp measured |  | missing torch_npu case |
| outer | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| svd | MatmulKernels | 0 |  | 87.10us |  | fail: max/diff/=0.801 | tp measured |  | missing torch_npu case |
| svd | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| triangular_solve | MatmulKernels | 3 |  | 92.96us |  | pass | tp measured |  | missing torch_npu case |
| triangular_solve | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| _assert_async.msg | MiscKernels | 0 |  |  | 30.12us |  | tp failed | torch measured | TypeError: _assert_async() takes 1 positional argument but 2 were given |
| _cumulative_trapezoid_backward | MiscKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _functional_assert_async.msg | MiscKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Boolean value of Tensor with more than one value is ambiguous |
| _trapezoid_backward | MiscKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| arange | MiscKernels | 0 |  |  | 7.09us |  | host fallback | torch measured | result left the device; the call ran on the host |
| arange.end | MiscKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| box_iou | MiscKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| cov | MiscKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: cov(): expected fweights to have one or fewer dimensions but got fweights with 2 dimensions |
| eye | MiscKernels | 0 |  |  | 6.48us |  | host fallback | torch measured | result left the device; the call ran on the host |
| linspace | MiscKernels | 0 |  |  | 6.09us |  | host fallback | torch measured | result left the device; the call ran on the host |
| logspace | MiscKernels | 0 |  |  | 6.72us |  | host fallback | torch measured | result left the device; the call ran on the host |
| mse_loss | MiscKernels | 3 |  | 82.07us |  | pass | tp measured |  | missing torch_npu case |
| mse_loss | MiscKernels |  |  |  |  |  |  | bad inputs | RuntimeError: mse_loss:../third_party/op-plugin/op_plugin/ops/opapi/MseLossKernelNpuOpApi.cpp:48 NPU function error: call aclnnMseLoss failed, error code is 161002 [ERROR] 2026-12-10-21:31:02 (PID:442 |
| _fused_rms_norm | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::_fused_rms_norm() is missing value for argument 'eps'. Declaration: aten::_fused_rms_norm(Tensor input, int[] normalized_shape, Tensor? weight, float? eps) -> (Tensor, Tensor) |
| _fused_rms_norm_backward | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::_fused_rms_norm_backward' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the |
| batch_norm | NormalizationKernels | 0 |  |  | 37.16us |  | tp failed | torch measured | TypeError: batch_norm() takes 8 positional arguments but 9 were given |
| batch_norm_backward | NormalizationKernels | 5 |  |  | 1370.62us |  | tp failed | torch measured | TypeError: batch_norm_backward() takes from 2 to 7 positional arguments but 11 were given |
| batch_norm_backward_elemt | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::batch_norm_backward_elemt' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the |
| batch_norm_backward_reduce | NormalizationKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: Could not run 'aten::batch_norm_backward_reduce' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during th |
| batch_norm_backward_reduce | NormalizationKernels | 5 |  |  | 56.52us |  |  | torch measured | missing TensorPlay case |
| batch_norm_elemt | NormalizationKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: Could not run 'aten::batch_norm_elemt' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selectiv |
| batch_norm_elemt | NormalizationKernels | 0 |  |  | 47.67us |  |  | torch measured | missing TensorPlay case |
| batch_norm_gather_stats_with_counts | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::batch_norm_gather_stats_with_counts' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted |
| batch_norm_stats | NormalizationKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: Could not run 'aten::batch_norm_stats' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selectiv |
| batch_norm_stats | NormalizationKernels | 0 |  |  | 34.91us |  |  | torch measured | missing TensorPlay case |
| cross_entropy_loss | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | ValueError: Expected input batch_size (6) to match target batch_size (4). |
| group_norm | NormalizationKernels | 0 |  |  | 53.49us |  | tp failed | torch measured | TypeError: group_norm() takes from 2 to 5 positional arguments but 6 were given |
| group_norm_backward | NormalizationKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| instance_norm | NormalizationKernels | 0 |  |  | 168.03us |  | tp failed | torch measured | TypeError: instance_norm() takes from 1 to 8 positional arguments but 9 were given |
| instance_norm_backward | NormalizationKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| layer_norm | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected weight to be of same shape as normalized_shape, but got weight of shape [4] and normalized_shape = [0, 1] |
| layer_norm_backward | NormalizationKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| native_batch_norm_backward | NormalizationKernels | 0 |  |  |  |  | tp failed |  | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnBatchNormBackward workspace query failed: [PID: 442908] 2026-12-10-21:31:10.662.906 AclNN_Parameter_Error(EZ1001): Ex |
| native_batch_norm_backward | NormalizationKernels |  |  |  |  |  |  | bad inputs | RuntimeError: native_batch_norm_backward:../third_party/op-plugin/op_plugin/ops/opapi/BatchNormBackwardKernelNpuOpApi.cpp:46 NPU function error: call aclnnBatchNormBackward failed, error code is 16100 |
| native_group_norm | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected weight to be a vector of size equal to the number of channels in input, but got weight of shape [4] and input of shape [2, 4, 5, 5] |
| native_group_norm_backward | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected dY.numel() == N * C * HxW to be true, but got false. (Could this error message be improved? If so, please report an enhancement request to PyTorch.) |
| native_layer_norm | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected weight to be of same shape as normalized_shape, but got weight of shape [4] and normalized_shape = [0, 1] |
| native_layer_norm_backward | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected weight to be of same shape as normalized_shape, but got weight of shape [4] and normalized_shape = [0, 1] |
| nll_loss | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: size mismatch (got input: [6, 8], target: [4]) |
| nll_loss2d | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: only batches of spatial targets supported (3D tensors) but got targets of dimension: 2 |
| nll_loss2d_backward | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: only batches of spatial targets supported (3D tensors) but got targets of dimension: 2 |
| nll_loss2d_forward | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: only batches of spatial targets supported (3D tensors) but got targets of dimension: 2 |
| nll_loss_backward | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: 0D or 1D target tensor expected, multi-target not supported |
| nll_loss_forward | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: 0D or 1D target tensor expected, multi-target not supported |
| rms_norm | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected weight to be of same shape as normalized_shape, but got weight of shape [4] and normalized_shape = [0, 1] |
| quantize_per_channel | QuantizeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::quantize_per_channel() is missing value for argument 'dtype'. Declaration: aten::quantize_per_channel(Tensor self, Tensor scales, Tensor zero_points, int axis, ScalarType dtype) -> |
| quantize_per_tensor | QuantizeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::quantize_per_tensor() is missing value for argument 'dtype'. Declaration: aten::quantize_per_tensor(Tensor self, float scale, int zero_point, ScalarType dtype) -> Tensor |
| quantized_add | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_batch_norm | QuantizedKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::quantized_batch_norm' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the sele |
| quantized_batch_norm_relu | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_cat | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_cat_relu | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_clamp | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_conv1d | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_conv2d | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_conv2d_prepack | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_conv2d_unpack | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_conv3d | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_div | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_elu | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_group_norm | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_hardsigmoid | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_hardswish | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_instance_norm | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_layer_norm | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_leaky_relu | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_linear | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_linear_dynamic | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_max_pool1d | QuantizedKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::quantized_max_pool1d' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the sele |
| quantized_max_pool2d | QuantizedKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::quantized_max_pool2d' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the sele |
| quantized_max_pool3d | QuantizedKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::quantized_max_pool3d' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the sele |
| quantized_mul | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_relu | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_relu6 | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_sigmoid | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_sub | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantized_tanh | QuantizedKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _empty_affine_quantized | QuantizerKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Creation of quantized tensor requires quantized dtype like torch.quint8 |
| _empty_per_channel_affine_quantized | QuantizerKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Creation of quantized tensor requires quantized dtype like torch.quint8 |
| _make_per_channel_quantized_tensor | QuantizerKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Creation of quantized tensor requires quantized dtype like torch.quint8 |
| _make_per_tensor_quantized_tensor | QuantizerKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Creation of quantized tensor requires quantized dtype like torch.quint8 |
| empty_quantized | QuantizerKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::empty_quantized' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective |
| int_repr | QuantizerKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::int_repr' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/custom |
| q_per_channel_axis | QuantizerKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::q_per_channel_axis' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the select |
| q_per_channel_scales | QuantizerKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::q_per_channel_scales' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the sele |
| q_per_channel_zero_points | QuantizerKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::q_per_channel_zero_points' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the |
| q_scale | QuantizerKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::q_scale' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/custom |
| q_zero_point | QuantizerKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::q_zero_point' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/cu |
| qscheme | QuantizerKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::qscheme' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/custom |
| quantize_per_tensor_dynamic | QuantizerKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::quantize_per_tensor_dynamic() Expected a value of type 'int' for argument 'dtype' but instead found type 'NoneType'. Position: 1 Value: None Declaration: aten::quantize_per_tensor_ |
| gru | RNNKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: got an incorrect number of RNN parameters |
| lstm | RNNKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: lstm expects two hidden states |
| rnn_relu | RNNKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: got an incorrect number of RNN parameters |
| rnn_tanh | RNNKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: got an incorrect number of RNN parameters |
| _alpha_dropout_backward | RandomKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _feature_dropout_backward | RandomKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| bernoulli | RandomKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected p_in >= 0 && p_in <= 1 to be true, but got false. (Could this error message be improved? If so, please report an enhancement request to PyTorch.) |
| bernoulli.p | RandomKernels | 0 |  | 36.70us |  | pass | tp measured |  | missing torch_npu case |
| bernoulli.p | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| bernoulli_.Tensor | RandomKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected p_in >= 0 && p_in <= 1 to be true, but got false. (Could this error message be improved? If so, please report an enhancement request to PyTorch.) |
| bernoulli_.float | RandomKernels | 0 |  | 36.94us |  | pass | tp measured |  | missing torch_npu case |
| bernoulli_.float | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| cauchy_ | RandomKernels | 0 |  | 93.95us |  | fail: max/diff/=64.5 | tp measured |  | missing torch_npu case |
| cauchy_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| exponential_ | RandomKernels | 0 |  | 79.95us |  | fail: max/diff/=3.54 | tp measured |  | missing torch_npu case |
| exponential_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| geometric_ | RandomKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: geometric_ expects p to be in (0, 1), but got p=1 |
| log_normal_ | RandomKernels | 0 |  | 52.53us |  | fail: max/diff/=36.8 | tp measured |  | missing torch_npu case |
| log_normal_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| multinomial | RandomKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: probability tensor contains either `inf`, `nan` or element < 0 |
| native_alpha_dropout | RandomKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| native_dropout | RandomKernels | 0 |  | 28.47us |  | pass | tp measured |  | missing torch_npu case |
| native_dropout | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| native_dropout_backward | RandomKernels | 0 |  | 34.90us |  | pass | tp measured |  | missing torch_npu case |
| native_dropout_backward | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| native_dropout_double_backward | RandomKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| native_feature_dropout | RandomKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| normal_ | RandomKernels | 0 |  | 45.88us |  | fail: max/diff/=3.36 | tp measured |  | missing torch_npu case |
| normal_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| rand | RandomKernels | 0 |  |  | 6.51us |  | host fallback | torch measured | result left the device; the call ran on the host |
| randint | RandomKernels | 0 |  |  | 8.91us |  | host fallback | torch measured | result left the device; the call ran on the host |
| randint_like | RandomKernels | 0 |  | 74.72us |  | pass | tp measured |  | missing torch_npu case |
| randint_like | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| randn | RandomKernels | 0 |  |  | 6.37us |  | host fallback | torch measured | result left the device; the call ran on the host |
| random_ | RandomKernels | 0 |  | 45.80us |  | fail: max/diff/=1.63e+07 | tp measured |  | missing torch_npu case |
| random_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| randperm | RandomKernels | 0 |  |  | 7.87us |  | host fallback | torch measured | result left the device; the call ran on the host |
| uniform_ | RandomKernels | 0 |  | 45.94us |  | pass | tp measured |  | missing torch_npu case |
| uniform_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| _log_softmax_backward_data | ReduceKernels | 0 |  |  | 21.71us |  | tp failed | torch measured | TypeError: _log_softmax_backward_data() received an invalid combination of arguments - got (Tensor, Tensor, int, int), but expected one of: * _log_softmax_backward_data(Tensor grad_output, Tensor out |
| _softmax_backward_data | ReduceKernels | 0 |  |  | 21.83us |  | tp failed | torch measured | TypeError: _softmax_backward_data() received an invalid combination of arguments - got (Tensor, Tensor, int, int), but expected one of: * _softmax_backward_data(Tensor grad_output, Tensor output, int |
| _sum_dim_backward | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| linalg__powsum | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| linalg_norm.ord_str | ReduceKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: linalg.matrix_norm: Order sum not supported. |
| mean_dim_backward | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| nanmean | ReduceKernels | 0 |  |  | 67.25us |  | tp failed | torch measured | TypeError: nanmean() received an invalid combination of arguments - got (Tensor, list, bool), but expected one of: * nanmean(Tensor self, int? dim=None, bool keepdim=False, *, DType? dtype=None): nan |
| native_norm | ReduceKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::native_norm' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/cus |
| native_norm.ScalarOpt_dim_dtype | ReduceKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::native_norm() is missing value for argument 'dtype'. Declaration: aten::native_norm.ScalarOpt_dim_dtype(Tensor self, Scalar? p, int[1] dim, bool keepdim, ScalarType? dtype) -> Tens |
| norm.dim | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| prod.dim_IntList | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| sum_abs_error | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| sum_squared_error | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _convert_indices_from_coo_to_csr | SelectKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Input is supposed to be a vector, but got 2 dimensional tensor. |
| bincount | SelectKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "bincount_cpu" not implemented for 'Float' |
| nanmedian.dim_values | SelectKernels | 0 |  |  |  |  | tp failed |  | TypeError: nanmedian() got an unexpected keyword argument 'values' |
| nanmedian.dim_values | SelectKernels |  |  |  |  |  |  | bad inputs | RuntimeError: _copy_from_and_resize now only support copy with same size, or dst.numel() == 0! [ERROR] 2026-12-10-21:34:03 (PID:446427, Device:0, RankID:-1) ERR01007 OPS feature not supported |
| one_hot | SelectKernels |  |  |  |  |  | bad inputs |  | RuntimeError: one_hot is only applicable to index tensor of type LongTensor. |
| one_hot | SelectKernels | 1 |  |  | 50.28us |  |  | torch measured | missing TensorPlay case |
| unique | SelectKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _chunk_cat | ShapeKernels | 0 |  |  | 37.02us |  | tp failed | torch measured | NotImplementedError: Kernel not found for op: _chunk_cat on backend: CPU |
| _version | ShapeKernels | 0 |  |  | 1.75us |  | no reference | torch measured | no binding on this side |
| block_diag | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::block_diag() expected at most 1 argument(s) but received 3 argument(s). Declaration: aten::block_diag(Tensor[] tensors) -> Tensor |
| broadcast_tensors | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::broadcast_tensors() expected at most 1 argument(s) but received 3 argument(s). Declaration: aten::broadcast_tensors(Tensor[] tensors) -> Tensor[] |
| broadcast_to | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: The expanded size of the tensor (1) must match the existing size (8) at non-singleton dimension 1. Target sizes: [0, 1]. Tensor sizes: [6, 8] |
| cartesian_prod | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::cartesian_prod() expected at most 1 argument(s) but received 3 argument(s). Declaration: aten::cartesian_prod(Tensor[] tensors) -> Tensor |
| circular_pad_nd | ShapeKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| circular_pad_nd_backward | ShapeKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| col2im | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected size of input's dimension 1 to be divisible by the product of kernel_size, but got input.size(1)=6 and kernel_size=(2, 2). |
| col2im_backward | ShapeKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| constant_pad_nd_backward | ShapeKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| diagonal_backward | ShapeKernels |  |  |  |  |  | bad inputs |  | IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2) |
| diagonal_backward | ShapeKernels | 7 |  |  | 36.77us |  |  | torch measured | missing TensorPlay case |
| diagonal_scatter | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2) |
| expand | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: The expanded size of the tensor (1) must match the existing size (8) at non-singleton dimension 1. Target sizes: [0, 1]. Tensor sizes: [6, 8] |
| im2col_backward | ShapeKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| is_coalesced | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: is_coalesced expected sparse coordinate tensor layout but got Strided |
| is_contiguous.memory_format | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::is_contiguous() is missing value for argument 'memory_format'. Declaration: aten::is_contiguous.memory_format(Tensor self, MemoryFormat memory_format) -> bool |
| is_quantized | ShapeKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| linalg_vander | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: N must be greater than 1. |
| permute_backward | ShapeKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| reflection_pad1d | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: padding size is expected to be 2, but got: 1 |
| reflection_pad1d_backward | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: false INTERNAL ASSERT FAILED at "/pytorch/aten/src/ATen/native/cpu/PaddingKernel.cpp":387, please report a bug to PyTorch. expect input dim to be 1d, 2d, or 3d. |
| reflection_pad2d | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: padding size is expected to be 4, but got: 2 |
| reflection_pad2d_backward | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | IndexError: Dimension out of range (expected to be in range of [-2, 1], but got 2) |
| reflection_pad3d | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: padding size is expected to be 6, but got: 3 |
| reflection_pad3d_backward | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: padding size is expected to be 6 |
| reflection_pad_nd | ShapeKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| reflection_pad_nd_backward | ShapeKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| replication_pad1d | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: padding size is expected to be 2 |
| replication_pad1d_backward | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: padding size is expected to be 2 |
| replication_pad2d | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: padding size is expected to be 4 |
| replication_pad2d_backward | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: padding size is expected to be 4 |
| replication_pad3d | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: padding size is expected to be 6 |
| replication_pad3d_backward | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: padding size is expected to be 6 |
| replication_pad_nd | ShapeKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| replication_pad_nd_backward | ShapeKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| select_backward | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | IndexError: select(): index 1 out of range for tensor of size [0, 1] at dimension 1 |
| select_scatter | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: expected src to have a size equal to the slice of self. src size = [6, 8], slice size = [6] |
| size.int | ShapeKernels | 0 |  |  | 2.65us |  | tp failed | torch measured | TypeError: size() takes 1 positional argument but 2 were given |
| slice_backward | ShapeKernels |  |  |  |  |  | bad inputs |  | RuntimeError: The size of tensor a (0) must match the size of tensor b (6) at non-singleton dimension 0 |
| slice_backward | ShapeKernels | 0 |  |  | 23.73us |  |  | torch measured | missing TensorPlay case |
| squeeze_backward | ShapeKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| stride.int | ShapeKernels | 0 |  |  | 2.63us |  | tp failed | torch measured | TypeError: stride() takes 1 positional argument but 2 were given |
| trace_backward | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: index_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| unfold_backward | ShapeKernels |  |  |  |  |  | bad inputs |  | RuntimeError: output with shape [0, 1, 1] doesn't match the broadcast shape [0, 6, 8] |
| unfold_backward | ShapeKernels | 5 |  |  | 20.81us |  |  | torch measured | missing TensorPlay case |
| snn_lif_seq | SnnKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| snn_lif_step | SnnKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| snn_surrogate_grad | SnnKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _coalesce | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::_coalesce' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/custo |
| _nnz | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::_nnz' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/custom bui |
| _sparse_addmm | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: mat1 and mat2 shapes cannot be multiplied (6x8 and 6x8) |
| _sparse_mm | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: mat1 and mat2 shapes cannot be multiplied (8x6 and 8x6) |
| _sparse_mm.reduce | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::_sparse_mm_reduce_impl' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the se |
| _sparse_sum | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: coalesce expected sparse coordinate tensor layout but got Strided |
| _sparse_sum.dim | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::_indices' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/custom |
| _sparse_sum.dim_dtype | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::_sparse_sum() is missing value for argument 'dtype'. Declaration: aten::_sparse_sum.dim_dtype(Tensor self, int[1] dim, *, ScalarType dtype) -> Tensor |
| _sparse_sum.dtype | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::_sparse_sum() is missing value for argument 'dtype'. Declaration: aten::_sparse_sum.dtype(Tensor self, *, ScalarType dtype) -> Tensor |
| _sparse_sum_backward | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::_sparse_sum_backward' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the sele |
| _spdiags | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Offsets must be scalar or vector |
| _to_sparse.sparse_dim | SparseKernels | 0 |  |  | 996.75us |  | no reference | torch measured | no binding on this side |
| _to_sparse_bsc | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse_bsc: blocksize needs to be positive, but got [0, 1] |
| _to_sparse_bsr | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse_bsr: blocksize needs to be positive, but got [0, 1] |
| _to_sparse_csc | SparseKernels | 3 |  |  | 176.08us |  | no reference | torch measured | no binding on this side |
| coalesce | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: coalesce expected sparse coordinate tensor layout but got Strided |
| smm | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: tensor.sspaddmm(...) can only be called on sparse tensors |
| sparse_add | SparseKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| sparse_coo_tensor | SparseKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| sparse_mask | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::sparse_mask' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/cus |
| sparse_mm | SparseKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| sparse_mul | SparseKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| sparse_sampled_addmm | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::sparse_sampled_addmm' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the sele |
| sparse_sampled_addmm.out | SparseKernels |  |  |  |  |  | no reference | no reference | out variant, covered by its functional form |
| sparse_sum | SparseKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| spdiags | SparseKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| to_dense | SparseKernels | 0 |  |  | 3.67us |  | tp failed | torch measured | TypeError: to_dense() got an unexpected keyword argument 'masked_grad' |
| to_sparse | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse: blocksize needs to be positive, but got [0, 1] |
| to_sparse.sparse_dim | SparseKernels | 0 |  |  | 998.69us |  | tp failed | torch measured | TypeError: to_sparse: too many positional arguments |
| to_sparse_bsc | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse_bsc: blocksize needs to be positive, but got [0, 1] |
| to_sparse_bsr | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse_bsr: blocksize needs to be positive, but got [0, 1] |
| to_sparse_csr | SparseKernels | 3 |  |  | 166.33us |  | tp failed | torch measured | TypeError: to_sparse_csr() takes 1 positional argument but 2 were given |
| fft_fft2 | SpectralKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Invalid number of data points (0) specified |
| fft_fft2_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_fft_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_ifft2 | SpectralKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Invalid number of data points (0) specified |
| fft_ifft2_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_ifft_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_irfft | SpectralKernels | 0 |  |  | 164.70us |  | tp failed | torch measured | RuntimeError: Expected is_cplx(self.dtype()) to be true, but got false. fft.irfft expects a complex input |
| fft_irfft2 | SpectralKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Invalid number of data points (0) specified |
| fft_irfft2_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_irfft_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_rfft2 | SpectralKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Invalid number of data points (0) specified |
| fft_rfft2_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_rfft_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| istft | SpectralKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: istft requires a complex-valued input tensor matching the output from stft with return_complex=True. |
| stft | SpectralKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: stft(torch.FloatTensor[6, 8], n_fft=1, hop_length=1, win_length=1, window=torch.FloatTensor{[6, 8]}, normalized=0, onesided=0, return_complex=0, align_to_window=0) : expected a 1D window |
| stft_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| cot | UnaryKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| csc | UnaryKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| entr | UnaryKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| ndtr | UnaryKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| ndtri | UnaryKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| sec | UnaryKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| swish | UnaryKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| roi_align | VisionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
