# Per-operator comparison against torch_npu

2026-12-10 云端 Ascend 910，CANN 9.1.0，Torch 2.10.0，torch_npu 2.10.0.post4。
两侧分进程测量，每个用例预热 12 次，取 5 组 60 次调用的同步耗时中位数。
隔离快照基于 `bf8569f`，包含首轮 ACLNN 调用、规约、roll 和插值前向改动。

扫测覆盖 32 个族的 1,098 个注册名，其中 471 个没有同变体配对计时。下表按变体保留两侧记录，因此未配对行数会多于未配对注册名数。
本表采用第一轮数值校验，随机输出和未初始化输出的逐值比较失败单列。后续定向复测见 [定向计时 CSV](report-cloud-v14-targeted.csv)。

- paired: 624 (parity pass)
- ahead of torch_npu: 484
- behind: 140
- tied: 0
- geometric mean: 1.267x
- paired timings without passing parity: 3
- unpaired: 533

| operator | family | variant | speedup | TP time | torch_npu time | parity | TP status | torch_npu status | reason |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| topk | IndexKernels | 0 | 0.37x | 78.78us | 28.83us | pass | tp measured | torch measured |  |
| _prelu_kernel_backward | ActivationKernels | 0 | 0.37x | 66.54us | 24.87us | pass | tp measured | torch measured |  |
| sort | IndexKernels | 0 | 0.45x | 49.48us | 22.20us | pass | tp measured | torch measured |  |
| sort.stable | IndexKernels | 0 | 0.47x | 50.49us | 23.63us | pass | tp measured | torch measured |  |
| _foreach_div_.Scalar | ForeachKernels | 0 | 0.52x | 29.56us | 15.25us | pass | tp measured | torch measured |  |
| argsort | IndexKernels | 0 | 0.53x | 41.77us | 22.11us | pass | tp measured | torch measured |  |
| triplet_margin_loss | LossKernels | 0 | 0.54x | 160.59us | 85.97us | pass | tp measured | torch measured |  |
| gcd | IndexKernels | 1 | 0.57x | 35.49us | 20.34us | pass | tp measured | torch measured |  |
| fft_fft | SpectralKernels | 0 | 0.57x | 95.68us | 54.92us | pass | tp measured | torch measured |  |
| _foreach_div.List | ForeachKernels | 0 | 0.57x | 69.42us | 39.87us | pass | tp measured | torch measured |  |
| _foreach_mul.List | ForeachKernels | 0 | 0.58x | 69.25us | 39.84us | pass | tp measured | torch measured |  |
| gcd_ | IndexKernels | 1 | 0.58x | 30.00us | 17.43us | pass | tp measured | torch measured |  |
| fft_rfft | SpectralKernels | 0 | 0.60x | 95.35us | 56.99us | pass | tp measured | torch measured |  |
| hinge_embedding_loss | LossKernels | 3 | 0.61x | 148.92us | 90.31us | pass | tp measured | torch measured |  |
| _foreach_pow.List | ForeachKernels | 0 | 0.62x | 65.72us | 40.55us | pass | tp measured | torch measured |  |
| _foreach_div.Scalar | ForeachKernels | 0 | 0.62x | 45.73us | 28.52us | pass | tp measured | torch measured |  |
| _foreach_lerp_.ScalarList | ForeachKernels | 0 | 0.63x | 39.07us | 24.76us | pass | tp measured | torch measured |  |
| _foreach_mul.Scalar | ForeachKernels | 0 | 0.64x | 45.97us | 29.26us | pass | tp measured | torch measured |  |
| _foreach_clamp_max.List | ForeachKernels | 0 | 0.64x | 62.63us | 40.17us | pass | tp measured | torch measured |  |
| randn_like | RandomKernels | 0 | 0.65x | 56.75us | 36.87us | fail: max/diff/=4.23 | tp measured | torch measured |  |
| _foreach_minimum.List | ForeachKernels | 0 | 0.65x | 62.39us | 40.69us | pass | tp measured | torch measured |  |
| _foreach_clamp_min.List | ForeachKernels | 0 | 0.65x | 61.78us | 40.42us | pass | tp measured | torch measured |  |
| logcumsumexp | IndexKernels | 0 | 0.65x | 98.42us | 64.38us | pass | tp measured | torch measured |  |
| rand_like | RandomKernels | 0 | 0.65x | 55.96us | 36.63us | fail: max/diff/=0.906 | tp measured | torch measured |  |
| _foreach_mul_.Scalar | ForeachKernels | 0 | 0.66x | 29.48us | 19.44us | pass | tp measured | torch measured |  |
| huber_loss | LossKernels | 3 | 0.66x | 159.36us | 105.24us | pass | tp measured | torch measured |  |
| _foreach_maximum.List | ForeachKernels | 0 | 0.66x | 61.20us | 40.54us | pass | tp measured | torch measured |  |
| upsample_linear1d_backward | ConvPoolKernels | 0 | 0.67x | 44.60us | 29.87us | pass | tp measured | torch measured |  |
| _foreach_mul_.List | ForeachKernels | 0 | 0.69x | 45.12us | 30.92us | pass | tp measured | torch measured |  |
| margin_ranking_loss | LossKernels | 3 | 0.69x | 94.97us | 65.75us | pass | tp measured | torch measured |  |
| _foreach_lerp.List | ForeachKernels | 0 | 0.69x | 62.86us | 43.66us | pass | tp measured | torch measured |  |
| var | ReduceKernels | 0 | 0.70x | 29.75us | 20.72us | pass | tp measured | torch measured |  |
| _foreach_div_.List | ForeachKernels | 0 | 0.70x | 44.84us | 31.33us | pass | tp measured | torch measured |  |
| adaptive_avg_pool1d | ConvPoolKernels | 0 | 0.70x | 45.30us | 31.67us | pass | tp measured | torch measured |  |
| isnan | LogicalKernels | 0 | 0.70x | 22.78us | 16.00us | pass | tp measured | torch measured |  |
| cumsum_ | IndexKernels | 0 | 0.71x | 51.49us | 36.50us | pass | tp measured | torch measured |  |
| avg_pool2d | ConvPoolKernels | 0 | 0.71x | 88.43us | 62.76us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact1d_backward | ConvPoolKernels | 0 | 0.71x | 42.14us | 29.92us | pass | tp measured | torch measured |  |
| std | ReduceKernels | 0 | 0.71x | 28.93us | 20.56us | pass | tp measured | torch measured |  |
| grid_sampler_2d | ConvPoolKernels | 0 | 0.71x | 25.90us | 18.42us | pass | tp measured | torch measured |  |
| avg_pool1d | ConvPoolKernels | 0 | 0.74x | 46.78us | 34.44us | pass | tp measured | torch measured |  |
| adaptive_avg_pool2d | ConvPoolKernels | 0 | 0.75x | 42.14us | 31.57us | pass | tp measured | torch measured |  |
| item | CopyKernels | 0 | 0.75x | 28.52us | 21.45us | pass | tp measured | torch measured |  |
| _local_scalar_dense | CopyKernels | 0 | 0.75x | 28.23us | 21.23us | pass | tp measured | torch measured |  |
| _foreach_norm.Scalar | ForeachKernels | 0 | 0.76x | 51.67us | 39.10us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact2d_backward | ConvPoolKernels | 0 | 0.76x | 42.54us | 32.27us | pass | tp measured | torch measured |  |
| _foreach_lerp.ScalarList | ForeachKernels | 0 | 0.76x | 49.03us | 37.21us | pass | tp measured | torch measured |  |
| _foreach_maximum_.Scalar | ForeachKernels | 0 | 0.76x | 23.57us | 17.89us | pass | tp measured | torch measured |  |
| _foreach_clamp_max_.List | ForeachKernels | 0 | 0.76x | 40.67us | 30.98us | pass | tp measured | torch measured |  |
| _foreach_minimum_.List | ForeachKernels | 0 | 0.76x | 39.89us | 30.41us | pass | tp measured | torch measured |  |
| cummin | IndexKernels | 0 | 0.77x | 58.19us | 44.59us | pass | tp measured | torch measured |  |
| _adaptive_avg_pool2d | ConvPoolKernels | 0 | 0.78x | 40.52us | 31.45us | pass | tp measured | torch measured |  |
| _foreach_maximum_.List | ForeachKernels | 0 | 0.78x | 39.63us | 31.10us | pass | tp measured | torch measured |  |
| _foreach_clamp_min_.List | ForeachKernels | 0 | 0.78x | 39.70us | 31.16us | pass | tp measured | torch measured |  |
| l1_loss | LossKernels | 3 | 0.80x | 23.54us | 18.76us | pass | tp measured | torch measured |  |
| poisson_nll_loss | LossKernels | 3 | 0.80x | 73.25us | 58.42us | pass | tp measured | torch measured |  |
| fake_quantize_per_tensor_affine_cachemask_backward | FakeQuantKernels | 0 | 0.81x | 24.51us | 19.77us | pass | tp measured | torch measured |  |
| fake_quantize_per_channel_affine_cachemask_backward | FakeQuantKernels | 0 | 0.81x | 24.38us | 19.72us | pass | tp measured | torch measured |  |
| _foreach_clamp_min_.Scalar | ForeachKernels | 0 | 0.81x | 23.59us | 19.08us | pass | tp measured | torch measured |  |
| masked_scatter | LogicalKernels | 0 | 0.81x | 42.48us | 34.45us | pass | tp measured | torch measured |  |
| std_mean | ReduceKernels | 0 | 0.81x | 27.59us | 22.41us | pass | tp measured | torch measured |  |
| _foreach_pow_.List | ForeachKernels | 0 | 0.81x | 38.16us | 31.02us | pass | tp measured | torch measured |  |
| _adaptive_avg_pool2d_backward | ConvPoolKernels | 0 | 0.82x | 39.87us | 32.86us | pass | tp measured | torch measured |  |
| upsample_bilinear2d | ConvPoolKernels | 0 | 0.83x | 40.60us | 33.71us | pass | tp measured | torch measured |  |
| upsample_nearest2d | ConvPoolKernels | 0 | 0.83x | 32.34us | 26.85us | pass | tp measured | torch measured |  |
| lcm | IndexKernels | 1 | 0.84x | 122.86us | 102.97us | pass | tp measured | torch measured |  |
| adaptive_avg_pool3d | ConvPoolKernels | 0 | 0.84x | 32.63us | 27.39us | pass | tp measured | torch measured |  |
| upsample_nearest2d_backward | ConvPoolKernels | 0 | 0.84x | 32.08us | 27.01us | pass | tp measured | torch measured |  |
| trapezoid | MiscKernels | 0 | 0.84x | 81.61us | 68.82us | pass | tp measured | torch measured |  |
| scatter.value | IndexKernels | 0 | 0.85x | 77.45us | 65.56us | pass | tp measured | torch measured |  |
| scatter_reduce_.two | IndexKernels | 0 | 0.85x | 153.77us | 131.15us | pass | tp measured | torch measured |  |
| _foreach_lerp_.List | ForeachKernels | 0 | 0.85x | 40.08us | 34.20us | pass | tp measured | torch measured |  |
| roll | ShapeKernels | 0 | 0.85x | 40.99us | 35.00us | pass | tp measured | torch measured |  |
| _cummin_helper | IndexKernels | 0 | 0.86x | 51.02us | 43.94us | pass | tp measured | torch measured |  |
| cumulative_trapezoid | MiscKernels | 0 | 0.86x | 78.97us | 68.10us | pass | tp measured | torch measured |  |
| aminmax | ReduceKernels | 0 | 0.86x | 25.88us | 22.33us | pass | tp measured | torch measured |  |
| div.Tensor_mode | BinaryKernels | 0 | 0.86x | 23.82us | 20.59us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact2d | ConvPoolKernels | 0 | 0.87x | 33.29us | 28.84us | pass | tp measured | torch measured |  |
| _foreach_addcmul.Scalar | ForeachKernels | 0 | 0.87x | 39.98us | 34.72us | pass | tp measured | torch measured |  |
| _adaptive_avg_pool3d | ConvPoolKernels | 0 | 0.87x | 31.53us | 27.38us | pass | tp measured | torch measured |  |
| masked_fill | LogicalKernels | 0 | 0.87x | 41.84us | 36.38us | pass | tp measured | torch measured |  |
| pdist | ReduceKernels | 0 | 0.87x | 47.80us | 41.61us | pass | tp measured | torch measured |  |
| count_nonzero | SelectKernels | 0 | 0.87x | 32.05us | 27.96us | pass | tp measured | torch measured |  |
| scatter_.value | IndexKernels | 0 | 0.87x | 62.25us | 54.33us | pass | tp measured | torch measured |  |
| masked_fill.Scalar | LogicalKernels | 0 | 0.87x | 41.97us | 36.63us | pass | tp measured | torch measured |  |
| _foreach_add_.ScalarList | ForeachKernels | 0 | 0.87x | 36.28us | 31.71us | pass | tp measured | torch measured |  |
| _foreach_addcdiv.Scalar | ForeachKernels | 0 | 0.88x | 39.70us | 34.75us | pass | tp measured | torch measured |  |
| _foreach_minimum_.Scalar | ForeachKernels | 0 | 0.88x | 23.91us | 21.07us | pass | tp measured | torch measured |  |
| scaled_dot_product_attention | FusionKernels | 3 | 0.88x | 255.51us | 225.77us | pass | tp measured | torch measured |  |
| embedding_renorm_ | NormalizationKernels | 0 | 0.88x | 86.70us | 76.62us | pass | tp measured | torch measured |  |
| embedding_dense_backward | ConvPoolKernels | 5 | 0.88x | 23.38us | 20.67us | pass | tp measured | torch measured |  |
| adaptive_max_pool3d | ConvPoolKernels | 0 | 0.89x | 27.02us | 23.97us | pass | tp measured | torch measured |  |
| divide.Tensor_mode | BinaryKernels | 0 | 0.89x | 23.78us | 21.10us | pass | tp measured | torch measured |  |
| _foreach_sub_.ScalarList | ForeachKernels | 0 | 0.89x | 35.31us | 31.44us | pass | tp measured | torch measured |  |
| _foreach_add_.List | ForeachKernels | 0 | 0.89x | 26.59us | 23.70us | pass | tp measured | torch measured |  |
| bitwise_left_shift.Scalar_Tensor | BinaryKernels | 0 | 0.89x | 98.83us | 88.14us | pass | tp measured | torch measured |  |
| rsub.Scalar | BinaryKernels | 0 | 0.89x | 21.16us | 18.87us | pass | tp measured | torch measured |  |
| div.Scalar_mode | BinaryKernels | 0 | 0.89x | 23.81us | 21.24us | pass | tp measured | torch measured |  |
| _foreach_clamp_max_.Scalar | ForeachKernels | 0 | 0.89x | 24.17us | 21.62us | pass | tp measured | torch measured |  |
| _foreach_sub_.List | ForeachKernels | 0 | 0.90x | 26.57us | 23.80us | pass | tp measured | torch measured |  |
| _foreach_max | ForeachKernels | 0 | 0.90x | 41.22us | 37.08us | pass | tp measured | torch measured |  |
| channel_shuffle | ShapeKernels | 3 | 0.91x | 17.49us | 15.84us | pass | tp measured | torch measured |  |
| where.Scalar | LogicalKernels | 0 | 0.91x | 42.00us | 38.25us | pass | tp measured | torch measured |  |
| divide.Scalar_mode | BinaryKernels | 0 | 0.92x | 23.33us | 21.38us | pass | tp measured | torch measured |  |
| _foreach_addcmul_.Scalar | ForeachKernels | 0 | 0.92x | 26.97us | 24.78us | pass | tp measured | torch measured |  |
| clone | CopyKernels | 0 | 0.92x | 31.54us | 29.07us | pass | tp measured | torch measured |  |
| all | LogicalKernels | 0 | 0.93x | 18.16us | 16.83us | pass | tp measured | torch measured |  |
| scatter_reduce | IndexKernels | 0 | 0.93x | 151.23us | 140.23us | pass | tp measured | torch measured |  |
| scatter_reduce.two | IndexKernels | 0 | 0.93x | 151.17us | 140.64us | pass | tp measured | torch measured |  |
| bitwise_right_shift.Scalar_Tensor | BinaryKernels | 0 | 0.93x | 98.32us | 91.55us | pass | tp measured | torch measured |  |
| _foreach_add.ScalarList | ForeachKernels | 0 | 0.93x | 43.00us | 40.09us | pass | tp measured | torch measured |  |
| _foreach_addcdiv_.Scalar | ForeachKernels | 0 | 0.93x | 26.57us | 24.78us | pass | tp measured | torch measured |  |
| rrelu_with_noise_ | ActivationKernels | 0 | 0.93x | 35.71us | 33.31us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact3d | ConvPoolKernels | 0 | 0.93x | 24.34us | 22.76us | pass | tp measured | torch measured |  |
| hypot | BinaryKernels | 0 | 0.94x | 113.48us | 106.12us | pass | tp measured | torch measured |  |
| _foreach_sub.ScalarList | ForeachKernels | 0 | 0.94x | 43.27us | 40.88us | pass | tp measured | torch measured |  |
| conv3d | ConvPoolKernels | 0 | 0.95x | 41.47us | 39.22us | pass | tp measured | torch measured |  |
| any | LogicalKernels | 0 | 0.95x | 17.86us | 16.97us | pass | tp measured | torch measured |  |
| all.dim | LogicalKernels | 0 | 0.95x | 18.65us | 17.73us | pass | tp measured | torch measured |  |
| _foreach_add.List | ForeachKernels | 0 | 0.95x | 34.26us | 32.61us | pass | tp measured | torch measured |  |
| _adaptive_avg_pool3d_backward | ConvPoolKernels | 0 | 0.95x | 31.36us | 29.88us | pass | tp measured | torch measured |  |
| hardsigmoid_ | ActivationKernels | 0 | 0.95x | 8.04us | 7.66us | pass | tp measured | torch measured |  |
| trace | ShapeKernels | 0 | 0.95x | 16.36us | 15.59us | pass | tp measured | torch measured |  |
| any.dim | LogicalKernels | 0 | 0.96x | 18.80us | 17.96us | pass | tp measured | torch measured |  |
| _foreach_pow_.Scalar | ForeachKernels | 0 | 0.96x | 17.43us | 16.72us | pass | tp measured | torch measured |  |
| _foreach_pow.ScalarList | ForeachKernels | 0 | 0.96x | 42.07us | 40.49us | pass | tp measured | torch measured |  |
| kthvalue | SelectKernels | 0 | 0.96x | 29.69us | 28.60us | pass | tp measured | torch measured |  |
| embedding_backward | ConvPoolKernels | 5 | 0.96x | 21.33us | 20.56us | pass | tp measured | torch measured |  |
| _foreach_sub.List | ForeachKernels | 0 | 0.97x | 33.19us | 32.16us | pass | tp measured | torch measured |  |
| pairwise_distance | ReduceKernels | 0 | 0.97x | 37.06us | 36.09us | pass | tp measured | torch measured |  |
| diff | ShapeKernels | 0 | 0.98x | 88.81us | 87.13us | pass | tp measured | torch measured |  |
| tanh_ | UnaryKernels | 0 | 0.98x | 8.56us | 8.42us | pass | tp measured | torch measured |  |
| cumprod_ | IndexKernels | 0 | 0.98x | 27.57us | 27.14us | pass | tp measured | torch measured |  |
| logical_and_ | LogicalKernels | 0 | 0.99x | 9.01us | 8.88us | pass | tp measured | torch measured |  |
| hardtanh_backward | ActivationKernels | 0 | 0.99x | 30.26us | 29.98us | pass | tp measured | torch measured |  |
| upsample_trilinear3d_backward | ConvPoolKernels | 0 | 0.99x | 89.50us | 89.06us | pass | tp measured | torch measured |  |
| logsumexp | ReduceKernels | 0 | 1.00x | 46.75us | 46.59us | pass | tp measured | torch measured |  |
| _assert_async | MiscKernels | 0 | 1.00x | 29.71us | 29.62us | pass | tp measured | torch measured |  |
| round_ | UnaryKernels | 0 | 1.00x | 8.67us | 8.65us | pass | tp measured | torch measured |  |
| var.dim | ReduceKernels | 0 | 1.00x | 25.50us | 25.44us | pass | tp measured | torch measured |  |
| nanmedian | SelectKernels | 0 | 1.00x | 49.76us | 49.70us | pass | tp measured | torch measured |  |
| _aminmax.dim | ReduceKernels | 0 | 1.00x | 22.71us | 22.70us | pass | tp measured | torch measured |  |
| var_mean | ReduceKernels | 0 | 1.00x | 27.39us | 27.39us | pass | tp measured | torch measured |  |
| avg_pool3d | ConvPoolKernels | 0 | 1.00x | 38.06us | 38.23us | pass | tp measured | torch measured |  |
| scatter_.src | IndexKernels | 0 | 1.00x | 47.18us | 47.41us | pass | tp measured | torch measured |  |
| upsample_nearest3d_backward | ConvPoolKernels | 0 | 1.01x | 225.74us | 227.15us | pass | tp measured | torch measured |  |
| median.dim | SelectKernels | 0 | 1.01x | 84.10us | 84.71us | pass | tp measured | torch measured |  |
| upsample_bicubic2d | ConvPoolKernels | 0 | 1.01x | 31.50us | 31.77us | pass | tp measured | torch measured |  |
| nanmedian.dim | SelectKernels | 0 | 1.01x | 63.59us | 64.17us | pass | tp measured | torch measured |  |
| bitwise_not_ | LogicalKernels | 0 | 1.01x | 23.64us | 23.88us | pass | tp measured | torch measured |  |
| lcm_ | IndexKernels | 1 | 1.01x | 95.32us | 96.43us | pass | tp measured | torch measured |  |
| median | SelectKernels | 0 | 1.01x | 35.73us | 36.16us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact3d_backward | ConvPoolKernels | 0 | 1.01x | 225.60us | 228.55us | pass | tp measured | torch measured |  |
| std.dim | ReduceKernels | 0 | 1.01x | 25.16us | 25.50us | pass | tp measured | torch measured |  |
| scatter.src | IndexKernels | 0 | 1.01x | 58.31us | 59.10us | pass | tp measured | torch measured |  |
| slogdet | MatmulKernels | 3 | 1.01x | 32.97us | 33.42us | pass | tp measured | torch measured |  |
| where.ScalarOther | LogicalKernels | 0 | 1.01x | 30.01us | 30.44us | pass | tp measured | torch measured |  |
| glu_backward | ActivationKernels | 0 | 1.02x | 46.18us | 46.90us | pass | tp measured | torch measured |  |
| hypot_ | BinaryKernels | 0 | 1.02x | 96.53us | 98.17us | pass | tp measured | torch measured |  |
| sinc | UnaryKernels | 0 | 1.02x | 52.64us | 53.59us | pass | tp measured | torch measured |  |
| sinc_ | UnaryKernels | 0 | 1.02x | 52.85us | 53.86us | pass | tp measured | torch measured |  |
| where.ScalarSelf | LogicalKernels | 0 | 1.02x | 29.43us | 30.00us | pass | tp measured | torch measured |  |
| _cummax_helper | IndexKernels | 0 | 1.02x | 29.75us | 30.34us | pass | tp measured | torch measured |  |
| bucketize.Tensor | IndexKernels | 4 | 1.02x | 32.46us | 33.17us | pass | tp measured | torch measured |  |
| gather | IndexKernels | 0 | 1.02x | 16.94us | 17.31us | pass | tp measured | torch measured |  |
| min.dim | ReduceKernels | 0 | 1.02x | 22.09us | 22.58us | pass | tp measured | torch measured |  |
| frac_ | UnaryKernels | 0 | 1.02x | 13.96us | 14.28us | pass | tp measured | torch measured |  |
| relu6_ | ActivationKernels | 0 | 1.02x | 9.41us | 9.64us | pass | tp measured | torch measured |  |
| _foreach_addcmul_.ScalarList | ForeachKernels | 0 | 1.03x | 30.71us | 31.49us | pass | tp measured | torch measured |  |
| bitwise_right_shift.Tensor_Scalar | BinaryKernels | 0 | 1.03x | 89.95us | 92.38us | pass | tp measured | torch measured |  |
| fill_diagonal_ | ShapeKernels | 0 | 1.03x | 25.44us | 26.16us | pass | tp measured | torch measured |  |
| scatter_add_ | IndexKernels | 0 | 1.03x | 46.86us | 48.38us | pass | tp measured | torch measured |  |
| max_pool3d | ConvPoolKernels | 0 | 1.03x | 26.60us | 27.48us | pass | tp measured | torch measured |  |
| inverse | MatmulKernels | 3 | 1.03x | 32.55us | 33.68us | pass | tp measured | torch measured |  |
| dist | ReduceKernels | 0 | 1.04x | 26.59us | 27.56us | pass | tp measured | torch measured |  |
| max.dim | ReduceKernels | 0 | 1.04x | 21.92us | 22.75us | pass | tp measured | torch measured |  |
| remainder_.Scalar | BinaryKernels | 0 | 1.04x | 13.62us | 14.17us | pass | tp measured | torch measured |  |
| conv1d | ConvPoolKernels | 0 | 1.04x | 27.15us | 28.27us | pass | tp measured | torch measured |  |
| diag_embed | ShapeKernels | 0 | 1.04x | 43.71us | 45.52us | pass | tp measured | torch measured |  |
| multilabel_margin_loss_forward | LossKernels | 4 | 1.04x | 26.98us | 28.18us | pass | tp measured | torch measured |  |
| selu_ | ActivationKernels | 0 | 1.05x | 8.62us | 9.06us | pass | tp measured | torch measured |  |
| upsample_trilinear3d | ConvPoolKernels | 0 | 1.05x | 46.49us | 48.91us | pass | tp measured | torch measured |  |
| _foreach_clamp_max.ScalarList | ForeachKernels | 0 | 1.05x | 37.21us | 39.20us | pass | tp measured | torch measured |  |
| clamp_min_.Tensor | BinaryKernels | 0 | 1.05x | 9.73us | 10.26us | pass | tp measured | torch measured |  |
| addr | BinaryKernels | 0 | 1.05x | 18.98us | 20.02us | pass | tp measured | torch measured |  |
| _foreach_addcdiv_.ScalarList | ForeachKernels | 0 | 1.05x | 30.86us | 32.55us | pass | tp measured | torch measured |  |
| logical_and | LogicalKernels | 0 | 1.06x | 15.26us | 16.10us | pass | tp measured | torch measured |  |
| __rshift__.Tensor | BinaryKernels | 0 | 1.06x | 28.00us | 29.61us | pass | tp measured | torch measured |  |
| add_.Tensor | BinaryKernels | 0 | 1.06x | 10.72us | 11.35us | pass | tp measured | torch measured |  |
| sub_.Tensor | BinaryKernels | 0 | 1.06x | 10.55us | 11.20us | pass | tp measured | torch measured |  |
| upsample_bicubic2d_backward | ConvPoolKernels | 0 | 1.06x | 24.89us | 26.46us | pass | tp measured | torch measured |  |
| true_divide_.Scalar | BinaryKernels | 0 | 1.06x | 10.04us | 10.68us | pass | tp measured | torch measured |  |
| _foreach_pow_.ScalarList | ForeachKernels | 0 | 1.07x | 28.98us | 30.87us | pass | tp measured | torch measured |  |
| _aminmax | ReduceKernels | 0 | 1.07x | 19.73us | 21.03us | pass | tp measured | torch measured |  |
| unique_dim | SelectKernels | 0 | 1.07x | 158.05us | 169.42us | pass | tp measured | torch measured |  |
| logical_xor | LogicalKernels | 0 | 1.07x | 15.10us | 16.19us | pass | tp measured | torch measured |  |
| _foreach_clamp_min.ScalarList | ForeachKernels | 0 | 1.07x | 36.70us | 39.43us | pass | tp measured | torch measured |  |
| _foreach_minimum.ScalarList | ForeachKernels | 0 | 1.08x | 37.01us | 39.79us | pass | tp measured | torch measured |  |
| _unique2 | SelectKernels | 0 | 1.08x | 155.57us | 167.72us | pass | tp measured | torch measured |  |
| clamp_max_.Tensor | BinaryKernels | 0 | 1.08x | 9.62us | 10.40us | pass | tp measured | torch measured |  |
| logical_or | LogicalKernels | 0 | 1.08x | 15.28us | 16.56us | pass | tp measured | torch measured |  |
| upsample_bilinear2d_backward | ConvPoolKernels | 0 | 1.09x | 40.19us | 43.66us | pass | tp measured | torch measured |  |
| _foreach_addcdiv.ScalarList | ForeachKernels | 0 | 1.09x | 41.05us | 44.76us | pass | tp measured | torch measured |  |
| mul_.Tensor | BinaryKernels | 0 | 1.09x | 10.43us | 11.39us | pass | tp measured | torch measured |  |
| celu_ | ActivationKernels | 0 | 1.09x | 7.98us | 8.73us | pass | tp measured | torch measured |  |
| _choose_qparams_per_tensor | QuantizerKernels | 0 | 1.09x | 114.91us | 125.69us | pass | tp measured | torch measured |  |
| _unique | SelectKernels | 0 | 1.10x | 149.21us | 163.50us | pass | tp measured | torch measured |  |
| divide_.Scalar | BinaryKernels | 0 | 1.10x | 10.44us | 11.48us | pass | tp measured | torch measured |  |
| frac | UnaryKernels | 0 | 1.10x | 16.11us | 17.74us | pass | tp measured | torch measured |  |
| max | ReduceKernels | 0 | 1.10x | 15.10us | 16.63us | pass | tp measured | torch measured |  |
| convolution | ConvPoolKernels | 0 | 1.10x | 27.84us | 30.72us | pass | tp measured | torch measured |  |
| exp2_ | UnaryKernels | 0 | 1.10x | 8.31us | 9.18us | pass | tp measured | torch measured |  |
| cumsum | IndexKernels | 0 | 1.11x | 17.33us | 19.18us | pass | tp measured | torch measured |  |
| sum | ReduceKernels | 0 | 1.11x | 17.47us | 19.36us | pass | tp measured | torch measured |  |
| div_.Tensor | BinaryKernels | 0 | 1.11x | 11.05us | 12.26us | pass | tp measured | torch measured |  |
| _foreach_add_.Scalar | ForeachKernels | 0 | 1.12x | 17.49us | 19.56us | pass | tp measured | torch measured |  |
| _foreach_maximum.ScalarList | ForeachKernels | 0 | 1.12x | 36.46us | 40.90us | pass | tp measured | torch measured |  |
| div_.Scalar | BinaryKernels | 0 | 1.12x | 10.40us | 11.67us | pass | tp measured | torch measured |  |
| conv2d | ConvPoolKernels | 0 | 1.12x | 27.12us | 30.46us | pass | tp measured | torch measured |  |
| norm | ReduceKernels | 0 | 1.12x | 16.80us | 18.89us | pass | tp measured | torch measured |  |
| dot | MatmulKernels | 4 | 1.13x | 16.20us | 18.24us | pass | tp measured | torch measured |  |
| addr_ | BinaryKernels | 0 | 1.13x | 13.65us | 15.39us | pass | tp measured | torch measured |  |
| copysign.Tensor | BinaryKernels | 0 | 1.13x | 94.68us | 106.87us | pass | tp measured | torch measured |  |
| logical_xor_ | LogicalKernels | 0 | 1.13x | 9.53us | 10.78us | pass | tp measured | torch measured |  |
| where.self | LogicalKernels | 0 | 1.13x | 16.25us | 18.41us | pass | tp measured | torch measured |  |
| _foreach_pow.ScalarAndTensor | ForeachKernels | 0 | 1.14x | 33.83us | 38.46us | pass | tp measured | torch measured |  |
| remainder.Scalar | BinaryKernels | 0 | 1.14x | 18.09us | 20.59us | pass | tp measured | torch measured |  |
| sigmoid_backward | UnaryKernels | 0 | 1.15x | 14.93us | 17.13us | pass | tp measured | torch measured |  |
| clamp_max_ | BinaryKernels | 0 | 1.15x | 9.55us | 11.00us | pass | tp measured | torch measured |  |
| min | ReduceKernels | 0 | 1.15x | 15.12us | 17.43us | pass | tp measured | torch measured |  |
| lerp_.Tensor | BinaryKernels | 3 | 1.15x | 10.82us | 12.47us | pass | tp measured | torch measured |  |
| clamp.Tensor | BinaryKernels | 0 | 1.16x | 16.05us | 18.54us | pass | tp measured | torch measured |  |
| tanh_backward | UnaryKernels | 0 | 1.16x | 14.77us | 17.08us | pass | tp measured | torch measured |  |
| bitwise_not | LogicalKernels | 0 | 1.16x | 24.20us | 28.04us | pass | tp measured | torch measured |  |
| vdot | MatmulKernels | 4 | 1.16x | 16.03us | 18.60us | pass | tp measured | torch measured |  |
| _foreach_sub_.Scalar | ForeachKernels | 0 | 1.16x | 17.04us | 19.80us | pass | tp measured | torch measured |  |
| fmod_.Tensor | BinaryKernels | 0 | 1.16x | 10.19us | 11.84us | pass | tp measured | torch measured |  |
| clamp_.Tensor | BinaryKernels | 0 | 1.16x | 11.18us | 13.01us | pass | tp measured | torch measured |  |
| __lshift__.Tensor | BinaryKernels | 0 | 1.16x | 24.94us | 29.02us | pass | tp measured | torch measured |  |
| threshold_backward | UnaryKernels | 0 | 1.16x | 15.17us | 17.66us | pass | tp measured | torch measured |  |
| sin_ | UnaryKernels | 0 | 1.17x | 8.67us | 10.10us | pass | tp measured | torch measured |  |
| fmod.Tensor | BinaryKernels | 0 | 1.17x | 15.38us | 17.98us | pass | tp measured | torch measured |  |
| div.Tensor | BinaryKernels | 0 | 1.17x | 15.70us | 18.39us | pass | tp measured | torch measured |  |
| mul_.Scalar | BinaryKernels | 0 | 1.18x | 9.99us | 11.74us | pass | tp measured | torch measured |  |
| fill_.Scalar | CopyKernels | 0 | 1.18x | 11.11us | 13.06us | pass | tp measured | torch measured |  |
| sinh_ | UnaryKernels | 0 | 1.18x | 7.97us | 9.37us | pass | tp measured | torch measured |  |
| sub.Tensor | BinaryKernels | 0 | 1.18x | 16.36us | 19.27us | pass | tp measured | torch measured |  |
| clamp_max.Tensor | BinaryKernels | 0 | 1.18x | 15.42us | 18.16us | pass | tp measured | torch measured |  |
| hardtanh_ | ActivationKernels | 0 | 1.18x | 9.13us | 10.78us | pass | tp measured | torch measured |  |
| _foreach_addcmul.ScalarList | ForeachKernels | 0 | 1.18x | 38.30us | 45.24us | pass | tp measured | torch measured |  |
| rsub.Tensor | BinaryKernels | 0 | 1.18x | 15.70us | 18.55us | pass | tp measured | torch measured |  |
| nan_to_num | UnaryKernels | 0 | 1.18x | 14.29us | 16.90us | pass | tp measured | torch measured |  |
| take | IndexKernels | 0 | 1.18x | 14.44us | 17.08us | pass | tp measured | torch measured |  |
| bitwise_right_shift_.Tensor_Scalar | BinaryKernels | 0 | 1.19x | 67.14us | 79.59us | pass | tp measured | torch measured |  |
| floor_ | UnaryKernels | 0 | 1.19x | 8.30us | 9.84us | pass | tp measured | torch measured |  |
| xlogy_.Tensor | BinaryKernels | 0 | 1.19x | 9.84us | 11.68us | pass | tp measured | torch measured |  |
| sub.Scalar | BinaryKernels | 0 | 1.19x | 15.81us | 18.80us | pass | tp measured | torch measured |  |
| true_divide_.Tensor | BinaryKernels | 0 | 1.19x | 10.39us | 12.38us | pass | tp measured | torch measured |  |
| cummax | IndexKernels | 0 | 1.19x | 30.11us | 35.88us | pass | tp measured | torch measured |  |
| true_divide.Tensor | BinaryKernels | 0 | 1.19x | 15.40us | 18.35us | pass | tp measured | torch measured |  |
| clamp_min.Tensor | BinaryKernels | 0 | 1.19x | 15.35us | 18.30us | pass | tp measured | torch measured |  |
| native_batch_norm | NormalizationKernels | 0 | 1.19x | 21.66us | 25.87us | pass | tp measured | torch measured |  |
| sub_.Scalar | BinaryKernels | 0 | 1.20x | 10.23us | 12.23us | pass | tp measured | torch measured |  |
| leaky_relu_ | ActivationKernels | 0 | 1.20x | 8.23us | 9.85us | pass | tp measured | torch measured |  |
| ge.Tensor | BinaryKernels | 0 | 1.20x | 14.78us | 17.73us | pass | tp measured | torch measured |  |
| upsample_nearest1d_backward | ConvPoolKernels | 0 | 1.20x | 27.49us | 32.98us | pass | tp measured | torch measured |  |
| mul.Tensor | BinaryKernels | 0 | 1.20x | 16.25us | 19.51us | pass | tp measured | torch measured |  |
| xlogy | BinaryKernels | 0 | 1.20x | 15.17us | 18.23us | pass | tp measured | torch measured |  |
| cumprod | IndexKernels | 0 | 1.20x | 26.64us | 32.04us | pass | tp measured | torch measured |  |
| add_.Scalar | BinaryKernels | 0 | 1.20x | 10.30us | 12.39us | pass | tp measured | torch measured |  |
| lerp.Tensor | BinaryKernels | 3 | 1.20x | 15.48us | 18.62us | pass | tp measured | torch measured |  |
| elu_ | ActivationKernels | 0 | 1.20x | 9.09us | 10.94us | pass | tp measured | torch measured |  |
| _prelu_kernel | ActivationKernels | 0 | 1.21x | 15.13us | 18.30us | pass | tp measured | torch measured |  |
| mul.Scalar | BinaryKernels | 0 | 1.21x | 15.51us | 18.77us | pass | tp measured | torch measured |  |
| logaddexp2 | BinaryKernels | 0 | 1.21x | 14.96us | 18.13us | pass | tp measured | torch measured |  |
| le.Tensor | BinaryKernels | 0 | 1.21x | 14.70us | 17.81us | pass | tp measured | torch measured |  |
| atan2 | BinaryKernels | 0 | 1.21x | 15.25us | 18.48us | pass | tp measured | torch measured |  |
| lerp_.Scalar | BinaryKernels | 0 | 1.21x | 10.54us | 12.78us | pass | tp measured | torch measured |  |
| eq.Tensor | BinaryKernels | 0 | 1.21x | 14.60us | 17.72us | pass | tp measured | torch measured |  |
| xlogy.Tensor | BinaryKernels | 0 | 1.21x | 15.09us | 18.32us | pass | tp measured | torch measured |  |
| ne.Tensor | BinaryKernels | 0 | 1.21x | 14.64us | 17.78us | pass | tp measured | torch measured |  |
| addcmul | BinaryKernels | 0 | 1.21x | 15.89us | 19.30us | pass | tp measured | torch measured |  |
| bitwise_or.Scalar | BinaryKernels | 0 | 1.22x | 14.88us | 18.09us | pass | tp measured | torch measured |  |
| tanh | UnaryKernels | 0 | 1.22x | 13.71us | 16.66us | pass | tp measured | torch measured |  |
| xlogy_ | BinaryKernels | 0 | 1.22x | 9.83us | 11.96us | pass | tp measured | torch measured |  |
| lt.Tensor | BinaryKernels | 0 | 1.22x | 14.85us | 18.09us | pass | tp measured | torch measured |  |
| prod | ReduceKernels | 0 | 1.22x | 15.23us | 18.56us | pass | tp measured | torch measured |  |
| mean | ReduceKernels | 0 | 1.22x | 16.47us | 20.07us | pass | tp measured | torch measured |  |
| lerp | BinaryKernels | 0 | 1.22x | 15.30us | 18.65us | pass | tp measured | torch measured |  |
| masked_fill_.Scalar | LogicalKernels | 0 | 1.22x | 10.16us | 12.40us | pass | tp measured | torch measured |  |
| add.Scalar | BinaryKernels | 0 | 1.22x | 15.47us | 18.90us | pass | tp measured | torch measured |  |
| maximum | BinaryKernels | 0 | 1.22x | 15.05us | 18.39us | pass | tp measured | torch measured |  |
| add.Tensor | BinaryKernels | 0 | 1.22x | 15.87us | 19.41us | pass | tp measured | torch measured |  |
| div.Scalar | BinaryKernels | 0 | 1.22x | 15.22us | 18.61us | pass | tp measured | torch measured |  |
| silu_backward | UnaryKernels | 0 | 1.22x | 13.69us | 16.75us | pass | tp measured | torch measured |  |
| bitwise_xor.Scalar | BinaryKernels | 0 | 1.22x | 14.80us | 18.12us | pass | tp measured | torch measured |  |
| subtract.Tensor | BinaryKernels | 0 | 1.22x | 15.86us | 19.42us | pass | tp measured | torch measured |  |
| arctan_ | UnaryKernels | 0 | 1.23x | 8.77us | 10.75us | pass | tp measured | torch measured |  |
| bitwise_and.Tensor | BinaryKernels | 0 | 1.23x | 14.68us | 18.01us | pass | tp measured | torch measured |  |
| square | UnaryKernels | 0 | 1.23x | 15.05us | 18.49us | pass | tp measured | torch measured |  |
| nonzero | SelectKernels | 0 | 1.23x | 92.72us | 114.01us | pass | tp measured | torch measured |  |
| gt.Tensor | BinaryKernels | 0 | 1.23x | 14.77us | 18.17us | pass | tp measured | torch measured |  |
| xlogy_.Scalar_Other | BinaryKernels | 0 | 1.23x | 8.79us | 10.81us | pass | tp measured | torch measured |  |
| bitwise_xor.Tensor | BinaryKernels | 0 | 1.23x | 14.70us | 18.09us | pass | tp measured | torch measured |  |
| atan2_ | BinaryKernels | 0 | 1.23x | 9.76us | 12.01us | pass | tp measured | torch measured |  |
| floor_divide | BinaryKernels | 0 | 1.23x | 14.85us | 18.28us | pass | tp measured | torch measured |  |
| remainder_.Tensor | BinaryKernels | 0 | 1.23x | 10.06us | 12.40us | pass | tp measured | torch measured |  |
| addcdiv | BinaryKernels | 0 | 1.23x | 15.82us | 19.49us | pass | tp measured | torch measured |  |
| minimum | BinaryKernels | 0 | 1.23x | 15.23us | 18.81us | pass | tp measured | torch measured |  |
| clamp_max | BinaryKernels | 0 | 1.24x | 15.16us | 18.72us | pass | tp measured | torch measured |  |
| logical_not_ | LogicalKernels | 0 | 1.24x | 7.55us | 9.33us | pass | tp measured | torch measured |  |
| le.Scalar | BinaryKernels | 0 | 1.24x | 14.69us | 18.15us | pass | tp measured | torch measured |  |
| true_divide.Scalar | BinaryKernels | 0 | 1.24x | 15.10us | 18.66us | pass | tp measured | torch measured |  |
| relu6 | ActivationKernels | 0 | 1.24x | 14.26us | 17.65us | pass | tp measured | torch measured |  |
| scatter_add | IndexKernels | 0 | 1.24x | 59.28us | 73.39us | pass | tp measured | torch measured |  |
| clamp_min | BinaryKernels | 0 | 1.24x | 15.08us | 18.67us | pass | tp measured | torch measured |  |
| bitwise_or.Tensor | BinaryKernels | 0 | 1.24x | 14.68us | 18.17us | pass | tp measured | torch measured |  |
| pow.Tensor_Tensor | BinaryKernels | 0 | 1.24x | 15.19us | 18.82us | pass | tp measured | torch measured |  |
| divide.Tensor | BinaryKernels | 0 | 1.24x | 15.60us | 19.33us | pass | tp measured | torch measured |  |
| logaddexp | BinaryKernels | 0 | 1.24x | 15.02us | 18.62us | pass | tp measured | torch measured |  |
| atanh_ | UnaryKernels | 0 | 1.24x | 7.38us | 9.16us | pass | tp measured | torch measured |  |
| divide_.Tensor | BinaryKernels | 0 | 1.24x | 10.93us | 13.58us | pass | tp measured | torch measured |  |
| ne.Scalar | BinaryKernels | 0 | 1.24x | 14.76us | 18.34us | pass | tp measured | torch measured |  |
| eq.Scalar | BinaryKernels | 0 | 1.24x | 14.61us | 18.18us | pass | tp measured | torch measured |  |
| hardsigmoid_backward | ActivationKernels | 0 | 1.25x | 14.75us | 18.40us | pass | tp measured | torch measured |  |
| mish_ | ActivationKernels | 0 | 1.25x | 8.52us | 10.64us | pass | tp measured | torch measured |  |
| trunc_ | UnaryKernels | 0 | 1.25x | 8.63us | 10.78us | pass | tp measured | torch measured |  |
| _foreach_pow.Scalar | ForeachKernels | 0 | 1.25x | 22.79us | 28.50us | pass | tp measured | torch measured |  |
| clamp_min_ | BinaryKernels | 0 | 1.25x | 9.71us | 12.15us | pass | tp measured | torch measured |  |
| ge.Scalar | BinaryKernels | 0 | 1.25x | 14.62us | 18.29us | pass | tp measured | torch measured |  |
| masked_select | SelectKernels | 0 | 1.25x | 81.96us | 102.56us | pass | tp measured | torch measured |  |
| sin | UnaryKernels | 0 | 1.25x | 13.95us | 17.46us | pass | tp measured | torch measured |  |
| addcmul_ | BinaryKernels | 0 | 1.25x | 11.11us | 13.92us | pass | tp measured | torch measured |  |
| subtract_.Scalar | BinaryKernels | 0 | 1.25x | 10.81us | 13.56us | pass | tp measured | torch measured |  |
| hardshrink_backward | ActivationKernels | 0 | 1.26x | 15.08us | 18.93us | pass | tp measured | torch measured |  |
| subtract_.Tensor | BinaryKernels | 0 | 1.26x | 10.72us | 13.46us | pass | tp measured | torch measured |  |
| divide.Scalar | BinaryKernels | 0 | 1.26x | 15.57us | 19.59us | pass | tp measured | torch measured |  |
| flip | ShapeKernels | 0 | 1.26x | 15.63us | 19.67us | pass | tp measured | torch measured |  |
| negative | UnaryKernels | 0 | 1.26x | 14.04us | 17.68us | pass | tp measured | torch measured |  |
| expm1 | UnaryKernels | 0 | 1.26x | 13.75us | 17.32us | pass | tp measured | torch measured |  |
| frobenius_norm.dim | ReduceKernels | 0 | 1.26x | 16.99us | 21.41us | pass | tp measured | torch measured |  |
| log10_ | UnaryKernels | 0 | 1.26x | 7.50us | 9.46us | pass | tp measured | torch measured |  |
| bitwise_and.Scalar | BinaryKernels | 0 | 1.26x | 14.53us | 18.33us | pass | tp measured | torch measured |  |
| hardtanh | ActivationKernels | 0 | 1.26x | 14.20us | 17.92us | pass | tp measured | torch measured |  |
| pow.Scalar | BinaryKernels | 0 | 1.26x | 14.97us | 18.90us | pass | tp measured | torch measured |  |
| relu | UnaryKernels | 0 | 1.26x | 13.86us | 17.51us | pass | tp measured | torch measured |  |
| remainder.Tensor | BinaryKernels | 0 | 1.26x | 14.97us | 18.91us | pass | tp measured | torch measured |  |
| log_ | UnaryKernels | 0 | 1.26x | 7.85us | 9.92us | pass | tp measured | torch measured |  |
| erf | UnaryKernels | 0 | 1.26x | 13.71us | 17.33us | pass | tp measured | torch measured |  |
| tan_ | UnaryKernels | 0 | 1.27x | 8.13us | 10.29us | pass | tp measured | torch measured |  |
| rot90 | ShapeKernels | 0 | 1.27x | 17.29us | 21.90us | pass | tp measured | torch measured |  |
| pow_.Tensor | BinaryKernels | 0 | 1.27x | 10.00us | 12.67us | pass | tp measured | torch measured |  |
| log | UnaryKernels | 0 | 1.27x | 13.58us | 17.21us | pass | tp measured | torch measured |  |
| multiply_.Tensor | BinaryKernels | 0 | 1.27x | 10.55us | 13.39us | pass | tp measured | torch measured |  |
| gt.Scalar | BinaryKernels | 0 | 1.27x | 14.63us | 18.57us | pass | tp measured | torch measured |  |
| log1p | UnaryKernels | 0 | 1.27x | 13.54us | 17.23us | pass | tp measured | torch measured |  |
| softshrink_backward | ActivationKernels | 0 | 1.27x | 15.02us | 19.15us | pass | tp measured | torch measured |  |
| _foreach_clamp_min.Scalar | ForeachKernels | 0 | 1.27x | 22.93us | 29.22us | pass | tp measured | torch measured |  |
| lt.Scalar | BinaryKernels | 0 | 1.28x | 14.55us | 18.55us | pass | tp measured | torch measured |  |
| erfc | UnaryKernels | 0 | 1.28x | 13.72us | 17.49us | pass | tp measured | torch measured |  |
| sinh | UnaryKernels | 0 | 1.28x | 13.73us | 17.54us | pass | tp measured | torch measured |  |
| asinh | UnaryKernels | 0 | 1.28x | 13.51us | 17.26us | pass | tp measured | torch measured |  |
| multiply.Tensor | BinaryKernels | 0 | 1.28x | 15.47us | 19.76us | pass | tp measured | torch measured |  |
| cosh_ | UnaryKernels | 0 | 1.28x | 7.24us | 9.25us | pass | tp measured | torch measured |  |
| rsqrt_ | UnaryKernels | 0 | 1.28x | 8.05us | 10.30us | pass | tp measured | torch measured |  |
| acosh | UnaryKernels | 0 | 1.28x | 13.50us | 17.28us | pass | tp measured | torch measured |  |
| cosh | UnaryKernels | 0 | 1.28x | 13.51us | 17.33us | pass | tp measured | torch measured |  |
| trunc | UnaryKernels | 0 | 1.28x | 13.60us | 17.45us | pass | tp measured | torch measured |  |
| floor | UnaryKernels | 0 | 1.28x | 13.58us | 17.44us | pass | tp measured | torch measured |  |
| amin | ReduceKernels | 0 | 1.28x | 16.97us | 21.79us | pass | tp measured | torch measured |  |
| subtract.Scalar | BinaryKernels | 0 | 1.28x | 15.63us | 20.07us | pass | tp measured | torch measured |  |
| ceil | UnaryKernels | 0 | 1.29x | 13.47us | 17.33us | pass | tp measured | torch measured |  |
| elu | ActivationKernels | 0 | 1.29x | 14.67us | 18.88us | pass | tp measured | torch measured |  |
| sigmoid | UnaryKernels | 0 | 1.29x | 13.68us | 17.62us | pass | tp measured | torch measured |  |
| logical_not | LogicalKernels | 0 | 1.29x | 13.45us | 17.34us | pass | tp measured | torch measured |  |
| remainder.Scalar_Tensor | BinaryKernels | 0 | 1.29x | 15.99us | 20.61us | pass | tp measured | torch measured |  |
| tan | UnaryKernels | 0 | 1.29x | 13.52us | 17.45us | pass | tp measured | torch measured |  |
| neg | UnaryKernels | 0 | 1.29x | 14.04us | 18.12us | pass | tp measured | torch measured |  |
| log2 | UnaryKernels | 0 | 1.29x | 13.45us | 17.38us | pass | tp measured | torch measured |  |
| exp2 | UnaryKernels | 0 | 1.29x | 13.56us | 17.54us | pass | tp measured | torch measured |  |
| sum.dim_IntList | ReduceKernels | 0 | 1.29x | 17.40us | 22.52us | pass | tp measured | torch measured |  |
| logical_or_ | LogicalKernels | 0 | 1.29x | 9.11us | 11.80us | pass | tp measured | torch measured |  |
| round | UnaryKernels | 0 | 1.29x | 13.41us | 17.37us | pass | tp measured | torch measured |  |
| cos | UnaryKernels | 0 | 1.30x | 13.53us | 17.54us | pass | tp measured | torch measured |  |
| amax | ReduceKernels | 0 | 1.30x | 16.66us | 21.62us | pass | tp measured | torch measured |  |
| argmin | IndexKernels | 0 | 1.30x | 14.37us | 18.65us | pass | tp measured | torch measured |  |
| triu_ | ShapeKernels | 0 | 1.30x | 8.95us | 11.64us | pass | tp measured | torch measured |  |
| nan_to_num_ | UnaryKernels | 0 | 1.30x | 8.43us | 10.98us | pass | tp measured | torch measured |  |
| atan | UnaryKernels | 0 | 1.30x | 13.45us | 17.52us | pass | tp measured | torch measured |  |
| silu_ | UnaryKernels | 0 | 1.30x | 8.48us | 11.06us | pass | tp measured | torch measured |  |
| erfinv | UnaryKernels | 0 | 1.30x | 13.21us | 17.23us | pass | tp measured | torch measured |  |
| cat | IndexKernels | 0 | 1.31x | 16.24us | 21.19us | pass | tp measured | torch measured |  |
| arctanh | UnaryKernels | 0 | 1.31x | 12.71us | 16.59us | pass | tp measured | torch measured |  |
| silu | UnaryKernels | 0 | 1.31x | 13.39us | 17.51us | pass | tp measured | torch measured |  |
| asin | UnaryKernels | 0 | 1.31x | 13.34us | 17.45us | pass | tp measured | torch measured |  |
| multiply.Scalar | BinaryKernels | 0 | 1.31x | 15.38us | 20.16us | pass | tp measured | torch measured |  |
| _foreach_maximum.Scalar | ForeachKernels | 0 | 1.31x | 22.42us | 29.38us | pass | tp measured | torch measured |  |
| erf_ | UnaryKernels | 0 | 1.31x | 7.36us | 9.66us | pass | tp measured | torch measured |  |
| leaky_relu_backward | ActivationKernels | 0 | 1.31x | 15.18us | 19.93us | pass | tp measured | torch measured |  |
| reciprocal_ | UnaryKernels | 0 | 1.31x | 7.51us | 9.87us | pass | tp measured | torch measured |  |
| atanh | UnaryKernels | 0 | 1.32x | 13.28us | 17.46us | pass | tp measured | torch measured |  |
| arcsinh | UnaryKernels | 0 | 1.32x | 12.76us | 16.79us | pass | tp measured | torch measured |  |
| sqrt_ | UnaryKernels | 0 | 1.32x | 7.84us | 10.32us | pass | tp measured | torch measured |  |
| hardshrink | ActivationKernels | 0 | 1.32x | 14.02us | 18.46us | pass | tp measured | torch measured |  |
| _foreach_div_.ScalarList | ForeachKernels | 0 | 1.32x | 22.68us | 29.92us | pass | tp measured | torch measured |  |
| log10 | UnaryKernels | 0 | 1.32x | 13.18us | 17.39us | pass | tp measured | torch measured |  |
| rsqrt | UnaryKernels | 0 | 1.32x | 13.84us | 18.29us | pass | tp measured | torch measured |  |
| log1p_ | UnaryKernels | 0 | 1.32x | 7.36us | 9.73us | pass | tp measured | torch measured |  |
| acos | UnaryKernels | 0 | 1.32x | 13.24us | 17.51us | pass | tp measured | torch measured |  |
| celu | ActivationKernels | 0 | 1.32x | 13.66us | 18.07us | pass | tp measured | torch measured |  |
| not_equal.Tensor | BinaryKernels | 0 | 1.32x | 13.70us | 18.11us | pass | tp measured | torch measured |  |
| erfc_ | UnaryKernels | 0 | 1.32x | 7.50us | 9.91us | pass | tp measured | torch measured |  |
| isfinite | LogicalKernels | 0 | 1.32x | 12.56us | 16.61us | pass | tp measured | torch measured |  |
| exp | UnaryKernels | 0 | 1.32x | 13.86us | 18.34us | pass | tp measured | torch measured |  |
| softshrink | ActivationKernels | 0 | 1.32x | 13.86us | 18.35us | pass | tp measured | torch measured |  |
| less_equal.Tensor | BinaryKernels | 0 | 1.32x | 13.64us | 18.06us | pass | tp measured | torch measured |  |
| embedding | ConvPoolKernels | 0 | 1.32x | 14.53us | 19.24us | pass | tp measured | torch measured |  |
| mean.dim | ReduceKernels | 0 | 1.33x | 17.16us | 22.76us | pass | tp measured | torch measured |  |
| _foreach_add.Scalar | ForeachKernels | 0 | 1.33x | 22.22us | 29.51us | pass | tp measured | torch measured |  |
| greater.Tensor | BinaryKernels | 0 | 1.33x | 13.59us | 18.09us | pass | tp measured | torch measured |  |
| multiply_.Scalar | BinaryKernels | 0 | 1.33x | 10.14us | 13.53us | pass | tp measured | torch measured |  |
| sigmoid_ | UnaryKernels | 0 | 1.33x | 7.62us | 10.17us | pass | tp measured | torch measured |  |
| nansum | ReduceKernels | 0 | 1.34x | 17.02us | 22.73us | pass | tp measured | torch measured |  |
| greater_equal.Tensor | BinaryKernels | 0 | 1.34x | 13.59us | 18.15us | pass | tp measured | torch measured |  |
| erfinv_ | UnaryKernels | 0 | 1.34x | 7.67us | 10.25us | pass | tp measured | torch measured |  |
| relu_ | UnaryKernels | 0 | 1.34x | 8.08us | 10.80us | pass | tp measured | torch measured |  |
| asin_ | UnaryKernels | 0 | 1.34x | 7.42us | 9.92us | pass | tp measured | torch measured |  |
| abs | UnaryKernels | 0 | 1.34x | 13.76us | 18.43us | pass | tp measured | torch measured |  |
| arctan | UnaryKernels | 0 | 1.34x | 12.84us | 17.21us | pass | tp measured | torch measured |  |
| _foreach_sqrt_ | ForeachKernels | 0 | 1.34x | 20.08us | 26.92us | pass | tp measured | torch measured |  |
| less_equal.Scalar | BinaryKernels | 0 | 1.34x | 13.70us | 18.37us | pass | tp measured | torch measured |  |
| threshold | ActivationKernels | 0 | 1.34x | 14.23us | 19.10us | pass | tp measured | torch measured |  |
| reciprocal | UnaryKernels | 0 | 1.34x | 13.03us | 17.48us | pass | tp measured | torch measured |  |
| atan_ | UnaryKernels | 0 | 1.34x | 7.31us | 9.82us | pass | tp measured | torch measured |  |
| not_equal | BinaryKernels | 0 | 1.34x | 13.69us | 18.39us | pass | tp measured | torch measured |  |
| pow.Tensor_Scalar | BinaryKernels | 0 | 1.34x | 14.81us | 19.90us | pass | tp measured | torch measured |  |
| less.Tensor | BinaryKernels | 0 | 1.34x | 13.56us | 18.24us | pass | tp measured | torch measured |  |
| less_equal | BinaryKernels | 0 | 1.34x | 13.58us | 18.26us | pass | tp measured | torch measured |  |
| not_equal.Scalar | BinaryKernels | 0 | 1.35x | 13.72us | 18.46us | pass | tp measured | torch measured |  |
| elu_backward | ActivationKernels | 0 | 1.35x | 15.62us | 21.05us | pass | tp measured | torch measured |  |
| acos_ | UnaryKernels | 0 | 1.35x | 7.36us | 9.92us | pass | tp measured | torch measured |  |
| gelu | UnaryKernels | 0 | 1.35x | 13.68us | 18.46us | pass | tp measured | torch measured |  |
| sgn | UnaryKernels | 0 | 1.35x | 12.86us | 17.38us | pass | tp measured | torch measured |  |
| linalg_norm | ReduceKernels | 0 | 1.35x | 16.69us | 22.57us | pass | tp measured | torch measured |  |
| greater_equal.Scalar | BinaryKernels | 0 | 1.35x | 13.63us | 18.44us | pass | tp measured | torch measured |  |
| expm1_ | UnaryKernels | 0 | 1.35x | 7.19us | 9.74us | pass | tp measured | torch measured |  |
| addcdiv_ | BinaryKernels | 0 | 1.35x | 11.15us | 15.10us | pass | tp measured | torch measured |  |
| tril_ | ShapeKernels | 0 | 1.36x | 8.63us | 11.70us | pass | tp measured | torch measured |  |
| arccosh | UnaryKernels | 0 | 1.36x | 12.53us | 16.98us | pass | tp measured | torch measured |  |
| threshold_ | ActivationKernels | 0 | 1.36x | 9.10us | 12.35us | pass | tp measured | torch measured |  |
| _foreach_sub.Scalar | ForeachKernels | 0 | 1.36x | 21.96us | 29.82us | pass | tp measured | torch measured |  |
| upsample_nearest1d | ConvPoolKernels | 0 | 1.36x | 15.01us | 20.43us | pass | tp measured | torch measured |  |
| linalg_vector_norm | ReduceKernels | 0 | 1.36x | 16.80us | 22.89us | pass | tp measured | torch measured |  |
| hardsigmoid | ActivationKernels | 0 | 1.36x | 13.14us | 17.92us | pass | tp measured | torch measured |  |
| sqrt | UnaryKernels | 0 | 1.36x | 13.50us | 18.41us | pass | tp measured | torch measured |  |
| rrelu_with_noise_backward | ActivationKernels | 0 | 1.36x | 15.42us | 21.04us | pass | tp measured | torch measured |  |
| log2_ | UnaryKernels | 0 | 1.37x | 7.45us | 10.17us | pass | tp measured | torch measured |  |
| tril | ShapeKernels | 0 | 1.37x | 14.40us | 19.69us | pass | tp measured | torch measured |  |
| zero_ | CopyKernels | 0 | 1.37x | 8.31us | 11.37us | pass | tp measured | torch measured |  |
| bitwise_and_.Scalar | BinaryKernels | 0 | 1.37x | 8.53us | 11.69us | pass | tp measured | torch measured |  |
| less.Scalar | BinaryKernels | 0 | 1.37x | 13.52us | 18.52us | pass | tp measured | torch measured |  |
| triu | ShapeKernels | 0 | 1.37x | 14.37us | 19.72us | pass | tp measured | torch measured |  |
| _foreach_div.ScalarList | ForeachKernels | 0 | 1.37x | 28.06us | 38.55us | pass | tp measured | torch measured |  |
| greater.Scalar | BinaryKernels | 0 | 1.38x | 13.36us | 18.40us | pass | tp measured | torch measured |  |
| arctanh_ | UnaryKernels | 0 | 1.38x | 7.28us | 10.02us | pass | tp measured | torch measured |  |
| _foreach_mul_.ScalarList | ForeachKernels | 0 | 1.38x | 21.89us | 30.16us | pass | tp measured | torch measured |  |
| less | BinaryKernels | 0 | 1.38x | 13.40us | 18.47us | pass | tp measured | torch measured |  |
| greater_equal | BinaryKernels | 0 | 1.38x | 13.48us | 18.61us | pass | tp measured | torch measured |  |
| _foreach_clamp_max_.ScalarList | ForeachKernels | 0 | 1.38x | 21.70us | 30.02us | pass | tp measured | torch measured |  |
| argmax | IndexKernels | 0 | 1.38x | 16.67us | 23.08us | pass | tp measured | torch measured |  |
| _foreach_minimum_.ScalarList | ForeachKernels | 0 | 1.38x | 21.59us | 29.89us | pass | tp measured | torch measured |  |
| bucketize.Scalar | IndexKernels | 4 | 1.38x | 32.47us | 44.95us | pass | tp measured | torch measured |  |
| _foreach_clamp_min_.ScalarList | ForeachKernels | 0 | 1.39x | 21.90us | 30.35us | pass | tp measured | torch measured |  |
| isclose | LogicalKernels | 0 | 1.39x | 13.47us | 18.67us | pass | tp measured | torch measured |  |
| leaky_relu | ActivationKernels | 0 | 1.39x | 13.76us | 19.09us | pass | tp measured | torch measured |  |
| hardswish_ | ActivationKernels | 0 | 1.39x | 7.79us | 10.81us | pass | tp measured | torch measured |  |
| selu | ActivationKernels | 0 | 1.39x | 12.82us | 17.80us | pass | tp measured | torch measured |  |
| masked_scatter_ | LogicalKernels | 0 | 1.39x | 10.32us | 14.34us | pass | tp measured | torch measured |  |
| glu | ActivationKernels | 0 | 1.39x | 14.27us | 19.84us | pass | tp measured | torch measured |  |
| xlogy.Scalar_Other | BinaryKernels | 0 | 1.39x | 13.46us | 18.71us | pass | tp measured | torch measured |  |
| _foreach_zero_ | ForeachKernels | 0 | 1.39x | 18.63us | 25.92us | pass | tp measured | torch measured |  |
| xlogy.Scalar_Self | BinaryKernels | 0 | 1.39x | 13.54us | 18.86us | pass | tp measured | torch measured |  |
| vander | ShapeKernels | 4 | 1.39x | 23.65us | 32.95us | pass | tp measured | torch measured |  |
| _foreach_maximum_.ScalarList | ForeachKernels | 0 | 1.39x | 21.62us | 30.13us | pass | tp measured | torch measured |  |
| _foreach_mul.ScalarList | ForeachKernels | 0 | 1.40x | 28.04us | 39.13us | pass | tp measured | torch measured |  |
| hardswish_backward | ActivationKernels | 0 | 1.40x | 14.74us | 20.66us | pass | tp measured | torch measured |  |
| sign | UnaryKernels | 0 | 1.40x | 12.64us | 17.73us | pass | tp measured | torch measured |  |
| hardswish | ActivationKernels | 0 | 1.40x | 12.92us | 18.13us | pass | tp measured | torch measured |  |
| cos_ | UnaryKernels | 0 | 1.40x | 7.46us | 10.47us | pass | tp measured | torch measured |  |
| mish_backward | ActivationKernels | 0 | 1.40x | 13.68us | 19.22us | pass | tp measured | torch measured |  |
| ceil_ | UnaryKernels | 0 | 1.41x | 8.11us | 11.40us | pass | tp measured | torch measured |  |
| asinh_ | UnaryKernels | 0 | 1.41x | 7.05us | 9.91us | pass | tp measured | torch measured |  |
| _foreach_neg_ | ForeachKernels | 0 | 1.41x | 19.86us | 27.93us | pass | tp measured | torch measured |  |
| stack | ShapeKernels | 0 | 1.41x | 15.11us | 21.31us | pass | tp measured | torch measured |  |
| bitwise_xor_.Scalar | BinaryKernels | 0 | 1.41x | 8.36us | 11.80us | pass | tp measured | torch measured |  |
| absolute | UnaryKernels | 0 | 1.41x | 12.49us | 17.66us | pass | tp measured | torch measured |  |
| isposinf | LogicalKernels | 0 | 1.41x | 12.41us | 17.55us | pass | tp measured | torch measured |  |
| arcsin | UnaryKernels | 0 | 1.41x | 12.68us | 17.94us | pass | tp measured | torch measured |  |
| masked_fill_ | LogicalKernels | 0 | 1.41x | 10.12us | 14.32us | pass | tp measured | torch measured |  |
| concat | IndexKernels | 0 | 1.42x | 14.95us | 21.17us | pass | tp measured | torch measured |  |
| _foreach_sqrt | ForeachKernels | 0 | 1.42x | 26.53us | 37.62us | pass | tp measured | torch measured |  |
| greater | BinaryKernels | 0 | 1.42x | 12.97us | 18.42us | pass | tp measured | torch measured |  |
| signbit | UnaryKernels | 0 | 1.42x | 13.22us | 18.78us | pass | tp measured | torch measured |  |
| concatenate | IndexKernels | 0 | 1.42x | 15.06us | 21.43us | pass | tp measured | torch measured |  |
| softplus | ActivationKernels | 0 | 1.42x | 13.43us | 19.13us | pass | tp measured | torch measured |  |
| arcsin_ | UnaryKernels | 0 | 1.42x | 7.25us | 10.33us | pass | tp measured | torch measured |  |
| ones_like | CopyKernels | 0 | 1.43x | 13.96us | 19.95us | pass | tp measured | torch measured |  |
| bitwise_and_.Tensor | BinaryKernels | 0 | 1.43x | 8.70us | 12.45us | pass | tp measured | torch measured |  |
| acosh_ | UnaryKernels | 0 | 1.43x | 7.33us | 10.48us | pass | tp measured | torch measured |  |
| arccos | UnaryKernels | 0 | 1.43x | 12.62us | 18.11us | pass | tp measured | torch measured |  |
| angle | UnaryKernels | 0 | 1.44x | 16.35us | 23.53us | pass | tp measured | torch measured |  |
| deg2rad | UnaryKernels | 0 | 1.44x | 14.81us | 21.38us | pass | tp measured | torch measured |  |
| diag | ShapeKernels | 0 | 1.45x | 14.57us | 21.07us | pass | tp measured | torch measured |  |
| prelu | ActivationKernels | 0 | 1.45x | 14.79us | 21.41us | pass | tp measured | torch measured |  |
| log_softmax | ReduceKernels | 0 | 1.45x | 14.15us | 20.55us | pass | tp measured | torch measured |  |
| log_sigmoid | ActivationKernels | 0 | 1.45x | 13.09us | 19.02us | pass | tp measured | torch measured |  |
| unique_dim_consecutive | SelectKernels | 0 | 1.45x | 146.41us | 212.88us | pass | tp measured | torch measured |  |
| linalg_cross | MatmulKernels | 3 | 1.46x | 15.30us | 22.28us | pass | tp measured | torch measured |  |
| _foreach_copy_ | ForeachKernels | 0 | 1.46x | 20.33us | 29.61us | pass | tp measured | torch measured |  |
| upsample_nearest3d | ConvPoolKernels | 0 | 1.46x | 15.69us | 22.86us | pass | tp measured | torch measured |  |
| square_ | UnaryKernels | 0 | 1.46x | 9.11us | 13.28us | pass | tp measured | torch measured |  |
| exp_ | UnaryKernels | 0 | 1.46x | 7.40us | 10.81us | pass | tp measured | torch measured |  |
| mish | ActivationKernels | 0 | 1.46x | 13.24us | 19.33us | pass | tp measured | torch measured |  |
| _foreach_lerp_.Scalar | ForeachKernels | 0 | 1.47x | 21.98us | 32.25us | pass | tp measured | torch measured |  |
| arctan2_ | BinaryKernels | 0 | 1.47x | 8.81us | 12.93us | pass | tp measured | torch measured |  |
| logit | UnaryKernels | 0 | 1.47x | 16.68us | 24.51us | pass | tp measured | torch measured |  |
| _foreach_neg | ForeachKernels | 0 | 1.47x | 25.54us | 37.54us | pass | tp measured | torch measured |  |
| matmul | MatmulKernels | 0 | 1.48x | 15.82us | 23.41us | pass | tp measured | torch measured |  |
| rad2deg | UnaryKernels | 0 | 1.48x | 14.63us | 21.65us | pass | tp measured | torch measured |  |
| ger | MatmulKernels | 4 | 1.48x | 14.02us | 20.76us | pass | tp measured | torch measured |  |
| _foreach_lerp.Scalar | ForeachKernels | 0 | 1.48x | 28.23us | 41.81us | pass | tp measured | torch measured |  |
| rad2deg_ | UnaryKernels | 0 | 1.48x | 9.94us | 14.74us | pass | tp measured | torch measured |  |
| isneginf | LogicalKernels | 0 | 1.48x | 12.04us | 17.85us | pass | tp measured | torch measured |  |
| softmax | ReduceKernels | 0 | 1.49x | 14.47us | 21.49us | pass | tp measured | torch measured |  |
| im2col | ShapeKernels | 3 | 1.49x | 16.14us | 24.01us | pass | tp measured | torch measured |  |
| softplus_backward | ActivationKernels | 0 | 1.49x | 15.12us | 22.51us | pass | tp measured | torch measured |  |
| bitwise_xor_.Tensor | BinaryKernels | 0 | 1.49x | 8.67us | 12.95us | pass | tp measured | torch measured |  |
| neg_ | UnaryKernels | 0 | 1.49x | 8.31us | 12.42us | pass | tp measured | torch measured |  |
| _foreach_clamp_max.Scalar | ForeachKernels | 0 | 1.50x | 23.38us | 35.16us | pass | tp measured | torch measured |  |
| arcsinh_ | UnaryKernels | 0 | 1.51x | 7.24us | 10.91us | pass | tp measured | torch measured |  |
| full_like | CopyKernels | 0 | 1.51x | 13.75us | 20.80us | pass | tp measured | torch measured |  |
| isinf | LogicalKernels | 0 | 1.51x | 15.30us | 23.17us | pass | tp measured | torch measured |  |
| bitwise_and.Scalar_Tensor | BinaryKernels | 0 | 1.52x | 13.57us | 20.66us | pass | tp measured | torch measured |  |
| zeros_like | CopyKernels | 0 | 1.53x | 13.09us | 20.02us | pass | tp measured | torch measured |  |
| slice_scatter | ShapeKernels | 0 | 1.53x | 34.96us | 53.64us | pass | tp measured | torch measured |  |
| _foreach_minimum.Scalar | ForeachKernels | 0 | 1.54x | 23.04us | 35.43us | pass | tp measured | torch measured |  |
| bitwise_or.Scalar_Tensor | BinaryKernels | 0 | 1.54x | 13.44us | 20.71us | pass | tp measured | torch measured |  |
| constant_pad_nd | ShapeKernels | 0 | 1.54x | 20.61us | 31.82us | pass | tp measured | torch measured |  |
| deg2rad_ | UnaryKernels | 0 | 1.55x | 9.83us | 15.20us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact1d | ConvPoolKernels | 0 | 1.55x | 23.44us | 36.39us | pass | tp measured | torch measured |  |
| bitwise_xor.Scalar_Tensor | BinaryKernels | 0 | 1.56x | 13.40us | 20.93us | pass | tp measured | torch measured |  |
| _log_softmax | ReduceKernels | 0 | 1.56x | 13.14us | 20.56us | pass | tp measured | torch measured |  |
| negative_ | UnaryKernels | 0 | 1.58x | 8.04us | 12.69us | pass | tp measured | torch measured |  |
| arccosh_ | UnaryKernels | 0 | 1.58x | 7.18us | 11.34us | pass | tp measured | torch measured |  |
| floor_divide_.Tensor | BinaryKernels | 0 | 1.58x | 8.84us | 13.98us | pass | tp measured | torch measured |  |
| gelu_ | UnaryKernels | 0 | 1.60x | 8.79us | 14.05us | pass | tp measured | torch measured |  |
| logit_backward | UnaryKernels | 0 | 1.60x | 16.38us | 26.23us | pass | tp measured | torch measured |  |
| _softmax | ReduceKernels | 0 | 1.63x | 12.90us | 21.05us | pass | tp measured | torch measured |  |
| arccos_ | UnaryKernels | 0 | 1.64x | 7.12us | 11.67us | pass | tp measured | torch measured |  |
| pow_.Scalar | BinaryKernels | 0 | 1.65x | 9.61us | 15.85us | pass | tp measured | torch measured |  |
| abs_ | UnaryKernels | 0 | 1.65x | 7.90us | 13.03us | pass | tp measured | torch measured |  |
| addmm | MatmulKernels | 0 | 1.70x | 20.14us | 34.21us | pass | tp measured | torch measured |  |
| sign_ | UnaryKernels | 0 | 1.73x | 7.14us | 12.33us | pass | tp measured | torch measured |  |
| sgn_ | UnaryKernels | 0 | 1.73x | 8.51us | 14.69us | pass | tp measured | torch measured |  |
| absolute_ | UnaryKernels | 0 | 1.77x | 7.45us | 13.20us | pass | tp measured | torch measured |  |
| bitwise_or_.Tensor | BinaryKernels | 0 | 1.80x | 8.61us | 15.50us | pass | tp measured | torch measured |  |
| isreal | MiscKernels | 0 | 1.80x | 11.61us | 20.92us | pass | tp measured | torch measured |  |
| logit_ | UnaryKernels | 0 | 1.85x | 11.39us | 21.02us | pass | tp measured | torch measured |  |
| _foreach_copy | ForeachKernels | 0 | 1.87x | 73.84us | 137.95us | pass | tp measured | torch measured |  |
| diagflat | ShapeKernels | 0 | 1.88x | 16.21us | 30.48us | pass | tp measured | torch measured |  |
| renorm | NormalizationKernels | 0 | 1.92x | 24.55us | 47.25us | pass | tp measured | torch measured |  |
| bitwise_left_shift.Tensor_Scalar | BinaryKernels | 0 | 1.99x | 44.44us | 88.44us | pass | tp measured | torch measured |  |
| fake_quantize_per_tensor_affine_cachemask | FakeQuantKernels | 0 | 2.07x | 44.63us | 92.47us | pass | tp measured | torch measured |  |
| gelu_backward | UnaryKernels | 0 | 2.08x | 14.80us | 30.81us | pass | tp measured | torch measured |  |
| renorm_ | NormalizationKernels | 0 | 2.10x | 20.42us | 42.98us | pass | tp measured | torch measured |  |
| _amp_update_scale_ | AmpKernels | 0 | 2.12x | 11.19us | 23.66us | pass | tp measured | torch measured |  |
| corrcoef | MiscKernels | 0 | 2.13x | 110.60us | 235.24us | pass | tp measured | torch measured |  |
| bitwise_left_shift_.Tensor_Scalar | BinaryKernels | 0 | 2.13x | 36.95us | 78.83us | pass | tp measured | torch measured |  |
| fake_quantize_per_tensor_affine | FakeQuantKernels | 0 | 2.16x | 43.03us | 92.87us | pass | tp measured | torch measured |  |
| is_pinned | ShapeKernels | 0 | 2.24x | 0.95us | 2.12us | pass | tp measured | torch measured |  |
| permute | ShapeKernels | 0 | 2.25x | 2.95us | 6.66us | pass | tp measured | torch measured |  |
| addmm_ | MatmulKernels | 0 | 2.29x | 14.71us | 33.65us | pass | tp measured | torch measured |  |
| mm | MatmulKernels | 0 | 2.31x | 15.49us | 35.81us | pass | tp measured | torch measured |  |
| bitwise_or_.Scalar | BinaryKernels | 0 | 2.32x | 8.37us | 19.38us | pass | tp measured | torch measured |  |
| max_pool2d_with_indices | ConvPoolKernels | 0 | 2.38x | 27.33us | 64.94us | pass | tp measured | torch measured |  |
| rrelu_with_noise | ActivationKernels | 0 | 2.56x | 14.65us | 37.47us | pass | tp measured | torch measured |  |
| diagonal | ShapeKernels | 3 | 2.65x | 2.56us | 6.77us | pass | tp measured | torch measured |  |
| heaviside_ | BinaryKernels | 0 | 2.65x | 36.54us | 96.88us | pass | tp measured | torch measured |  |
| max_pool1d | ConvPoolKernels | 0 | 2.79x | 28.27us | 78.92us | pass | tp measured | torch measured |  |
| empty_like | CopyKernels | 0 | 2.80x | 2.99us | 8.38us | fail: max/diff/=6.24e+26 | tp measured | torch measured |  |
| digamma_ | UnaryKernels | 0 | 2.89x | 27.44us | 79.38us | pass | tp measured | torch measured |  |
| is_signed | ShapeKernels | 0 | 2.91x | 0.60us | 1.75us | pass | tp measured | torch measured |  |
| all.dims | LogicalKernels | 0 | 2.92x | 19.16us | 56.04us | pass | tp measured | torch measured |  |
| fmin | BinaryKernels | 0 | 2.93x | 36.31us | 106.51us | pass | tp measured | torch measured |  |
| is_distributed | ShapeKernels | 0 | 2.94x | 0.60us | 1.77us | pass | tp measured | torch measured |  |
| lgamma_ | UnaryKernels | 0 | 2.96x | 26.72us | 78.98us | pass | tp measured | torch measured |  |
| fmax | BinaryKernels | 0 | 2.96x | 36.15us | 107.08us | pass | tp measured | torch measured |  |
| any.dims | LogicalKernels | 0 | 3.00x | 18.91us | 56.79us | pass | tp measured | torch measured |  |
| linalg_diagonal | ShapeKernels | 3 | 3.22x | 2.67us | 8.60us | pass | tp measured | torch measured |  |
| is_contiguous | ShapeKernels | 0 | 3.22x | 0.55us | 1.77us | pass | tp measured | torch measured |  |
| bitwise_right_shift_.Tensor | BinaryKernels | 0 | 3.37x | 29.19us | 98.31us | pass | tp measured | torch measured |  |
| max_pool2d | ConvPoolKernels | 0 | 3.38x | 18.85us | 63.75us | pass | tp measured | torch measured |  |
| lgamma | UnaryKernels | 0 | 3.41x | 25.74us | 87.66us | pass | tp measured | torch measured |  |
| copy_ | CopyKernels | 0 | 3.44x | 7.09us | 24.39us | pass | tp measured | torch measured |  |
| digamma | UnaryKernels | 0 | 3.46x | 25.26us | 87.41us | pass | tp measured | torch measured |  |
| is_complex | ShapeKernels | 0 | 3.47x | 0.51us | 1.77us | pass | tp measured | torch measured |  |
| bitwise_right_shift.Tensor | BinaryKernels | 0 | 3.68x | 28.79us | 105.89us | pass | tp measured | torch measured |  |
| size | ShapeKernels | 0 | 3.75x | 0.55us | 2.07us | pass | tp measured | torch measured |  |
| is_floating_point | ShapeKernels | 0 | 3.94x | 0.46us | 1.83us | pass | tp measured | torch measured |  |
| bitwise_left_shift_.Tensor | BinaryKernels | 0 | 4.01x | 24.26us | 97.40us | pass | tp measured | torch measured |  |
| dim | ShapeKernels | 0 | 4.04x | 0.40us | 1.62us | pass | tp measured | torch measured |  |
| stride | ShapeKernels | 0 | 4.06x | 0.50us | 2.02us | pass | tp measured | torch measured |  |
| bitwise_left_shift.Tensor | BinaryKernels | 0 | 4.11x | 25.33us | 104.13us | pass | tp measured | torch measured |  |
| numel | ShapeKernels | 0 | 4.15x | 0.41us | 1.69us | pass | tp measured | torch measured |  |
| copysign.Scalar | BinaryKernels | 0 | 6.53x | 14.89us | 97.19us | pass | tp measured | torch measured |  |
| pixel_unshuffle | ShapeKernels | 3 | 6.59x | 5.02us | 33.05us | pass | tp measured | torch measured |  |
| repeat | ShapeKernels | 0 | 6.68x | 2.92us | 19.53us | pass | tp measured | torch measured |  |
| pixel_shuffle | ShapeKernels | 3 | 6.76x | 4.91us | 33.18us | pass | tp measured | torch measured |  |
| heaviside | BinaryKernels | 0 | 7.42x | 14.02us | 104.01us | pass | tp measured | torch measured |  |
| fake_quantize_per_channel_affine_cachemask | FakeQuantKernels | 4 | 7.80x | 18.01us | 140.45us | pass | tp measured | torch measured |  |
| fake_quantize_per_channel_affine | FakeQuantKernels | 4 | 8.65x | 16.27us | 140.78us | pass | tp measured | torch measured |  |
| linalg_slogdet | MatmulKernels | 3 | 13.82x | 32.28us | 446.22us | pass | tp measured | torch measured |  |
| fmod.Scalar | BinaryKernels | 0 | 14.26x | 15.36us | 219.01us | pass | tp measured | torch measured |  |
| floor_divide.Scalar | BinaryKernels | 0 | 14.44x | 14.86us | 214.67us | pass | tp measured | torch measured |  |
| floor_divide_.Scalar | BinaryKernels | 0 | 21.98x | 9.65us | 212.02us | pass | tp measured | torch measured |  |
| fmod_.Scalar | BinaryKernels | 0 | 22.43x | 9.56us | 214.50us | pass | tp measured | torch measured |  |
| dequantize.self | QuantizerKernels | 0 | 86.56x | 0.67us | 58.40us | pass | tp measured | torch measured |  |
| log_sigmoid_backward | ActivationKernels | 0 |  |  | 18.06us |  | tp failed | torch measured | TypeError: log_sigmoid_backward() takes 2 positional arguments but 3 were given |
| tanhshrink | ActivationKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| choose_scale_float8 | AffineQuantKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| dequantize_affine | AffineQuantKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantize_affine | AffineQuantKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _scaled_dot_product_attention_math | AttentionKernels | 3 |  |  | 178.96us |  | tp failed | torch measured | TypeError: where condition must be a boolean tensor |
| _transform_bias_rescale_qkv | AttentionKernels |  |  |  |  |  | bad inputs |  | RuntimeError: Expected D % num_head == 0 to be true, but got false. (Could this error message be improved? If so, please report an enhancement request to PyTorch.) |
| _transform_bias_rescale_qkv | AttentionKernels | 3 |  |  | 27.89us |  |  | torch measured | missing TensorPlay case |
| fused_rope | AttentionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| rotary_embedding | AttentionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| rotary_embedding_backward | AttentionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| scaled_dot_product_attention_backward | AttentionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| __iand__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "bitwise_and_cpu" not implemented for 'Float' |
| __iand__.Tensor | BinaryKernels | 1 |  |  | 13.82us |  | no reference | torch measured | no binding on this side |
| __ilshift__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "lshift_cpu" not implemented for 'Float' |
| __ilshift__.Tensor | BinaryKernels | 1 |  |  | 24.84us |  | no reference | torch measured | no binding on this side |
| __ior__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "bitwise_or_cpu" not implemented for 'Float' |
| __ior__.Tensor | BinaryKernels | 1 |  |  | 17.32us |  | no reference | torch measured | no binding on this side |
| __irshift__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: "rshift_cpu" not implemented for 'Float' |
| __irshift__.Scalar | BinaryKernels | 1 |  |  | 70.63us |  |  | torch measured | missing TensorPlay case |
| __irshift__.Tensor | BinaryKernels | 1 |  |  | 29.01us |  | no reference | torch measured | no binding on this side |
| __ixor__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "bitwise_xor_cpu" not implemented for 'Float' |
| __ixor__.Tensor | BinaryKernels | 1 |  |  | 14.09us |  | no reference | torch measured | no binding on this side |
| __lshift__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "lshift_cpu" not implemented for 'Float' |
| __rshift__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: "rshift_cpu" not implemented for 'Float' |
| __rshift__.Scalar | BinaryKernels | 0 |  |  | 75.86us |  |  | torch measured | missing TensorPlay case |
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
| adaptive_avg_pool3d_backward | ConvPoolKernels | 3 |  |  | 27.02us |  | tp failed | torch measured | TypeError: adaptive_avg_pool3d_backward() got an unexpected keyword argument 'grad_input' |
| adaptive_max_pool1d | ConvPoolKernels | 0 |  |  | 29.79us |  | tp failed | torch measured | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnAdaptiveMaxPool2d workspace query failed: [PID: 9267] 2026-12-10-15:03:29.294.620 AclNN_Parameter_Error(EZ1001): Tens |
| adaptive_max_pool2d | ConvPoolKernels | 0 |  |  | 23.09us |  | tp failed | torch measured | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnAdaptiveMaxPool2d workspace query failed: [PID: 9267] 2026-12-10-15:03:29.289.361 AclNN_Parameter_Error(EZ1001): Tens |
| adaptive_max_pool2d_backward | ConvPoolKernels | 3 |  |  | 17.88us |  | tp failed | torch measured | TypeError: adaptive_max_pool2d_backward() takes 2 positional arguments but 3 were given |
| adaptive_max_pool2d_with_indices | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| adaptive_max_pool2d_with_indices_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| adaptive_max_pool3d_backward | ConvPoolKernels | 3 |  | 129.84us |  | pass | tp measured |  | missing torch_npu case |
| adaptive_max_pool3d_backward | ConvPoolKernels |  |  |  |  |  |  | bad inputs | RuntimeError: adaptive_max_pool3d_backward:../third_party/op-plugin/op_plugin/ops/opapi/AdaptiveMaxPool3dBackwardKernelNpuOpApi.cpp:67 NPU function error: call aclnnAdaptiveMaxPool3dBackward failed, e |
| avg_pool2d_backward | ConvPoolKernels |  |  |  |  |  | bad inputs |  | RuntimeError: Expected a tensor of dimension 4 and tensor.size[2] == 7 but got: dimension 4 and tensor.size[2] = 4 |
| avg_pool2d_backward | ConvPoolKernels | 0 |  |  | 34.54us |  |  | torch measured | missing TensorPlay case |
| avg_pool3d_backward | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected a tensor of dimension 5 and tensor.size[2] == 5 but got: dimension 5 and tensor.size[2] = 4 |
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
| conv_transpose1d | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Given transposed=1, weight of size [4, 3, 3], expected input[1, 3, 8] to have 4 channels, but got 3 channels instead |
| conv_transpose1d_grad_bias | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose1d_grad_input | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose1d_grad_weight | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose2d | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Given transposed=1, weight of size [4, 3, 3, 3], expected input[1, 3, 8, 8] to have 4 channels, but got 3 channels instead |
| conv_transpose2d_grad_bias | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose2d_grad_input | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose2d_grad_weight | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose3d | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Given transposed=1, weight of size [4, 3, 3, 3, 3], expected input[1, 3, 6, 6, 6] to have 4 channels, but got 3 channels instead |
| conv_transpose3d_grad_bias | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose3d_grad_input | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| conv_transpose3d_grad_weight | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| convolution_backward | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected input and grad_output to have the same number of dimensions, but got: 4 and 2 |
| convolution_backward_overrideable | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: convolution_backward_overrideable: You are likely triggering this with tensor backend other than CPU/CUDA/MKLDNN, if this is intended, please use TORCH_LIBRARY_IMPL to override th |
| convolution_overrideable | ConvPoolKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: convolution_overrideable not implemented. You are likely triggering this with tensor backend other than CPU/CUDA/MKLDNN, if this is intended, please use TORCH_LIBRARY_IMPL to over |
| convolution_overrideable | ConvPoolKernels | 0 |  |  | 32.92us |  |  | torch measured | missing TensorPlay case |
| deform_conv2d | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| deform_conv2d_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| grid_sampler_2d_backward | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Tried to convert a List with 3 elements to a fixed-size array of size 2 |
| grid_sampler_3d | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: grid_sampler(): expected grid to have size 3 in last dimension, but got grid with sizes [1, 8, 8, 2] |
| grid_sampler_3d_backward | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Tried to convert a List with 3 elements to a fixed-size array of size 2 |
| max_pool1d_with_indices | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected 2 to 3 dimensions, but got 4-dimensional tensor for argument #1 'self' (while checking arguments for max_pool1d) |
| max_pool2d_backward | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::max_pool2d_backward' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selec |
| max_pool2d_with_indices_backward | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected a tensor of dimension 4 and tensor.size[2] == 7 but got: dimension 4 and tensor.size[2] = 4 |
| max_pool3d_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| max_pool3d_with_indices | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: max_pool3d: kernel_size must either be a single int, or a tuple of three ints |
| max_pool3d_with_indices_backward | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: max_pool3d: kernel_size must either be a single int, or a tuple of three ints |
| max_unpool2d | ConvPoolKernels | 3 |  |  |  |  | tp failed |  | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnMaxUnpool2d workspace query failed: [PID: 9267] 2026-12-10-15:03:29.220.004 AclNN_Parameter_Error(EZ1001): The output |
| max_unpool2d | ConvPoolKernels | 5 |  |  | 21.51us |  |  | torch measured | missing TensorPlay case |
| max_unpool2d_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| max_unpool3d | ConvPoolKernels | 3 |  | 105.70us |  | fail: max/diff/=1.28 | tp measured |  | missing torch_npu case |
| max_unpool3d | ConvPoolKernels |  |  |  |  |  |  | bad inputs | RuntimeError: max_unpool3d:../third_party/op-plugin/op_plugin/ops/opapi/StructKernelNpuOpApi.cpp:2256 NPU function error: call aclnnMaxUnpool3d failed, error code is 161002 [ERROR] 2026-12-10-15:03:20 |
| max_unpool3d_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| upsample_linear1d | ConvPoolKernels | 0 |  |  | 21.38us |  | tp failed | torch measured | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnUpsampleLinear1d workspace query failed: [PID: 9267] 2026-12-10-15:03:29.435.914 AclNN_Parameter_Error(EZ1001): Scale |
| contiguous | CopyKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::contiguous() Expected a value of type 'int' for argument 'memory_format' but instead found type 'NoneType'. Position: 1 Value: None Declaration: aten::contiguous(Tensor(a) self, *, |
| empty | CopyKernels | 0 |  |  | 5.95us |  | host fallback | torch measured | result left the device; the call ran on the host |
| empty.memory_format | CopyKernels | 0 |  |  | 6.04us |  | host fallback | torch measured | result left the device; the call ran on the host |
| full | CopyKernels | 0 |  |  | 7.87us |  | host fallback | torch measured | result left the device; the call ran on the host |
| ones | CopyKernels | 0 |  |  | 7.63us |  | host fallback | torch measured | result left the device; the call ran on the host |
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
| _foreach_add.Tensor | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: scalar tensor expected to be 0 dim but it has 1 dimensions and 1 elements. |
| _foreach_add_.Tensor | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: scalar tensor expected to be 0 dim but it has 1 dimensions and 1 elements. |
| _foreach_addcdiv.Tensor | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | TypeError: 'float' object cannot be interpreted as an integer |
| _foreach_addcdiv_.Tensor | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | TypeError: 'float' object cannot be interpreted as an integer |
| _foreach_addcmul.Tensor | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | TypeError: 'float' object cannot be interpreted as an integer |
| _foreach_addcmul_.Tensor | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | TypeError: 'float' object cannot be interpreted as an integer |
| _foreach_clone | ForeachKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _foreach_div.Tensor | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: scalar tensor expected to be 0 dim but it has 1 dimensions and 1 elements. |
| _foreach_div_.Tensor | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: scalar tensor expected to be 0 dim but it has 1 dimensions and 1 elements. |
| _foreach_mm | ForeachKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _foreach_mul.Tensor | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: scalar tensor expected to be 0 dim but it has 1 dimensions and 1 elements. |
| _foreach_mul_.Tensor | ForeachKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: scalar tensor expected to be 0 dim but it has 1 dimensions and 1 elements. |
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
| index_add | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | IndexError: index_add_(): Index is supposed to be a vector, but got dim: 2 with type: Long and size: [4, 4] |
| index_add_ | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | IndexError: index_add_(): Index is supposed to be a vector, but got dim: 2 with type: Long and size: [4, 4] |
| index_copy | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | IndexError: index_copy_(): Index should have dimension 1 or 0 (got 2) |
| index_copy_ | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | IndexError: index_copy_(): Index should have dimension 1 or 0 (got 2) |
| index_fill.Scalar | IndexKernels |  |  |  |  |  | bad inputs |  | RuntimeError: Index has to be a vector/scalar |
| index_fill.Scalar | IndexKernels | 0 |  |  | 72.10us |  |  | torch measured | missing TensorPlay case |
| index_fill.Tensor | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: index_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| index_fill.int_Scalar | IndexKernels |  |  |  |  |  | bad inputs |  | RuntimeError: Index has to be a vector/scalar |
| index_fill.int_Scalar | IndexKernels | 0 |  |  | 72.13us |  |  | torch measured | missing TensorPlay case |
| index_fill.int_Tensor | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: index_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| index_fill_.Scalar | IndexKernels |  |  |  |  |  | bad inputs |  | RuntimeError: Index has to be a vector/scalar |
| index_fill_.Scalar | IndexKernels | 0 |  |  | 72.00us |  |  | torch measured | missing TensorPlay case |
| index_fill_.Tensor | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: index_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| index_fill_.int_Scalar | IndexKernels |  |  |  |  |  | bad inputs |  | RuntimeError: Index has to be a vector/scalar |
| index_fill_.int_Scalar | IndexKernels | 0 |  |  | 72.22us |  |  | torch measured | missing TensorPlay case |
| index_fill_.int_Tensor | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: index_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| index_put | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::index_put() Expected a value of type 'List[Optional[Tensor]]' for argument 'indices' but instead found type 'list'. Position: 1 Value: [0, 1] Declaration: aten::index_put(Tensor se |
| index_put_ | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::index_put_() Expected a value of type 'List[Optional[Tensor]]' for argument 'indices' but instead found type 'list'. Position: 1 Value: [0, 1] Declaration: aten::index_put_(Tensor( |
| index_select | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | IndexError: index_select(): Index is supposed to be a vector |
| repeat_interleave.Tensor | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "repeat_interleave_cpu" not implemented for 'Float' |
| searchsorted.Scalar | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: torch.searchsorted(): side can only be 'left' or 'right' but got sum |
| searchsorted.Tensor | IndexKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: torch.searchsorted(): side can only be 'left' or 'right' but got sum |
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
| smooth_l1_loss | LossKernels | 3 |  | 25.03us |  | pass | tp measured |  | missing torch_npu case |
| smooth_l1_loss | LossKernels |  |  |  |  |  |  | bad inputs | RuntimeError: smooth_l1_loss:../third_party/op-plugin/op_plugin/ops/opapi/SmoothL1LossKernelNpuOpApi.cpp:42 NPU function error: call aclnnSmoothL1Loss failed, error code is 161002 [ERROR] 2026-12-10-1 |
| smooth_l1_loss_backward | LossKernels | 3 |  | 183.16us |  | pass | tp measured |  | missing torch_npu case |
| smooth_l1_loss_backward | LossKernels |  |  |  |  |  |  | bad inputs | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| soft_margin_loss | LossKernels | 3 |  | 24.09us |  | pass | tp measured |  | missing torch_npu case |
| soft_margin_loss | LossKernels |  |  |  |  |  |  | bad inputs | RuntimeError: soft_margin_loss:../third_party/op-plugin/op_plugin/ops/opapi/StructKernelNpuOpApi.cpp:3176 NPU function error: call aclnnSoftMarginLoss failed, error code is 161002 [ERROR] 2026-12-10-1 |
| soft_margin_loss_backward | LossKernels | 3 |  | 157.00us |  | pass | tp measured |  | missing torch_npu case |
| soft_margin_loss_backward | LossKernels |  |  |  |  |  |  | bad inputs | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| _cholesky_solve_helper | MatmulKernels | 0 |  | 307.73us |  | fail: max/diff/=4.51e+27 | tp measured |  | missing torch_npu case |
| _cholesky_solve_helper | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| _compute_linear_combination | MatmulKernels | 0 |  | 116.37us |  | fail: max/diff/=3.73e+31 | tp measured |  | missing torch_npu case |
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
| cholesky_inverse | MatmulKernels | 3 |  | 107.57us |  | pass | tp measured |  | missing torch_npu case |
| cholesky_inverse | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| cholesky_solve | MatmulKernels | 3 |  | 62.39us |  | pass | tp measured |  | missing torch_npu case |
| cholesky_solve | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| cross | MatmulKernels | 3 |  | 15.15us |  | pass | tp measured |  | missing torch_npu case |
| cross | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| grouped_mm | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| inner | MatmulKernels | 0 |  | 19.64us |  | pass | tp measured |  | missing torch_npu case |
| inner | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| inner_backward_other | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| inner_backward_self | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| kron | MatmulKernels | 0 |  | 19.33us |  | pass | tp measured |  | missing torch_npu case |
| kron | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_cholesky | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: linalg.cholesky: A must be batches of square matrices, but they are 6 by 8 matrices |
| linalg_cholesky_ex | MatmulKernels | 3 |  |  |  |  | tp failed |  | RuntimeError: Calling linalg.cholesky on a CPU tensor requires a LAPACK library. TensorPlay resolves one at runtime from numpy's bundled OpenBLAS (install numpy and import it first, or set TP_LAPACK_L |
| linalg_cholesky_ex | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_cond | MatmulKernels | 0 |  | 65.13us |  | pass | tp measured |  | missing torch_npu case |
| linalg_cond | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_cond.p_str | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: linalg.cond(ord=sum): A must be batches of square matrices, but they are 6 by 8 matrices |
| linalg_matrix_norm | MatmulKernels | 0 |  | 40.82us |  | pass | tp measured |  | missing torch_npu case |
| linalg_matrix_norm | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_norm.str_ord | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: linalg.matrix_norm: Order sum not supported. |
| linalg_matrix_power | MatmulKernels | 3 |  | 24.78us |  | pass | tp measured |  | missing torch_npu case |
| linalg_matrix_power | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank | MatmulKernels | 0 |  | 123.20us |  | pass | tp measured |  | missing torch_npu case |
| linalg_matrix_rank | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank.atol_rtol_float | MatmulKernels | 0 |  | 122.76us |  | pass | tp measured |  | missing torch_npu case |
| linalg_matrix_rank.atol_rtol_float | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank.atol_rtol_tensor | MatmulKernels | 0 |  |  |  |  | tp failed |  | RuntimeError: Calling linalg.svd on a CPU tensor requires a LAPACK library. TensorPlay resolves one at runtime from numpy's bundled OpenBLAS (install numpy and import it first, or set TP_LAPACK_LIB to |
| linalg_matrix_rank.atol_rtol_tensor | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank.tol_tensor | MatmulKernels | 0 |  |  |  |  | tp failed |  | RuntimeError: Calling linalg.svd on a CPU tensor requires a LAPACK library. TensorPlay resolves one at runtime from numpy's bundled OpenBLAS (install numpy and import it first, or set TP_LAPACK_LIB to |
| linalg_matrix_rank.tol_tensor | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_sqrth | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| linalg_multi_dot | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: multi_dot(): tensors 0 and 1 with shapes [4, 5] and [4, 5] cannot be multiplied |
| linalg_polar | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| linalg_qr | MatmulKernels | 0 |  | 36.83us |  | pass | tp measured |  | missing torch_npu case |
| linalg_qr | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_solve_triangular | MatmulKernels | 3 |  | 65.02us |  | pass | tp measured |  | missing torch_npu case |
| linalg_solve_triangular | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_tensorinv | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected self to satisfy the requirement prod(self.shape[ind:]) == prod(self.shape[:ind]), but got 8 != 6 |
| linalg_tensorsolve | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected self to satisfy the requirement prod(self.shape[other.ndim:]) == prod(self.shape[:other.ndim]), but got 1 != 48 |
| linear | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x4 and 5x6) |
| matmul_backward_other | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| matmul_backward_self | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| matrix_power | MatmulKernels | 3 |  | 24.12us |  | pass | tp measured |  | missing torch_npu case |
| matrix_power | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| mv | MatmulKernels | 0 |  | 15.54us |  | pass | tp measured |  | missing torch_npu case |
| mv | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| nuclear_norm | MatmulKernels | 0 |  | 44.66us |  | pass | tp measured |  | missing torch_npu case |
| nuclear_norm | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| outer | MatmulKernels | 4 |  | 14.91us |  | pass | tp measured |  | missing torch_npu case |
| outer | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| svd | MatmulKernels | 0 |  | 40.08us |  | fail: max/diff/=0.801 | tp measured |  | missing torch_npu case |
| svd | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| triangular_solve | MatmulKernels | 3 |  | 34.96us |  | pass | tp measured |  | missing torch_npu case |
| triangular_solve | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| _assert_async.msg | MiscKernels | 0 |  |  | 31.37us |  | tp failed | torch measured | TypeError: _assert_async() takes 1 positional argument but 2 were given |
| _cumulative_trapezoid_backward | MiscKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _functional_assert_async.msg | MiscKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Boolean value of Tensor with more than one value is ambiguous |
| _trapezoid_backward | MiscKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| arange | MiscKernels | 0 |  |  | 7.16us |  | host fallback | torch measured | result left the device; the call ran on the host |
| arange.end | MiscKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| box_iou | MiscKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| cov | MiscKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: cov(): expected fweights to have one or fewer dimensions but got fweights with 2 dimensions |
| eye | MiscKernels | 0 |  |  | 6.51us |  | host fallback | torch measured | result left the device; the call ran on the host |
| linspace | MiscKernels | 0 |  |  | 6.26us |  | host fallback | torch measured | result left the device; the call ran on the host |
| logspace | MiscKernels | 0 |  |  | 6.77us |  | host fallback | torch measured | result left the device; the call ran on the host |
| mse_loss | MiscKernels | 3 |  | 128.46us |  | pass | tp measured |  | missing torch_npu case |
| mse_loss | MiscKernels |  |  |  |  |  |  | bad inputs | RuntimeError: mse_loss:../third_party/op-plugin/op_plugin/ops/opapi/MseLossKernelNpuOpApi.cpp:48 NPU function error: call aclnnMseLoss failed, error code is 161002 [ERROR] 2026-12-10-15:07:19 (PID:142 |
| _fused_rms_norm | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::_fused_rms_norm() is missing value for argument 'eps'. Declaration: aten::_fused_rms_norm(Tensor input, int[] normalized_shape, Tensor? weight, float? eps) -> (Tensor, Tensor) |
| _fused_rms_norm_backward | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::_fused_rms_norm_backward' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the |
| batch_norm | NormalizationKernels | 0 |  |  | 27.50us |  | tp failed | torch measured | TypeError: batch_norm() takes 8 positional arguments but 9 were given |
| batch_norm_backward | NormalizationKernels | 5 |  |  | 1622.50us |  | tp failed | torch measured | TypeError: batch_norm_backward() takes from 2 to 7 positional arguments but 11 were given |
| batch_norm_backward_elemt | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::batch_norm_backward_elemt' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the |
| batch_norm_backward_reduce | NormalizationKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: Could not run 'aten::batch_norm_backward_reduce' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during th |
| batch_norm_backward_reduce | NormalizationKernels | 5 |  |  | 56.47us |  |  | torch measured | missing TensorPlay case |
| batch_norm_elemt | NormalizationKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: Could not run 'aten::batch_norm_elemt' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selectiv |
| batch_norm_elemt | NormalizationKernels | 0 |  |  | 34.05us |  |  | torch measured | missing TensorPlay case |
| batch_norm_gather_stats_with_counts | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::batch_norm_gather_stats_with_counts' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted |
| batch_norm_stats | NormalizationKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: Could not run 'aten::batch_norm_stats' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selectiv |
| batch_norm_stats | NormalizationKernels | 0 |  |  | 20.75us |  |  | torch measured | missing TensorPlay case |
| cross_entropy_loss | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | ValueError: Expected input batch_size (6) to match target batch_size (4). |
| group_norm | NormalizationKernels | 0 |  |  | 50.69us |  | tp failed | torch measured | TypeError: group_norm() takes from 2 to 5 positional arguments but 6 were given |
| group_norm_backward | NormalizationKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| instance_norm | NormalizationKernels | 0 |  |  | 151.81us |  | tp failed | torch measured | TypeError: instance_norm() takes from 1 to 8 positional arguments but 9 were given |
| instance_norm_backward | NormalizationKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| layer_norm | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected weight to be of same shape as normalized_shape, but got weight of shape [4] and normalized_shape = [0, 1] |
| layer_norm_backward | NormalizationKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| native_batch_norm_backward | NormalizationKernels | 0 |  |  |  |  | tp failed |  | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnBatchNormBackward workspace query failed: [PID: 16108] 2026-12-10-15:08:43.155.267 AclNN_Parameter_Error(EZ1001): Exp |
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
| bernoulli.p | RandomKernels | 0 |  | 35.34us |  | pass | tp measured |  | missing torch_npu case |
| bernoulli.p | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| bernoulli_.Tensor | RandomKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected p_in >= 0 && p_in <= 1 to be true, but got false. (Could this error message be improved? If so, please report an enhancement request to PyTorch.) |
| bernoulli_.float | RandomKernels | 0 |  | 28.99us |  | pass | tp measured |  | missing torch_npu case |
| bernoulli_.float | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| cauchy_ | RandomKernels | 0 |  | 111.75us |  | fail: max/diff/=307 | tp measured |  | missing torch_npu case |
| cauchy_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| exponential_ | RandomKernels | 0 |  | 96.64us |  | fail: max/diff/=3.81 | tp measured |  | missing torch_npu case |
| exponential_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| geometric_ | RandomKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: geometric_ expects p to be in (0, 1), but got p=1 |
| log_normal_ | RandomKernels | 0 |  | 58.70us |  | fail: max/diff/=34.3 | tp measured |  | missing torch_npu case |
| log_normal_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| multinomial | RandomKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: probability tensor contains either `inf`, `nan` or element < 0 |
| native_alpha_dropout | RandomKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| native_dropout | RandomKernels | 0 |  | 50.72us |  | pass | tp measured |  | missing torch_npu case |
| native_dropout | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| native_dropout_backward | RandomKernels | 0 |  | 36.67us |  | pass | tp measured |  | missing torch_npu case |
| native_dropout_backward | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| native_dropout_double_backward | RandomKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| native_feature_dropout | RandomKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| normal_ | RandomKernels | 0 |  | 46.12us |  | fail: max/diff/=3.85 | tp measured |  | missing torch_npu case |
| normal_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| rand | RandomKernels | 0 |  |  | 6.55us |  | host fallback | torch measured | result left the device; the call ran on the host |
| randint | RandomKernels | 0 |  |  | 8.95us |  | host fallback | torch measured | result left the device; the call ran on the host |
| randint_like | RandomKernels | 0 |  | 112.48us |  | pass | tp measured |  | missing torch_npu case |
| randint_like | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| randn | RandomKernels | 0 |  |  | 6.38us |  | host fallback | torch measured | result left the device; the call ran on the host |
| random_ | RandomKernels | 0 |  | 45.82us |  | fail: max/diff/=1.66e+07 | tp measured |  | missing torch_npu case |
| random_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| randperm | RandomKernels | 0 |  |  | 8.03us |  | host fallback | torch measured | result left the device; the call ran on the host |
| uniform_ | RandomKernels | 0 |  | 46.45us |  | pass | tp measured |  | missing torch_npu case |
| uniform_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| _log_softmax_backward_data | ReduceKernels | 0 |  |  | 18.74us |  | tp failed | torch measured | TypeError: _log_softmax_backward_data() received an invalid combination of arguments - got (Tensor, Tensor, int, int), but expected one of: * _log_softmax_backward_data(Tensor grad_output, Tensor out |
| _softmax_backward_data | ReduceKernels | 0 |  |  | 19.14us |  | tp failed | torch measured | TypeError: _softmax_backward_data() received an invalid combination of arguments - got (Tensor, Tensor, int, int), but expected one of: * _softmax_backward_data(Tensor grad_output, Tensor output, int |
| _sum_dim_backward | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| linalg__powsum | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| linalg_norm.ord_str | ReduceKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: linalg.matrix_norm: Order sum not supported. |
| mean_dim_backward | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| nanmean | ReduceKernels | 0 |  |  | 54.12us |  | tp failed | torch measured | TypeError: nanmean() received an invalid combination of arguments - got (Tensor, list, bool), but expected one of: * nanmean(Tensor self, int? dim=None, bool keepdim=False, *, DType? dtype=None): nan |
| native_norm | ReduceKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::native_norm' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/cus |
| native_norm.ScalarOpt_dim_dtype | ReduceKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::native_norm() is missing value for argument 'dtype'. Declaration: aten::native_norm.ScalarOpt_dim_dtype(Tensor self, Scalar? p, int[1] dim, bool keepdim, ScalarType? dtype) -> Tens |
| norm.dim | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| prod.dim_IntList | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| sum_abs_error | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| sum_squared_error | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _convert_indices_from_coo_to_csr | SelectKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Input is supposed to be a vector, but got 2 dimensional tensor. |
| bincount | SelectKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "bincount_cpu" not implemented for 'Float' |
| nanmedian.dim_values | SelectKernels | 0 |  |  |  |  | tp failed |  | TypeError: nanmedian() got an unexpected keyword argument 'values' |
| nanmedian.dim_values | SelectKernels |  |  |  |  |  |  | bad inputs | RuntimeError: _copy_from_and_resize now only support copy with same size, or dst.numel() == 0! [ERROR] 2026-12-10-15:10:15 (PID:17752, Device:0, RankID:-1) ERR01007 OPS feature not supported |
| one_hot | SelectKernels |  |  |  |  |  | bad inputs |  | RuntimeError: one_hot is only applicable to index tensor of type LongTensor. |
| one_hot | SelectKernels | 1 |  |  | 32.36us |  |  | torch measured | missing TensorPlay case |
| unique | SelectKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _chunk_cat | ShapeKernels | 0 |  |  | 26.02us |  | tp failed | torch measured | NotImplementedError: Kernel not found for op: _chunk_cat on backend: CPU |
| _version | ShapeKernels | 0 |  |  | 1.79us |  | no reference | torch measured | no binding on this side |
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
| diagonal_backward | ShapeKernels | 7 |  |  | 25.73us |  |  | torch measured | missing TensorPlay case |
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
| size.int | ShapeKernels | 0 |  |  | 2.68us |  | tp failed | torch measured | TypeError: size() takes 1 positional argument but 2 were given |
| slice_backward | ShapeKernels |  |  |  |  |  | bad inputs |  | RuntimeError: The size of tensor a (0) must match the size of tensor b (6) at non-singleton dimension 0 |
| slice_backward | ShapeKernels | 0 |  |  | 23.71us |  |  | torch measured | missing TensorPlay case |
| squeeze_backward | ShapeKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| stride.int | ShapeKernels | 0 |  |  | 2.68us |  | tp failed | torch measured | TypeError: stride() takes 1 positional argument but 2 were given |
| trace_backward | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: index_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| unfold_backward | ShapeKernels |  |  |  |  |  | bad inputs |  | RuntimeError: output with shape [0, 1, 1] doesn't match the broadcast shape [0, 6, 8] |
| unfold_backward | ShapeKernels | 5 |  |  | 20.91us |  |  | torch measured | missing TensorPlay case |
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
| _to_sparse.sparse_dim | SparseKernels | 0 |  |  | 198.02us |  | no reference | torch measured | no binding on this side |
| _to_sparse_bsc | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse_bsc: blocksize needs to be positive, but got [0, 1] |
| _to_sparse_bsr | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse_bsr: blocksize needs to be positive, but got [0, 1] |
| _to_sparse_csc | SparseKernels | 3 |  |  | 173.14us |  | no reference | torch measured | no binding on this side |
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
| to_dense | SparseKernels | 0 |  |  | 3.77us |  | tp failed | torch measured | TypeError: to_dense() got an unexpected keyword argument 'masked_grad' |
| to_sparse | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse: blocksize needs to be positive, but got [0, 1] |
| to_sparse.sparse_dim | SparseKernels | 0 |  |  | 198.89us |  | tp failed | torch measured | TypeError: to_sparse: too many positional arguments |
| to_sparse_bsc | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse_bsc: blocksize needs to be positive, but got [0, 1] |
| to_sparse_bsr | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse_bsr: blocksize needs to be positive, but got [0, 1] |
| to_sparse_csc | SparseKernels |  |  |  |  |  | tp faulted |  | benchmark subprocess exited with status 1 |
| to_sparse_csc | SparseKernels | 3 |  |  | 173.91us |  |  | torch measured | missing TensorPlay case |
| to_sparse_csr | SparseKernels | 3 |  |  | 172.07us |  | tp failed | torch measured | TypeError: to_sparse_csr() takes 1 positional argument but 2 were given |
| fft_fft2 | SpectralKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Invalid number of data points (0) specified |
| fft_fft2_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_fft_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_ifft | SpectralKernels |  |  |  |  |  | tp faulted |  | benchmark subprocess exited with status 1 |
| fft_ifft | SpectralKernels | 0 |  |  | 61.62us |  |  | torch measured | missing TensorPlay case |
| fft_ifft2 | SpectralKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Invalid number of data points (0) specified |
| fft_ifft2_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_ifft_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_irfft | SpectralKernels | 0 |  |  | 131.31us |  | tp failed | torch measured | RuntimeError: Expected is_cplx(self.dtype()) to be true, but got false. fft.irfft expects a complex input |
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
