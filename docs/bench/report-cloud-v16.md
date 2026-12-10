# Per-operator comparison against torch_npu

- paired: 656 (parity pass)
- ahead of torch_npu: 511
- behind: 145
- tied: 0
- geometric mean: 1.429x
- paired timings without passing parity: 3
- unpaired: 497

| operator | family | variant | speedup | TP time | torch_npu time | parity | TP status | torch_npu status | reason |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| _foreach_copy_ | ForeachKernels | 0 | 0.22x | 129.65us | 28.51us | pass | tp measured | torch measured |  |
| scaled_dot_product_attention | FusionKernels | 3 | 0.31x | 395.03us | 121.15us | pass | tp measured | torch measured |  |
| fft_fft | SpectralKernels | 0 | 0.31x | 176.91us | 54.30us | pass | tp measured | torch measured |  |
| fft_rfft | SpectralKernels | 0 | 0.31x | 177.59us | 55.72us | pass | tp measured | torch measured |  |
| rrelu_with_noise_ | ActivationKernels | 0 | 0.32x | 98.65us | 31.69us | pass | tp measured | torch measured |  |
| _foreach_add_.Tensor | ForeachKernels | 0 | 0.34x | 66.02us | 22.39us | pass | tp measured | torch measured |  |
| masked_fill.Scalar | LogicalKernels | 0 | 0.34x | 98.33us | 33.60us | pass | tp measured | torch measured |  |
| masked_fill | LogicalKernels | 0 | 0.34x | 97.63us | 33.36us | pass | tp measured | torch measured |  |
| clone | CopyKernels | 0 | 0.35x | 85.39us | 29.76us | pass | tp measured | torch measured |  |
| masked_scatter | LogicalKernels | 0 | 0.35x | 99.12us | 34.79us | pass | tp measured | torch measured |  |
| fft_ifft | SpectralKernels | 0 | 0.37x | 162.05us | 60.03us | pass | tp measured | torch measured |  |
| slice_scatter | ShapeKernels | 0 | 0.39x | 133.15us | 52.18us | pass | tp measured | torch measured |  |
| item | CopyKernels | 0 | 0.41x | 55.73us | 22.61us | pass | tp measured | torch measured |  |
| huber_loss | LossKernels | 3 | 0.41x | 258.38us | 104.97us | pass | tp measured | torch measured |  |
| scatter_reduce_.two | IndexKernels | 0 | 0.41x | 318.88us | 130.69us | pass | tp measured | torch measured |  |
| _local_scalar_dense | CopyKernels | 0 | 0.41x | 54.76us | 22.70us | pass | tp measured | torch measured |  |
| cumsum_ | IndexKernels | 0 | 0.44x | 97.41us | 42.56us | pass | tp measured | torch measured |  |
| lcm | IndexKernels | 1 | 0.47x | 225.11us | 106.51us | pass | tp measured | torch measured |  |
| scatter_reduce | IndexKernels | 0 | 0.49x | 288.01us | 140.50us | pass | tp measured | torch measured |  |
| scatter_reduce.two | IndexKernels | 0 | 0.49x | 286.75us | 140.40us | pass | tp measured | torch measured |  |
| hypot | BinaryKernels | 0 | 0.50x | 219.70us | 108.99us | pass | tp measured | torch measured |  |
| _prelu_kernel_backward | ActivationKernels | 0 | 0.51x | 49.78us | 25.38us | pass | tp measured | torch measured |  |
| to_sparse_csc | SparseKernels | 3 | 0.51x | 332.79us | 169.93us | pass | tp measured | torch measured |  |
| bitwise_right_shift.Scalar_Tensor | BinaryKernels | 0 | 0.51x | 173.82us | 88.92us | pass | tp measured | torch measured |  |
| bitwise_left_shift.Scalar_Tensor | BinaryKernels | 0 | 0.52x | 173.60us | 89.53us | pass | tp measured | torch measured |  |
| _foreach_add.Tensor | ForeachKernels | 0 | 0.52x | 73.14us | 37.91us | pass | tp measured | torch measured |  |
| copy_ | CopyKernels | 0 | 0.52x | 45.60us | 23.65us | pass | tp measured | torch measured |  |
| _foreach_div_.Scalar | ForeachKernels | 0 | 0.52x | 27.18us | 14.15us | pass | tp measured | torch measured |  |
| _assert_async | MiscKernels | 0 | 0.54x | 55.26us | 29.58us | pass | tp measured | torch measured |  |
| _foreach_mul_.Scalar | ForeachKernels | 0 | 0.54x | 26.77us | 14.45us | pass | tp measured | torch measured |  |
| bitwise_right_shift.Tensor_Scalar | BinaryKernels | 0 | 0.55x | 163.73us | 90.05us | pass | tp measured | torch measured |  |
| _foreach_div.List | ForeachKernels | 0 | 0.55x | 69.74us | 38.70us | pass | tp measured | torch measured |  |
| _foreach_mul.List | ForeachKernels | 0 | 0.56x | 68.81us | 38.82us | pass | tp measured | torch measured |  |
| lcm_ | IndexKernels | 1 | 0.58x | 170.99us | 99.19us | pass | tp measured | torch measured |  |
| _foreach_pow.List | ForeachKernels | 0 | 0.58x | 65.48us | 37.99us | pass | tp measured | torch measured |  |
| _foreach_div.Scalar | ForeachKernels | 0 | 0.58x | 48.57us | 28.22us | pass | tp measured | torch measured |  |
| _foreach_copy | ForeachKernels | 0 | 0.59x | 228.85us | 134.03us | pass | tp measured | torch measured |  |
| hypot_ | BinaryKernels | 0 | 0.59x | 169.62us | 99.63us | pass | tp measured | torch measured |  |
| _foreach_maximum.List | ForeachKernels | 0 | 0.59x | 64.03us | 38.03us | pass | tp measured | torch measured |  |
| _foreach_clamp_min.List | ForeachKernels | 0 | 0.59x | 63.60us | 37.82us | pass | tp measured | torch measured |  |
| _foreach_mul.Scalar | ForeachKernels | 0 | 0.60x | 47.58us | 28.49us | pass | tp measured | torch measured |  |
| _foreach_clamp_max.List | ForeachKernels | 0 | 0.60x | 63.78us | 38.47us | pass | tp measured | torch measured |  |
| _foreach_minimum.List | ForeachKernels | 0 | 0.61x | 63.31us | 38.34us | pass | tp measured | torch measured |  |
| _foreach_addcmul_.Scalar | ForeachKernels | 0 | 0.62x | 37.25us | 23.16us | pass | tp measured | torch measured |  |
| index_fill.Scalar | IndexKernels | 0 | 0.62x | 101.18us | 63.07us | pass | tp measured | torch measured |  |
| _foreach_lerp.List | ForeachKernels | 0 | 0.63x | 66.10us | 41.56us | pass | tp measured | torch measured |  |
| index_fill.int_Scalar | IndexKernels | 0 | 0.63x | 100.80us | 63.62us | pass | tp measured | torch measured |  |
| _choose_qparams_per_tensor | QuantizerKernels | 0 | 0.64x | 193.54us | 124.29us | pass | tp measured | torch measured |  |
| _foreach_addcmul.Scalar | ForeachKernels | 0 | 0.64x | 51.35us | 33.05us | pass | tp measured | torch measured |  |
| _foreach_div_.Tensor | ForeachKernels | 0 | 0.64x | 32.26us | 20.79us | pass | tp measured | torch measured |  |
| _foreach_mul_.Tensor | ForeachKernels | 0 | 0.65x | 31.45us | 20.30us | pass | tp measured | torch measured |  |
| index_fill.Tensor | IndexKernels | 0 | 0.65x | 181.31us | 117.95us | pass | tp measured | torch measured |  |
| _foreach_addcdiv.Scalar | ForeachKernels | 0 | 0.65x | 50.74us | 33.08us | pass | tp measured | torch measured |  |
| _foreach_addcdiv_.Scalar | ForeachKernels | 0 | 0.65x | 36.36us | 23.77us | pass | tp measured | torch measured |  |
| index_fill.int_Tensor | IndexKernels | 0 | 0.66x | 179.22us | 117.93us | pass | tp measured | torch measured |  |
| avg_pool2d_backward | ConvPoolKernels | 0 | 0.68x | 52.24us | 35.75us | pass | tp measured | torch measured |  |
| bitwise_right_shift_.Tensor_Scalar | BinaryKernels | 0 | 0.68x | 116.20us | 79.55us | pass | tp measured | torch measured |  |
| _foreach_div_.List | ForeachKernels | 0 | 0.69x | 42.57us | 29.56us | pass | tp measured | torch measured |  |
| _foreach_mul_.List | ForeachKernels | 0 | 0.71x | 41.59us | 29.54us | pass | tp measured | torch measured |  |
| adaptive_avg_pool2d | ConvPoolKernels | 0 | 0.72x | 43.91us | 31.54us | pass | tp measured | torch measured |  |
| adaptive_avg_pool1d | ConvPoolKernels | 0 | 0.72x | 43.86us | 31.68us | pass | tp measured | torch measured |  |
| avg_pool1d | ConvPoolKernels | 0 | 0.73x | 46.81us | 34.38us | pass | tp measured | torch measured |  |
| avg_pool2d | ConvPoolKernels | 0 | 0.75x | 83.04us | 62.53us | pass | tp measured | torch measured |  |
| _foreach_mul.Tensor | ForeachKernels | 0 | 0.76x | 43.86us | 33.51us | pass | tp measured | torch measured |  |
| triplet_margin_loss | LossKernels | 0 | 0.77x | 107.28us | 82.57us | pass | tp measured | torch measured |  |
| _foreach_maximum_.List | ForeachKernels | 0 | 0.77x | 38.10us | 29.52us | pass | tp measured | torch measured |  |
| _foreach_addcmul_.ScalarList | ForeachKernels | 0 | 0.78x | 38.40us | 29.78us | pass | tp measured | torch measured |  |
| _foreach_clamp_max_.List | ForeachKernels | 0 | 0.79x | 37.15us | 29.33us | pass | tp measured | torch measured |  |
| _foreach_addcdiv_.ScalarList | ForeachKernels | 0 | 0.79x | 37.97us | 30.00us | pass | tp measured | torch measured |  |
| _foreach_minimum_.List | ForeachKernels | 0 | 0.79x | 37.60us | 29.79us | pass | tp measured | torch measured |  |
| _foreach_clamp_min_.List | ForeachKernels | 0 | 0.79x | 37.85us | 29.99us | pass | tp measured | torch measured |  |
| adaptive_max_pool3d | ConvPoolKernels | 0 | 0.80x | 29.48us | 23.73us | pass | tp measured | torch measured |  |
| _foreach_clamp_min_.Scalar | ForeachKernels | 0 | 0.81x | 20.81us | 16.86us | pass | tp measured | torch measured |  |
| _foreach_maximum_.Scalar | ForeachKernels | 0 | 0.82x | 20.91us | 17.05us | pass | tp measured | torch measured |  |
| masked_select | SelectKernels | 0 | 0.82x | 116.43us | 95.42us | pass | tp measured | torch measured |  |
| _foreach_addcdiv.ScalarList | ForeachKernels | 0 | 0.82x | 48.56us | 39.89us | pass | tp measured | torch measured |  |
| glu_backward | ActivationKernels | 0 | 0.83x | 56.87us | 47.06us | pass | tp measured | torch measured |  |
| remainder_.Scalar | BinaryKernels | 0 | 0.83x | 16.70us | 13.84us | pass | tp measured | torch measured |  |
| grid_sampler_2d | ConvPoolKernels | 0 | 0.83x | 22.03us | 18.30us | pass | tp measured | torch measured |  |
| upsample_bilinear2d | ConvPoolKernels | 0 | 0.83x | 40.39us | 33.71us | pass | tp measured | torch measured |  |
| _foreach_lerp_.List | ForeachKernels | 0 | 0.83x | 39.16us | 32.70us | pass | tp measured | torch measured |  |
| nanmedian | SelectKernels | 0 | 0.84x | 58.70us | 49.24us | pass | tp measured | torch measured |  |
| logcumsumexp | IndexKernels | 0 | 0.84x | 81.66us | 68.60us | pass | tp measured | torch measured |  |
| nanmedian.dim | SelectKernels | 0 | 0.84x | 74.90us | 63.03us | pass | tp measured | torch measured |  |
| upsample_nearest2d | ConvPoolKernels | 0 | 0.84x | 32.43us | 27.35us | pass | tp measured | torch measured |  |
| diff | ShapeKernels | 0 | 0.85x | 103.69us | 87.66us | pass | tp measured | torch measured |  |
| upsample_nearest2d_backward | ConvPoolKernels | 0 | 0.85x | 32.75us | 27.71us | pass | tp measured | torch measured |  |
| upsample_nearest1d_backward | ConvPoolKernels | 0 | 0.85x | 32.96us | 27.97us | pass | tp measured | torch measured |  |
| _foreach_div.Tensor | ForeachKernels | 0 | 0.85x | 40.44us | 34.41us | pass | tp measured | torch measured |  |
| unique_dim | SelectKernels | 0 | 0.87x | 190.92us | 165.24us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact1d_backward | ConvPoolKernels | 0 | 0.87x | 32.62us | 28.28us | pass | tp measured | torch measured |  |
| pdist | ReduceKernels | 0 | 0.87x | 54.11us | 47.03us | pass | tp measured | torch measured |  |
| _foreach_addcmul.ScalarList | ForeachKernels | 0 | 0.88x | 45.98us | 40.29us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact2d | ConvPoolKernels | 0 | 0.88x | 32.63us | 28.74us | pass | tp measured | torch measured |  |
| _foreach_lerp_.ScalarList | ForeachKernels | 0 | 0.88x | 25.06us | 22.08us | pass | tp measured | torch measured |  |
| nonzero | SelectKernels | 0 | 0.90x | 128.13us | 114.77us | pass | tp measured | torch measured |  |
| _unique | SelectKernels | 0 | 0.90x | 180.95us | 162.75us | pass | tp measured | torch measured |  |
| rand_like | RandomKernels | 0 | 0.90x | 39.84us | 35.96us | fail: max/diff/=0.797 | tp measured | torch measured |  |
| _foreach_pow_.List | ForeachKernels | 0 | 0.90x | 33.41us | 30.20us | pass | tp measured | torch measured |  |
| randn_like | RandomKernels | 0 | 0.91x | 40.17us | 36.41us | fail: max/diff/=2.96 | tp measured | torch measured |  |
| elu_ | ActivationKernels | 0 | 0.91x | 8.66us | 7.88us | pass | tp measured | torch measured |  |
| hinge_embedding_loss | LossKernels | 3 | 0.91x | 107.06us | 97.44us | pass | tp measured | torch measured |  |
| _foreach_minimum_.Scalar | ForeachKernels | 0 | 0.91x | 22.36us | 20.43us | pass | tp measured | torch measured |  |
| median.dim | SelectKernels | 0 | 0.92x | 90.84us | 83.33us | pass | tp measured | torch measured |  |
| _unique2 | SelectKernels | 0 | 0.92x | 186.29us | 171.22us | pass | tp measured | torch measured |  |
| _foreach_clamp_min.Scalar | ForeachKernels | 0 | 0.92x | 30.19us | 27.91us | pass | tp measured | torch measured |  |
| mish_ | ActivationKernels | 0 | 0.93x | 8.59us | 7.95us | pass | tp measured | torch measured |  |
| hardsigmoid_ | ActivationKernels | 0 | 0.93x | 8.34us | 7.73us | pass | tp measured | torch measured |  |
| celu_ | ActivationKernels | 0 | 0.93x | 8.54us | 7.92us | pass | tp measured | torch measured |  |
| max_pool3d | ConvPoolKernels | 0 | 0.93x | 30.21us | 28.10us | pass | tp measured | torch measured |  |
| _cummin_helper | IndexKernels | 0 | 0.93x | 49.46us | 46.09us | pass | tp measured | torch measured |  |
| _adaptive_avg_pool2d | ConvPoolKernels | 0 | 0.93x | 33.47us | 31.23us | pass | tp measured | torch measured |  |
| grid_sampler_2d_backward | ConvPoolKernels | 0 | 0.94x | 63.64us | 59.52us | pass | tp measured | torch measured |  |
| cummin | IndexKernels | 0 | 0.94x | 49.03us | 45.86us | pass | tp measured | torch measured |  |
| _foreach_maximum.Scalar | ForeachKernels | 0 | 0.94x | 29.54us | 27.65us | pass | tp measured | torch measured |  |
| selu_ | ActivationKernels | 0 | 0.94x | 8.79us | 8.25us | pass | tp measured | torch measured |  |
| _foreach_sub_.ScalarList | ForeachKernels | 0 | 0.94x | 30.71us | 28.96us | pass | tp measured | torch measured |  |
| _foreach_maximum.ScalarList | ForeachKernels | 0 | 0.95x | 39.86us | 37.72us | pass | tp measured | torch measured |  |
| _cummax_helper | IndexKernels | 0 | 0.95x | 29.97us | 28.45us | pass | tp measured | torch measured |  |
| relu6_ | ActivationKernels | 0 | 0.95x | 8.59us | 8.17us | pass | tp measured | torch measured |  |
| index_copy | IndexKernels | 0 | 0.95x | 45.57us | 43.49us | pass | tp measured | torch measured |  |
| conv_transpose3d | ConvPoolKernels | 0 | 0.96x | 53.52us | 51.29us | pass | tp measured | torch measured |  |
| max_pool3d_with_indices | ConvPoolKernels | 0 | 0.96x | 29.73us | 28.55us | pass | tp measured | torch measured |  |
| adaptive_avg_pool3d | ConvPoolKernels | 0 | 0.96x | 27.77us | 26.70us | pass | tp measured | torch measured |  |
| hardswish_ | ActivationKernels | 0 | 0.97x | 8.61us | 8.32us | pass | tp measured | torch measured |  |
| _adaptive_avg_pool3d | ConvPoolKernels | 0 | 0.97x | 27.81us | 26.93us | pass | tp measured | torch measured |  |
| upsample_linear1d_backward | ConvPoolKernels | 0 | 0.97x | 29.37us | 28.48us | pass | tp measured | torch measured |  |
| index_copy_ | IndexKernels | 0 | 0.97x | 44.95us | 43.68us | pass | tp measured | torch measured |  |
| _adaptive_avg_pool2d_backward | ConvPoolKernels | 0 | 0.98x | 33.98us | 33.29us | pass | tp measured | torch measured |  |
| index_fill_.Scalar | IndexKernels | 0 | 0.98x | 64.32us | 63.20us | pass | tp measured | torch measured |  |
| count_nonzero | SelectKernels | 0 | 0.99x | 28.05us | 27.67us | pass | tp measured | torch measured |  |
| gcd_ | IndexKernels | 1 | 0.99x | 17.64us | 17.41us | pass | tp measured | torch measured |  |
| _foreach_clamp_min.ScalarList | ForeachKernels | 0 | 0.99x | 38.47us | 38.03us | pass | tp measured | torch measured |  |
| grid_sampler_3d_backward | ConvPoolKernels | 0 | 0.99x | 74.73us | 73.93us | pass | tp measured | torch measured |  |
| _foreach_pow.ScalarList | ForeachKernels | 0 | 0.99x | 38.63us | 38.22us | pass | tp measured | torch measured |  |
| _adaptive_avg_pool3d_backward | ConvPoolKernels | 0 | 0.99x | 29.02us | 28.73us | pass | tp measured | torch measured |  |
| convolution_backward | ConvPoolKernels | 0 | 0.99x | 60.63us | 60.03us | pass | tp measured | torch measured |  |
| upsample_nearest3d_backward | ConvPoolKernels | 0 | 0.99x | 226.24us | 224.07us | pass | tp measured | torch measured |  |
| topk | IndexKernels | 0 | 0.99x | 29.10us | 28.82us | pass | tp measured | torch measured |  |
| index_fill_.int_Scalar | IndexKernels | 0 | 0.99x | 64.24us | 63.67us | pass | tp measured | torch measured |  |
| var | ReduceKernels | 0 | 0.99x | 20.56us | 20.44us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact3d_backward | ConvPoolKernels | 0 | 0.99x | 225.73us | 224.41us | pass | tp measured | torch measured |  |
| embedding_renorm_ | NormalizationKernels | 0 | 0.99x | 81.64us | 81.21us | pass | tp measured | torch measured |  |
| upsample_trilinear3d | ConvPoolKernels | 0 | 1.00x | 46.49us | 46.31us | pass | tp measured | torch measured |  |
| sinc | UnaryKernels | 0 | 1.00x | 53.58us | 53.41us | pass | tp measured | torch measured |  |
| std | ReduceKernels | 0 | 1.00x | 20.49us | 20.47us | pass | tp measured | torch measured |  |
| median | SelectKernels | 0 | 1.00x | 35.50us | 35.47us | pass | tp measured | torch measured |  |
| avg_pool3d_backward | ConvPoolKernels | 0 | 1.00x | 40.98us | 41.07us | pass | tp measured | torch measured |  |
| upsample_bicubic2d | ConvPoolKernels | 0 | 1.00x | 31.59us | 31.67us | pass | tp measured | torch measured |  |
| multilabel_margin_loss_forward | LossKernels | 4 | 1.00x | 27.45us | 27.55us | pass | tp measured | torch measured |  |
| _foreach_lerp.ScalarList | ForeachKernels | 0 | 1.01x | 35.71us | 36.02us | pass | tp measured | torch measured |  |
| _foreach_minimum.ScalarList | ForeachKernels | 0 | 1.01x | 37.31us | 37.66us | pass | tp measured | torch measured |  |
| _foreach_pow.Scalar | ForeachKernels | 0 | 1.01x | 27.30us | 27.58us | pass | tp measured | torch measured |  |
| kthvalue | SelectKernels | 0 | 1.01x | 28.49us | 28.79us | pass | tp measured | torch measured |  |
| sinc_ | UnaryKernels | 0 | 1.01x | 53.38us | 53.95us | pass | tp measured | torch measured |  |
| embedding_dense_backward | ConvPoolKernels | 5 | 1.01x | 21.12us | 21.35us | pass | tp measured | torch measured |  |
| inverse | MatmulKernels | 3 | 1.01x | 34.54us | 34.93us | pass | tp measured | torch measured |  |
| fill_diagonal_ | ShapeKernels | 0 | 1.01x | 26.94us | 27.32us | pass | tp measured | torch measured |  |
| hardtanh_ | ActivationKernels | 0 | 1.01x | 8.51us | 8.63us | pass | tp measured | torch measured |  |
| addr_ | BinaryKernels | 0 | 1.02x | 13.69us | 13.91us | pass | tp measured | torch measured |  |
| slogdet | MatmulKernels | 3 | 1.02x | 33.67us | 34.21us | pass | tp measured | torch measured |  |
| bucketize.Tensor | IndexKernels | 4 | 1.02x | 30.17us | 30.66us | pass | tp measured | torch measured |  |
| _foreach_sub.ScalarList | ForeachKernels | 0 | 1.02x | 39.11us | 39.79us | pass | tp measured | torch measured |  |
| _foreach_clamp_max.ScalarList | ForeachKernels | 0 | 1.02x | 37.90us | 38.58us | pass | tp measured | torch measured |  |
| diag_embed | ShapeKernels | 0 | 1.02x | 48.70us | 49.61us | pass | tp measured | torch measured |  |
| avg_pool3d | ConvPoolKernels | 0 | 1.02x | 36.69us | 37.39us | pass | tp measured | torch measured |  |
| _foreach_add.List | ForeachKernels | 0 | 1.02x | 30.97us | 31.62us | pass | tp measured | torch measured |  |
| frac_ | UnaryKernels | 0 | 1.02x | 13.56us | 13.89us | pass | tp measured | torch measured |  |
| conv3d | ConvPoolKernels | 0 | 1.02x | 38.72us | 39.68us | pass | tp measured | torch measured |  |
| bitwise_not_ | LogicalKernels | 0 | 1.03x | 23.83us | 24.45us | pass | tp measured | torch measured |  |
| std.dim | ReduceKernels | 0 | 1.03x | 20.41us | 20.99us | pass | tp measured | torch measured |  |
| index_fill_.int_Tensor | IndexKernels | 0 | 1.03x | 111.85us | 115.34us | pass | tp measured | torch measured |  |
| var.dim | ReduceKernels | 0 | 1.04x | 20.63us | 21.35us | pass | tp measured | torch measured |  |
| index_fill_.Tensor | IndexKernels | 0 | 1.04x | 111.37us | 115.49us | pass | tp measured | torch measured |  |
| _foreach_sub_.List | ForeachKernels | 0 | 1.04x | 20.32us | 21.08us | pass | tp measured | torch measured |  |
| cumulative_trapezoid | MiscKernels | 0 | 1.04x | 66.66us | 69.21us | pass | tp measured | torch measured |  |
| cumprod_ | IndexKernels | 0 | 1.04x | 26.99us | 28.08us | pass | tp measured | torch measured |  |
| __rshift__.Tensor | BinaryKernels | 0 | 1.04x | 28.25us | 29.39us | pass | tp measured | torch measured |  |
| upsample_trilinear3d_backward | ConvPoolKernels | 0 | 1.04x | 87.06us | 90.75us | pass | tp measured | torch measured |  |
| _foreach_sub.List | ForeachKernels | 0 | 1.04x | 29.71us | 30.98us | pass | tp measured | torch measured |  |
| scatter_.value | IndexKernels | 0 | 1.04x | 54.46us | 56.82us | pass | tp measured | torch measured |  |
| std_mean | ReduceKernels | 0 | 1.05x | 20.64us | 21.65us | pass | tp measured | torch measured |  |
| roll | ShapeKernels | 0 | 1.05x | 33.50us | 35.23us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact3d | ConvPoolKernels | 0 | 1.06x | 22.26us | 23.52us | pass | tp measured | torch measured |  |
| heaviside_ | BinaryKernels | 0 | 1.06x | 94.05us | 99.58us | pass | tp measured | torch measured |  |
| upsample_bicubic2d_backward | ConvPoolKernels | 0 | 1.06x | 25.47us | 26.99us | pass | tp measured | torch measured |  |
| margin_ranking_loss | LossKernels | 3 | 1.06x | 61.68us | 65.58us | pass | tp measured | torch measured |  |
| mul_.Tensor | BinaryKernels | 0 | 1.06x | 8.70us | 9.26us | pass | tp measured | torch measured |  |
| scatter.value | IndexKernels | 0 | 1.07x | 62.91us | 67.24us | pass | tp measured | torch measured |  |
| remainder.Scalar | BinaryKernels | 0 | 1.07x | 17.05us | 18.23us | pass | tp measured | torch measured |  |
| div_.Tensor | BinaryKernels | 0 | 1.07x | 8.70us | 9.32us | pass | tp measured | torch measured |  |
| upsample_bilinear2d_backward | ConvPoolKernels | 0 | 1.07x | 40.62us | 43.52us | pass | tp measured | torch measured |  |
| grid_sampler_3d | ConvPoolKernels | 0 | 1.07x | 20.54us | 22.05us | pass | tp measured | torch measured |  |
| searchsorted.Tensor | IndexKernels | 0 | 1.08x | 30.46us | 32.89us | pass | tp measured | torch measured |  |
| _foreach_clamp_max.Scalar | ForeachKernels | 0 | 1.08x | 31.03us | 33.59us | pass | tp measured | torch measured |  |
| _foreach_pow_.ScalarList | ForeachKernels | 0 | 1.08x | 29.09us | 31.56us | pass | tp measured | torch measured |  |
| _foreach_add_.List | ForeachKernels | 0 | 1.09x | 20.83us | 22.71us | pass | tp measured | torch measured |  |
| bitwise_xor_.Tensor | BinaryKernels | 0 | 1.10x | 8.56us | 9.39us | pass | tp measured | torch measured |  |
| _foreach_minimum.Scalar | ForeachKernels | 0 | 1.10x | 30.88us | 34.07us | pass | tp measured | torch measured |  |
| __lshift__.Tensor | BinaryKernels | 0 | 1.11x | 24.60us | 27.20us | pass | tp measured | torch measured |  |
| _foreach_clamp_max_.Scalar | ForeachKernels | 0 | 1.11x | 22.15us | 24.48us | pass | tp measured | torch measured |  |
| divide_.Tensor | BinaryKernels | 0 | 1.11x | 8.65us | 9.58us | pass | tp measured | torch measured |  |
| _foreach_pow.ScalarAndTensor | ForeachKernels | 0 | 1.11x | 32.19us | 35.69us | pass | tp measured | torch measured |  |
| native_batch_norm | NormalizationKernels | 0 | 1.12x | 23.01us | 25.70us | pass | tp measured | torch measured |  |
| poisson_nll_loss | LossKernels | 3 | 1.12x | 46.00us | 51.52us | pass | tp measured | torch measured |  |
| conv1d | ConvPoolKernels | 0 | 1.12x | 27.41us | 30.70us | pass | tp measured | torch measured |  |
| stack | ShapeKernels | 0 | 1.13x | 18.93us | 21.37us | pass | tp measured | torch measured |  |
| true_divide_.Tensor | BinaryKernels | 0 | 1.13x | 8.67us | 9.79us | pass | tp measured | torch measured |  |
| div.Tensor_mode | BinaryKernels | 0 | 1.13x | 16.76us | 18.99us | pass | tp measured | torch measured |  |
| _foreach_norm.Scalar | ForeachKernels | 0 | 1.13x | 33.33us | 37.77us | pass | tp measured | torch measured |  |
| conv_transpose1d | ConvPoolKernels | 0 | 1.13x | 27.07us | 30.70us | pass | tp measured | torch measured |  |
| rsub.Scalar | BinaryKernels | 0 | 1.14x | 16.39us | 18.64us | pass | tp measured | torch measured |  |
| leaky_relu_ | ActivationKernels | 0 | 1.15x | 7.61us | 8.79us | pass | tp measured | torch measured |  |
| bitwise_and_.Tensor | BinaryKernels | 0 | 1.16x | 7.85us | 9.07us | pass | tp measured | torch measured |  |
| add_.Tensor | BinaryKernels | 0 | 1.16x | 8.60us | 10.00us | pass | tp measured | torch measured |  |
| any | LogicalKernels | 0 | 1.16x | 13.76us | 16.01us | pass | tp measured | torch measured |  |
| l1_loss | LossKernels | 3 | 1.16x | 15.07us | 17.53us | pass | tp measured | torch measured |  |
| div.Scalar_mode | BinaryKernels | 0 | 1.17x | 16.57us | 19.45us | pass | tp measured | torch measured |  |
| gcd | IndexKernels | 1 | 1.18x | 17.64us | 20.83us | pass | tp measured | torch measured |  |
| conv2d | ConvPoolKernels | 0 | 1.18x | 27.79us | 32.85us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact2d_backward | ConvPoolKernels | 0 | 1.18x | 27.09us | 32.05us | pass | tp measured | torch measured |  |
| logsumexp | ReduceKernels | 0 | 1.19x | 46.76us | 55.45us | pass | tp measured | torch measured |  |
| _foreach_add.ScalarList | ForeachKernels | 0 | 1.19x | 33.03us | 39.26us | pass | tp measured | torch measured |  |
| scatter_add_ | IndexKernels | 0 | 1.19x | 42.12us | 50.10us | pass | tp measured | torch measured |  |
| bitwise_not | LogicalKernels | 0 | 1.19x | 23.68us | 28.27us | pass | tp measured | torch measured |  |
| atan2_ | BinaryKernels | 0 | 1.19x | 7.45us | 8.89us | pass | tp measured | torch measured |  |
| embedding_backward | ConvPoolKernels | 5 | 1.20x | 21.33us | 25.50us | pass | tp measured | torch measured |  |
| threshold_ | ActivationKernels | 0 | 1.20x | 8.65us | 10.40us | pass | tp measured | torch measured |  |
| divide.Tensor_mode | BinaryKernels | 0 | 1.20x | 15.91us | 19.14us | pass | tp measured | torch measured |  |
| remainder.Scalar_Tensor | BinaryKernels | 0 | 1.20x | 16.81us | 20.25us | pass | tp measured | torch measured |  |
| trapezoid | MiscKernels | 0 | 1.21x | 60.14us | 72.55us | pass | tp measured | torch measured |  |
| where.ScalarSelf | LogicalKernels | 0 | 1.21x | 23.08us | 28.04us | pass | tp measured | torch measured |  |
| convolution | ConvPoolKernels | 0 | 1.22x | 27.14us | 33.09us | pass | tp measured | torch measured |  |
| conv_transpose2d | ConvPoolKernels | 0 | 1.22x | 27.19us | 33.17us | pass | tp measured | torch measured |  |
| scatter.src | IndexKernels | 0 | 1.22x | 48.62us | 59.48us | pass | tp measured | torch measured |  |
| scatter_.src | IndexKernels | 0 | 1.22x | 40.90us | 50.07us | pass | tp measured | torch measured |  |
| all | LogicalKernels | 0 | 1.23x | 13.85us | 17.06us | pass | tp measured | torch measured |  |
| cummax | IndexKernels | 0 | 1.23x | 30.37us | 37.47us | pass | tp measured | torch measured |  |
| _foreach_lerp.Scalar | ForeachKernels | 0 | 1.24x | 32.42us | 40.13us | pass | tp measured | torch measured |  |
| trace | ShapeKernels | 0 | 1.24x | 14.05us | 17.43us | pass | tp measured | torch measured |  |
| aminmax | ReduceKernels | 0 | 1.24x | 18.52us | 22.98us | pass | tp measured | torch measured |  |
| where.self | LogicalKernels | 0 | 1.24x | 15.34us | 19.07us | pass | tp measured | torch measured |  |
| cumprod | IndexKernels | 0 | 1.24x | 27.07us | 33.67us | pass | tp measured | torch measured |  |
| _foreach_pow_.Scalar | ForeachKernels | 0 | 1.25x | 12.86us | 16.01us | pass | tp measured | torch measured |  |
| add_.Scalar | BinaryKernels | 0 | 1.25x | 8.54us | 10.65us | pass | tp measured | torch measured |  |
| arctanh_ | UnaryKernels | 0 | 1.25x | 7.28us | 9.09us | pass | tp measured | torch measured |  |
| add.Tensor | BinaryKernels | 0 | 1.25x | 14.23us | 17.80us | pass | tp measured | torch measured |  |
| unique_dim_consecutive | SelectKernels | 0 | 1.26x | 178.12us | 224.08us | pass | tp measured | torch measured |  |
| channel_shuffle | ShapeKernels | 3 | 1.26x | 12.12us | 15.25us | pass | tp measured | torch measured |  |
| arcsin_ | UnaryKernels | 0 | 1.26x | 7.48us | 9.44us | pass | tp measured | torch measured |  |
| divide.Scalar_mode | BinaryKernels | 0 | 1.27x | 16.50us | 20.92us | pass | tp measured | torch measured |  |
| logical_not_ | LogicalKernels | 0 | 1.27x | 7.58us | 9.64us | pass | tp measured | torch measured |  |
| bitwise_xor_.Scalar | BinaryKernels | 0 | 1.28x | 7.51us | 9.64us | pass | tp measured | torch measured |  |
| _foreach_add_.ScalarList | ForeachKernels | 0 | 1.29x | 22.90us | 29.48us | pass | tp measured | torch measured |  |
| addcmul | BinaryKernels | 0 | 1.29x | 13.69us | 17.73us | pass | tp measured | torch measured |  |
| _foreach_div.ScalarList | ForeachKernels | 0 | 1.30x | 30.26us | 39.23us | pass | tp measured | torch measured |  |
| arcsinh_ | UnaryKernels | 0 | 1.30x | 7.44us | 9.66us | pass | tp measured | torch measured |  |
| div.Tensor | BinaryKernels | 0 | 1.30x | 13.18us | 17.13us | pass | tp measured | torch measured |  |
| arccosh_ | UnaryKernels | 0 | 1.30x | 7.29us | 9.48us | pass | tp measured | torch measured |  |
| where.ScalarOther | LogicalKernels | 0 | 1.30x | 22.58us | 29.35us | pass | tp measured | torch measured |  |
| clamp_min_.Tensor | BinaryKernels | 0 | 1.30x | 7.51us | 9.78us | pass | tp measured | torch measured |  |
| remainder_.Tensor | BinaryKernels | 0 | 1.31x | 8.40us | 10.98us | pass | tp measured | torch measured |  |
| fmod_.Tensor | BinaryKernels | 0 | 1.31x | 8.37us | 10.96us | pass | tp measured | torch measured |  |
| zero_ | CopyKernels | 0 | 1.31x | 7.21us | 9.45us | pass | tp measured | torch measured |  |
| isnan | LogicalKernels | 0 | 1.31x | 14.10us | 18.50us | pass | tp measured | torch measured |  |
| true_divide_.Scalar | BinaryKernels | 0 | 1.31x | 8.57us | 11.26us | pass | tp measured | torch measured |  |
| pow_.Tensor | BinaryKernels | 0 | 1.32x | 8.60us | 11.37us | pass | tp measured | torch measured |  |
| divide_.Scalar | BinaryKernels | 0 | 1.32x | 8.62us | 11.39us | pass | tp measured | torch measured |  |
| addmm_ | MatmulKernels | 0 | 1.32x | 13.80us | 18.25us | pass | tp measured | torch measured |  |
| clamp_max_.Tensor | BinaryKernels | 0 | 1.32x | 7.37us | 9.76us | pass | tp measured | torch measured |  |
| fake_quantize_per_tensor_affine_cachemask_backward | FakeQuantKernels | 0 | 1.33x | 14.43us | 19.20us | pass | tp measured | torch measured |  |
| sub_.Tensor | BinaryKernels | 0 | 1.34x | 8.42us | 11.28us | pass | tp measured | torch measured |  |
| _foreach_mul.ScalarList | ForeachKernels | 0 | 1.34x | 28.83us | 38.70us | pass | tp measured | torch measured |  |
| var_mean | ReduceKernels | 0 | 1.34x | 20.38us | 27.38us | pass | tp measured | torch measured |  |
| frac | UnaryKernels | 0 | 1.35x | 13.60us | 18.30us | pass | tp measured | torch measured |  |
| addcdiv | BinaryKernels | 0 | 1.35x | 13.32us | 17.99us | pass | tp measured | torch measured |  |
| sub.Tensor | BinaryKernels | 0 | 1.35x | 13.83us | 18.69us | pass | tp measured | torch measured |  |
| fake_quantize_per_channel_affine_cachemask_backward | FakeQuantKernels | 0 | 1.36x | 14.42us | 19.58us | pass | tp measured | torch measured |  |
| max.dim | ReduceKernels | 0 | 1.37x | 16.06us | 21.98us | pass | tp measured | torch measured |  |
| arctan_ | UnaryKernels | 0 | 1.37x | 7.13us | 9.75us | pass | tp measured | torch measured |  |
| logical_and_ | LogicalKernels | 0 | 1.38x | 7.77us | 10.70us | pass | tp measured | torch measured |  |
| true_divide.Tensor | BinaryKernels | 0 | 1.38x | 12.49us | 17.21us | pass | tp measured | torch measured |  |
| _foreach_max | ForeachKernels | 0 | 1.38x | 26.27us | 36.21us | pass | tp measured | torch measured |  |
| asinh_ | UnaryKernels | 0 | 1.38x | 7.41us | 10.24us | pass | tp measured | torch measured |  |
| div_.Scalar | BinaryKernels | 0 | 1.38x | 7.45us | 10.30us | pass | tp measured | torch measured |  |
| rsub.Tensor | BinaryKernels | 0 | 1.38x | 12.68us | 17.54us | pass | tp measured | torch measured |  |
| mul.Tensor | BinaryKernels | 0 | 1.39x | 13.25us | 18.37us | pass | tp measured | torch measured |  |
| pairwise_distance | ReduceKernels | 0 | 1.39x | 25.69us | 35.64us | pass | tp measured | torch measured |  |
| addr | BinaryKernels | 0 | 1.39x | 13.71us | 19.11us | pass | tp measured | torch measured |  |
| log1p_ | UnaryKernels | 0 | 1.40x | 7.28us | 10.20us | pass | tp measured | torch measured |  |
| addcmul_ | BinaryKernels | 0 | 1.40x | 8.52us | 11.94us | pass | tp measured | torch measured |  |
| _foreach_sqrt | ForeachKernels | 0 | 1.40x | 24.13us | 33.82us | pass | tp measured | torch measured |  |
| div.Scalar | BinaryKernels | 0 | 1.40x | 12.00us | 16.83us | pass | tp measured | torch measured |  |
| min.dim | ReduceKernels | 0 | 1.40x | 16.08us | 22.56us | pass | tp measured | torch measured |  |
| true_divide.Scalar | BinaryKernels | 0 | 1.41x | 11.96us | 16.81us | pass | tp measured | torch measured |  |
| hardtanh_backward | ActivationKernels | 0 | 1.41x | 21.62us | 30.41us | pass | tp measured | torch measured |  |
| clamp.Tensor | BinaryKernels | 0 | 1.41x | 12.81us | 18.01us | pass | tp measured | torch measured |  |
| maximum | BinaryKernels | 0 | 1.41x | 11.84us | 16.66us | pass | tp measured | torch measured |  |
| any.dim | LogicalKernels | 0 | 1.41x | 13.82us | 19.47us | pass | tp measured | torch measured |  |
| cosh_ | UnaryKernels | 0 | 1.41x | 7.42us | 10.49us | pass | tp measured | torch measured |  |
| bitwise_and_.Scalar | BinaryKernels | 0 | 1.41x | 7.65us | 10.82us | pass | tp measured | torch measured |  |
| all.dim | LogicalKernels | 0 | 1.41x | 13.79us | 19.51us | pass | tp measured | torch measured |  |
| addmm | MatmulKernels | 0 | 1.42x | 13.89us | 19.68us | pass | tp measured | torch measured |  |
| cat | IndexKernels | 0 | 1.42x | 15.32us | 21.72us | pass | tp measured | torch measured |  |
| fmod.Tensor | BinaryKernels | 0 | 1.42x | 11.59us | 16.45us | pass | tp measured | torch measured |  |
| where.Scalar | LogicalKernels | 0 | 1.42x | 24.78us | 35.18us | pass | tp measured | torch measured |  |
| silu_ | UnaryKernels | 0 | 1.42x | 7.13us | 10.13us | pass | tp measured | torch measured |  |
| sub.Scalar | BinaryKernels | 0 | 1.42x | 12.94us | 18.43us | pass | tp measured | torch measured |  |
| exp2_ | UnaryKernels | 0 | 1.43x | 7.20us | 10.30us | pass | tp measured | torch measured |  |
| atanh_ | UnaryKernels | 0 | 1.43x | 7.46us | 10.68us | pass | tp measured | torch measured |  |
| sum | ReduceKernels | 0 | 1.44x | 13.99us | 20.18us | pass | tp measured | torch measured |  |
| mul.Scalar | BinaryKernels | 0 | 1.44x | 12.33us | 17.81us | pass | tp measured | torch measured |  |
| divide.Tensor | BinaryKernels | 0 | 1.44x | 13.00us | 18.78us | pass | tp measured | torch measured |  |
| round_ | UnaryKernels | 0 | 1.45x | 7.19us | 10.39us | pass | tp measured | torch measured |  |
| multiply_.Tensor | BinaryKernels | 0 | 1.45x | 8.60us | 12.44us | pass | tp measured | torch measured |  |
| sub_.Scalar | BinaryKernels | 0 | 1.45x | 8.49us | 12.28us | pass | tp measured | torch measured |  |
| acos_ | UnaryKernels | 0 | 1.45x | 7.48us | 10.84us | pass | tp measured | torch measured |  |
| sinh_ | UnaryKernels | 0 | 1.45x | 7.39us | 10.71us | pass | tp measured | torch measured |  |
| add.Scalar | BinaryKernels | 0 | 1.45x | 12.07us | 17.53us | pass | tp measured | torch measured |  |
| floor_ | UnaryKernels | 0 | 1.46x | 7.13us | 10.39us | pass | tp measured | torch measured |  |
| clamp_max.Tensor | BinaryKernels | 0 | 1.46x | 11.89us | 17.36us | pass | tp measured | torch measured |  |
| cumsum | IndexKernels | 0 | 1.46x | 14.20us | 20.77us | pass | tp measured | torch measured |  |
| log10_ | UnaryKernels | 0 | 1.46x | 7.24us | 10.60us | pass | tp measured | torch measured |  |
| pow.Tensor_Tensor | BinaryKernels | 0 | 1.47x | 11.94us | 17.51us | pass | tp measured | torch measured |  |
| erf_ | UnaryKernels | 0 | 1.48x | 7.28us | 10.78us | pass | tp measured | torch measured |  |
| mul_.Scalar | BinaryKernels | 0 | 1.48x | 7.52us | 11.13us | pass | tp measured | torch measured |  |
| divide.Scalar | BinaryKernels | 0 | 1.48x | 12.08us | 17.92us | pass | tp measured | torch measured |  |
| expm1_ | UnaryKernels | 0 | 1.49x | 7.18us | 10.67us | pass | tp measured | torch measured |  |
| _foreach_neg | ForeachKernels | 0 | 1.50x | 23.38us | 34.97us | pass | tp measured | torch measured |  |
| acosh_ | UnaryKernels | 0 | 1.50x | 7.13us | 10.67us | pass | tp measured | torch measured |  |
| dist | ReduceKernels | 0 | 1.50x | 18.48us | 27.69us | pass | tp measured | torch measured |  |
| clamp_max_ | BinaryKernels | 0 | 1.50x | 7.34us | 11.01us | pass | tp measured | torch measured |  |
| _aminmax | ReduceKernels | 0 | 1.50x | 14.12us | 21.18us | pass | tp measured | torch measured |  |
| exp_ | UnaryKernels | 0 | 1.50x | 7.38us | 11.07us | pass | tp measured | torch measured |  |
| clamp_min.Tensor | BinaryKernels | 0 | 1.50x | 11.88us | 17.86us | pass | tp measured | torch measured |  |
| bitwise_xor.Tensor | BinaryKernels | 0 | 1.50x | 11.05us | 16.62us | pass | tp measured | torch measured |  |
| clamp_.Tensor | BinaryKernels | 0 | 1.51x | 8.40us | 12.66us | pass | tp measured | torch measured |  |
| addcdiv_ | BinaryKernels | 0 | 1.51x | 8.67us | 13.07us | pass | tp measured | torch measured |  |
| erfc_ | UnaryKernels | 0 | 1.51x | 7.25us | 10.93us | pass | tp measured | torch measured |  |
| logical_or | LogicalKernels | 0 | 1.51x | 12.00us | 18.17us | pass | tp measured | torch measured |  |
| log2_ | UnaryKernels | 0 | 1.52x | 7.04us | 10.71us | pass | tp measured | torch measured |  |
| sum.dim_IntList | ReduceKernels | 0 | 1.52x | 15.08us | 22.96us | pass | tp measured | torch measured |  |
| atan_ | UnaryKernels | 0 | 1.52x | 7.25us | 11.06us | pass | tp measured | torch measured |  |
| tanh_ | UnaryKernels | 0 | 1.53x | 7.28us | 11.12us | pass | tp measured | torch measured |  |
| log_ | UnaryKernels | 0 | 1.53x | 7.23us | 11.08us | pass | tp measured | torch measured |  |
| asin_ | UnaryKernels | 0 | 1.53x | 7.41us | 11.35us | pass | tp measured | torch measured |  |
| subtract.Tensor | BinaryKernels | 0 | 1.54x | 13.04us | 20.07us | pass | tp measured | torch measured |  |
| logical_and | LogicalKernels | 0 | 1.54x | 11.77us | 18.13us | pass | tp measured | torch measured |  |
| logical_xor | LogicalKernels | 0 | 1.54x | 11.89us | 18.31us | pass | tp measured | torch measured |  |
| sort | IndexKernels | 0 | 1.54x | 14.61us | 22.52us | pass | tp measured | torch measured |  |
| erfinv_ | UnaryKernels | 0 | 1.54x | 7.24us | 11.17us | pass | tp measured | torch measured |  |
| _prelu_kernel | ActivationKernels | 0 | 1.54x | 11.76us | 18.15us | pass | tp measured | torch measured |  |
| copysign.Tensor | BinaryKernels | 0 | 1.54x | 71.08us | 109.77us | pass | tp measured | torch measured |  |
| atan2 | BinaryKernels | 0 | 1.55x | 11.22us | 17.37us | pass | tp measured | torch measured |  |
| bucketize.Scalar | IndexKernels | 4 | 1.55x | 30.05us | 46.54us | pass | tp measured | torch measured |  |
| nan_to_num_ | UnaryKernels | 0 | 1.55x | 7.18us | 11.16us | pass | tp measured | torch measured |  |
| logical_xor_ | LogicalKernels | 0 | 1.55x | 7.63us | 11.86us | pass | tp measured | torch measured |  |
| multiply.Tensor | BinaryKernels | 0 | 1.56x | 12.41us | 19.33us | pass | tp measured | torch measured |  |
| lerp.Tensor | BinaryKernels | 3 | 1.56x | 11.80us | 18.41us | pass | tp measured | torch measured |  |
| concat | IndexKernels | 0 | 1.56x | 14.28us | 22.29us | pass | tp measured | torch measured |  |
| arctan2_ | BinaryKernels | 0 | 1.56x | 7.41us | 11.58us | pass | tp measured | torch measured |  |
| xlogy_.Scalar_Other | BinaryKernels | 0 | 1.56x | 7.64us | 11.94us | pass | tp measured | torch measured |  |
| lerp_.Tensor | BinaryKernels | 3 | 1.57x | 7.68us | 12.05us | pass | tp measured | torch measured |  |
| sin_ | UnaryKernels | 0 | 1.57x | 7.30us | 11.44us | pass | tp measured | torch measured |  |
| logaddexp | BinaryKernels | 0 | 1.57x | 11.26us | 17.68us | pass | tp measured | torch measured |  |
| gt.Tensor | BinaryKernels | 0 | 1.57x | 10.41us | 16.39us | pass | tp measured | torch measured |  |
| sqrt_ | UnaryKernels | 0 | 1.58x | 7.17us | 11.30us | pass | tp measured | torch measured |  |
| _foreach_add.Scalar | ForeachKernels | 0 | 1.58x | 18.34us | 28.91us | pass | tp measured | torch measured |  |
| _foreach_sub_.Scalar | ForeachKernels | 0 | 1.58x | 11.02us | 17.40us | pass | tp measured | torch measured |  |
| le.Tensor | BinaryKernels | 0 | 1.58x | 10.40us | 16.43us | pass | tp measured | torch measured |  |
| reciprocal_ | UnaryKernels | 0 | 1.58x | 6.98us | 11.04us | pass | tp measured | torch measured |  |
| argsort | IndexKernels | 0 | 1.58x | 14.40us | 22.77us | pass | tp measured | torch measured |  |
| relu_ | UnaryKernels | 0 | 1.58x | 7.25us | 11.49us | pass | tp measured | torch measured |  |
| lerp | BinaryKernels | 0 | 1.58x | 11.73us | 18.58us | pass | tp measured | torch measured |  |
| logaddexp2 | BinaryKernels | 0 | 1.59x | 11.12us | 17.65us | pass | tp measured | torch measured |  |
| eq.Tensor | BinaryKernels | 0 | 1.59x | 10.20us | 16.22us | pass | tp measured | torch measured |  |
| rsqrt_ | UnaryKernels | 0 | 1.60x | 7.07us | 11.29us | pass | tp measured | torch measured |  |
| sigmoid_ | UnaryKernels | 0 | 1.60x | 7.12us | 11.36us | pass | tp measured | torch measured |  |
| concatenate | IndexKernels | 0 | 1.60x | 13.88us | 22.23us | pass | tp measured | torch measured |  |
| subtract_.Scalar | BinaryKernels | 0 | 1.60x | 8.39us | 13.45us | pass | tp measured | torch measured |  |
| _foreach_sub.Scalar | ForeachKernels | 0 | 1.61x | 17.83us | 28.65us | pass | tp measured | torch measured |  |
| minimum | BinaryKernels | 0 | 1.61x | 11.64us | 18.76us | pass | tp measured | torch measured |  |
| ne.Tensor | BinaryKernels | 0 | 1.61x | 10.35us | 16.68us | pass | tp measured | torch measured |  |
| arccos_ | UnaryKernels | 0 | 1.61x | 7.29us | 11.75us | pass | tp measured | torch measured |  |
| logical_not | LogicalKernels | 0 | 1.62x | 10.65us | 17.20us | pass | tp measured | torch measured |  |
| _aminmax.dim | ReduceKernels | 0 | 1.62x | 14.14us | 22.85us | pass | tp measured | torch measured |  |
| clamp_min_ | BinaryKernels | 0 | 1.62x | 7.47us | 12.11us | pass | tp measured | torch measured |  |
| xlogy_.Tensor | BinaryKernels | 0 | 1.62x | 7.62us | 12.35us | pass | tp measured | torch measured |  |
| scatter_add | IndexKernels | 0 | 1.62x | 48.40us | 78.46us | pass | tp measured | torch measured |  |
| bitwise_and.Tensor | BinaryKernels | 0 | 1.62x | 10.17us | 16.50us | pass | tp measured | torch measured |  |
| trunc_ | UnaryKernels | 0 | 1.63x | 7.26us | 11.80us | pass | tp measured | torch measured |  |
| lt.Tensor | BinaryKernels | 0 | 1.63x | 10.25us | 16.67us | pass | tp measured | torch measured |  |
| xlogy_ | BinaryKernels | 0 | 1.63x | 7.54us | 12.27us | pass | tp measured | torch measured |  |
| ceil_ | UnaryKernels | 0 | 1.63x | 7.23us | 11.77us | pass | tp measured | torch measured |  |
| tanh | UnaryKernels | 0 | 1.63x | 10.05us | 16.42us | pass | tp measured | torch measured |  |
| sign_ | UnaryKernels | 0 | 1.63x | 7.28us | 11.91us | pass | tp measured | torch measured |  |
| searchsorted.Scalar | IndexKernels | 0 | 1.63x | 30.22us | 49.41us | pass | tp measured | torch measured |  |
| ge.Tensor | BinaryKernels | 0 | 1.64x | 10.59us | 17.40us | pass | tp measured | torch measured |  |
| bitwise_or.Tensor | BinaryKernels | 0 | 1.64x | 10.03us | 16.49us | pass | tp measured | torch measured |  |
| bitwise_xor.Scalar | BinaryKernels | 0 | 1.64x | 10.29us | 16.92us | pass | tp measured | torch measured |  |
| subtract.Scalar | BinaryKernels | 0 | 1.65x | 12.34us | 20.31us | pass | tp measured | torch measured |  |
| exp | UnaryKernels | 0 | 1.65x | 11.21us | 18.47us | pass | tp measured | torch measured |  |
| cos_ | UnaryKernels | 0 | 1.65x | 7.20us | 11.86us | pass | tp measured | torch measured |  |
| tan_ | UnaryKernels | 0 | 1.65x | 7.06us | 11.66us | pass | tp measured | torch measured |  |
| _upsample_nearest_exact1d | ConvPoolKernels | 0 | 1.65x | 21.81us | 36.00us | pass | tp measured | torch measured |  |
| pow.Tensor_Scalar | BinaryKernels | 0 | 1.65x | 10.76us | 17.76us | pass | tp measured | torch measured |  |
| remainder.Tensor | BinaryKernels | 0 | 1.65x | 11.22us | 18.54us | pass | tp measured | torch measured |  |
| log | UnaryKernels | 0 | 1.66x | 10.90us | 18.11us | pass | tp measured | torch measured |  |
| triu_ | ShapeKernels | 0 | 1.66x | 7.56us | 12.57us | pass | tp measured | torch measured |  |
| diagflat | ShapeKernels | 0 | 1.66x | 16.67us | 27.73us | pass | tp measured | torch measured |  |
| _foreach_clamp_min_.ScalarList | ForeachKernels | 0 | 1.66x | 17.61us | 29.30us | pass | tp measured | torch measured |  |
| _foreach_div_.ScalarList | ForeachKernels | 0 | 1.66x | 17.64us | 29.34us | pass | tp measured | torch measured |  |
| clamp_max | BinaryKernels | 0 | 1.67x | 10.73us | 17.87us | pass | tp measured | torch measured |  |
| lerp_.Scalar | BinaryKernels | 0 | 1.67x | 7.56us | 12.60us | pass | tp measured | torch measured |  |
| rrelu_with_noise_backward | ActivationKernels | 0 | 1.67x | 12.82us | 21.39us | pass | tp measured | torch measured |  |
| floor_divide_.Tensor | BinaryKernels | 0 | 1.67x | 7.34us | 12.25us | pass | tp measured | torch measured |  |
| softplus | ActivationKernels | 0 | 1.67x | 11.44us | 19.10us | pass | tp measured | torch measured |  |
| square | UnaryKernels | 0 | 1.67x | 11.60us | 19.40us | pass | tp measured | torch measured |  |
| bitwise_and.Scalar | BinaryKernels | 0 | 1.67x | 10.03us | 16.78us | pass | tp measured | torch measured |  |
| masked_fill_ | LogicalKernels | 0 | 1.68x | 7.86us | 13.17us | pass | tp measured | torch measured |  |
| sort.stable | IndexKernels | 0 | 1.68x | 14.78us | 24.83us | pass | tp measured | torch measured |  |
| xlogy | BinaryKernels | 0 | 1.68x | 11.43us | 19.21us | pass | tp measured | torch measured |  |
| celu | ActivationKernels | 0 | 1.69x | 10.41us | 17.54us | pass | tp measured | torch measured |  |
| multiply.Scalar | BinaryKernels | 0 | 1.69x | 11.61us | 19.61us | pass | tp measured | torch measured |  |
| clamp_min | BinaryKernels | 0 | 1.69x | 10.74us | 18.14us | pass | tp measured | torch measured |  |
| bitwise_or.Scalar | BinaryKernels | 0 | 1.69x | 9.94us | 16.79us | pass | tp measured | torch measured |  |
| _foreach_lerp_.Scalar | ForeachKernels | 0 | 1.70x | 18.04us | 30.58us | pass | tp measured | torch measured |  |
| _foreach_mul_.ScalarList | ForeachKernels | 0 | 1.70x | 17.15us | 29.17us | pass | tp measured | torch measured |  |
| bitwise_or_.Tensor | BinaryKernels | 0 | 1.70x | 8.58us | 14.62us | pass | tp measured | torch measured |  |
| argmax | IndexKernels | 0 | 1.71x | 14.13us | 24.09us | pass | tp measured | torch measured |  |
| logical_or_ | LogicalKernels | 0 | 1.71x | 7.43us | 12.68us | pass | tp measured | torch measured |  |
| abs_ | UnaryKernels | 0 | 1.71x | 7.35us | 12.56us | pass | tp measured | torch measured |  |
| _foreach_maximum_.ScalarList | ForeachKernels | 0 | 1.71x | 16.98us | 29.05us | pass | tp measured | torch measured |  |
| neg | UnaryKernels | 0 | 1.71x | 10.00us | 17.14us | pass | tp measured | torch measured |  |
| sinh | UnaryKernels | 0 | 1.72x | 10.21us | 17.52us | pass | tp measured | torch measured |  |
| le.Scalar | BinaryKernels | 0 | 1.72x | 10.21us | 17.58us | pass | tp measured | torch measured |  |
| elu | ActivationKernels | 0 | 1.72x | 10.98us | 18.94us | pass | tp measured | torch measured |  |
| trunc | UnaryKernels | 0 | 1.73x | 10.25us | 17.69us | pass | tp measured | torch measured |  |
| ne.Scalar | BinaryKernels | 0 | 1.73x | 10.07us | 17.44us | pass | tp measured | torch measured |  |
| tril_ | ShapeKernels | 0 | 1.73x | 7.47us | 12.93us | pass | tp measured | torch measured |  |
| xlogy.Tensor | BinaryKernels | 0 | 1.73x | 11.15us | 19.32us | pass | tp measured | torch measured |  |
| eq.Scalar | BinaryKernels | 0 | 1.73x | 9.79us | 16.96us | pass | tp measured | torch measured |  |
| lt.Scalar | BinaryKernels | 0 | 1.73x | 10.06us | 17.46us | pass | tp measured | torch measured |  |
| sigmoid | UnaryKernels | 0 | 1.74x | 10.12us | 17.56us | pass | tp measured | torch measured |  |
| erf | UnaryKernels | 0 | 1.74x | 10.16us | 17.65us | pass | tp measured | torch measured |  |
| leaky_relu_backward | ActivationKernels | 0 | 1.74x | 11.62us | 20.20us | pass | tp measured | torch measured |  |
| negative_ | UnaryKernels | 0 | 1.74x | 7.35us | 12.82us | pass | tp measured | torch measured |  |
| relu | UnaryKernels | 0 | 1.74x | 9.97us | 17.39us | pass | tp measured | torch measured |  |
| subtract_.Tensor | BinaryKernels | 0 | 1.75x | 8.49us | 14.83us | pass | tp measured | torch measured |  |
| expm1 | UnaryKernels | 0 | 1.75x | 10.01us | 17.47us | pass | tp measured | torch measured |  |
| floor | UnaryKernels | 0 | 1.75x | 10.08us | 17.62us | pass | tp measured | torch measured |  |
| hardshrink | ActivationKernels | 0 | 1.75x | 10.49us | 18.36us | pass | tp measured | torch measured |  |
| cos | UnaryKernels | 0 | 1.75x | 10.02us | 17.55us | pass | tp measured | torch measured |  |
| neg_ | UnaryKernels | 0 | 1.75x | 7.32us | 12.83us | pass | tp measured | torch measured |  |
| sin | UnaryKernels | 0 | 1.75x | 9.91us | 17.37us | pass | tp measured | torch measured |  |
| gt.Scalar | BinaryKernels | 0 | 1.75x | 10.05us | 17.64us | pass | tp measured | torch measured |  |
| masked_fill_.Scalar | LogicalKernels | 0 | 1.76x | 7.92us | 13.94us | pass | tp measured | torch measured |  |
| elu_backward | ActivationKernels | 0 | 1.76x | 12.23us | 21.52us | pass | tp measured | torch measured |  |
| leaky_relu | ActivationKernels | 0 | 1.76x | 10.80us | 19.03us | pass | tp measured | torch measured |  |
| fill_.Scalar | CopyKernels | 0 | 1.77x | 7.70us | 13.61us | pass | tp measured | torch measured |  |
| im2col | ShapeKernels | 3 | 1.77x | 13.15us | 23.27us | pass | tp measured | torch measured |  |
| hardsigmoid | ActivationKernels | 0 | 1.77x | 9.95us | 17.61us | pass | tp measured | torch measured |  |
| erfc | UnaryKernels | 0 | 1.77x | 9.86us | 17.46us | pass | tp measured | torch measured |  |
| _foreach_clamp_max_.ScalarList | ForeachKernels | 0 | 1.78x | 16.37us | 29.10us | pass | tp measured | torch measured |  |
| softshrink_backward | ActivationKernels | 0 | 1.78x | 10.90us | 19.38us | pass | tp measured | torch measured |  |
| sqrt | UnaryKernels | 0 | 1.78x | 10.28us | 18.28us | pass | tp measured | torch measured |  |
| cosh | UnaryKernels | 0 | 1.78x | 9.86us | 17.53us | pass | tp measured | torch measured |  |
| ge.Scalar | BinaryKernels | 0 | 1.78x | 9.88us | 17.59us | pass | tp measured | torch measured |  |
| _foreach_neg_ | ForeachKernels | 0 | 1.78x | 14.52us | 25.86us | pass | tp measured | torch measured |  |
| rsqrt | UnaryKernels | 0 | 1.78x | 10.06us | 17.93us | pass | tp measured | torch measured |  |
| round | UnaryKernels | 0 | 1.79x | 9.68us | 17.30us | pass | tp measured | torch measured |  |
| floor_divide | BinaryKernels | 0 | 1.79x | 9.71us | 17.40us | pass | tp measured | torch measured |  |
| multiply_.Scalar | BinaryKernels | 0 | 1.79x | 7.64us | 13.71us | pass | tp measured | torch measured |  |
| log2 | UnaryKernels | 0 | 1.80x | 9.71us | 17.43us | pass | tp measured | torch measured |  |
| log1p | UnaryKernels | 0 | 1.80x | 9.66us | 17.39us | pass | tp measured | torch measured |  |
| silu | UnaryKernels | 0 | 1.81x | 9.37us | 16.94us | pass | tp measured | torch measured |  |
| absolute_ | UnaryKernels | 0 | 1.81x | 7.34us | 13.30us | pass | tp measured | torch measured |  |
| pow.Scalar | BinaryKernels | 0 | 1.82x | 10.05us | 18.25us | pass | tp measured | torch measured |  |
| _foreach_sqrt_ | ForeachKernels | 0 | 1.82x | 14.30us | 26.00us | pass | tp measured | torch measured |  |
| hardshrink_backward | ActivationKernels | 0 | 1.82x | 10.47us | 19.06us | pass | tp measured | torch measured |  |
| ceil | UnaryKernels | 0 | 1.82x | 9.57us | 17.47us | pass | tp measured | torch measured |  |
| pow_.Scalar | BinaryKernels | 0 | 1.83x | 8.65us | 15.78us | pass | tp measured | torch measured |  |
| negative | UnaryKernels | 0 | 1.83x | 9.93us | 18.18us | pass | tp measured | torch measured |  |
| atan | UnaryKernels | 0 | 1.84x | 9.50us | 17.46us | pass | tp measured | torch measured |  |
| abs | UnaryKernels | 0 | 1.84x | 9.77us | 17.98us | pass | tp measured | torch measured |  |
| asinh | UnaryKernels | 0 | 1.84x | 9.45us | 17.43us | pass | tp measured | torch measured |  |
| log10 | UnaryKernels | 0 | 1.85x | 9.48us | 17.57us | pass | tp measured | torch measured |  |
| hardtanh | ActivationKernels | 0 | 1.85x | 9.71us | 18.00us | pass | tp measured | torch measured |  |
| tan | UnaryKernels | 0 | 1.86x | 9.36us | 17.41us | pass | tp measured | torch measured |  |
| triu | ShapeKernels | 0 | 1.86x | 10.19us | 18.96us | pass | tp measured | torch measured |  |
| softshrink | ActivationKernels | 0 | 1.87x | 9.78us | 18.27us | pass | tp measured | torch measured |  |
| atanh | UnaryKernels | 0 | 1.87x | 9.39us | 17.54us | pass | tp measured | torch measured |  |
| square_ | UnaryKernels | 0 | 1.87x | 7.69us | 14.39us | pass | tp measured | torch measured |  |
| acos | UnaryKernels | 0 | 1.87x | 9.36us | 17.52us | pass | tp measured | torch measured |  |
| _foreach_zero_ | ForeachKernels | 0 | 1.88x | 13.12us | 24.70us | pass | tp measured | torch measured |  |
| is_pinned | ShapeKernels | 0 | 1.88x | 1.19us | 2.25us | pass | tp measured | torch measured |  |
| sgn | UnaryKernels | 0 | 1.89x | 9.24us | 17.46us | pass | tp measured | torch measured |  |
| vander | ShapeKernels | 4 | 1.90x | 15.99us | 30.31us | pass | tp measured | torch measured |  |
| _foreach_minimum_.ScalarList | ForeachKernels | 0 | 1.90x | 15.52us | 29.55us | pass | tp measured | torch measured |  |
| asin | UnaryKernels | 0 | 1.91x | 9.16us | 17.47us | pass | tp measured | torch measured |  |
| hardsigmoid_backward | ActivationKernels | 0 | 1.91x | 9.47us | 18.05us | pass | tp measured | torch measured |  |
| _foreach_add_.Scalar | ForeachKernels | 0 | 1.91x | 9.25us | 17.66us | pass | tp measured | torch measured |  |
| tanh_backward | UnaryKernels | 0 | 1.92x | 9.60us | 18.46us | pass | tp measured | torch measured |  |
| deg2rad_ | UnaryKernels | 0 | 1.92x | 7.49us | 14.42us | pass | tp measured | torch measured |  |
| acosh | UnaryKernels | 0 | 1.93x | 9.11us | 17.54us | pass | tp measured | torch measured |  |
| sigmoid_backward | UnaryKernels | 0 | 1.93x | 9.28us | 17.88us | pass | tp measured | torch measured |  |
| relu6 | ActivationKernels | 0 | 1.93x | 8.92us | 17.17us | pass | tp measured | torch measured |  |
| mish | ActivationKernels | 0 | 1.93x | 9.88us | 19.08us | pass | tp measured | torch measured |  |
| erfinv | UnaryKernels | 0 | 1.93x | 8.99us | 17.39us | pass | tp measured | torch measured |  |
| hardswish | ActivationKernels | 0 | 1.94x | 9.43us | 18.28us | pass | tp measured | torch measured |  |
| softplus_backward | ActivationKernels | 0 | 1.94x | 12.02us | 23.34us | pass | tp measured | torch measured |  |
| renorm | NormalizationKernels | 0 | 1.95x | 24.83us | 48.41us | pass | tp measured | torch measured |  |
| selu | ActivationKernels | 0 | 1.95x | 9.16us | 17.91us | pass | tp measured | torch measured |  |
| softmax | ReduceKernels | 0 | 1.97x | 11.31us | 22.25us | pass | tp measured | torch measured |  |
| tril | ShapeKernels | 0 | 1.98x | 9.53us | 18.87us | pass | tp measured | torch measured |  |
| gather | IndexKernels | 0 | 1.98x | 10.12us | 20.07us | pass | tp measured | torch measured |  |
| masked_scatter_ | LogicalKernels | 0 | 1.99x | 8.30us | 16.56us | pass | tp measured | torch measured |  |
| bitwise_or_.Scalar | BinaryKernels | 0 | 1.99x | 8.64us | 17.22us | pass | tp measured | torch measured |  |
| flip | ShapeKernels | 0 | 1.99x | 9.85us | 19.64us | pass | tp measured | torch measured |  |
| threshold | ActivationKernels | 0 | 2.00x | 9.56us | 19.12us | pass | tp measured | torch measured |  |
| log_sigmoid | ActivationKernels | 0 | 2.01x | 9.63us | 19.37us | pass | tp measured | torch measured |  |
| isposinf | LogicalKernels | 0 | 2.01x | 9.77us | 19.67us | pass | tp measured | torch measured |  |
| reciprocal | UnaryKernels | 0 | 2.02x | 8.71us | 17.58us | pass | tp measured | torch measured |  |
| less.Tensor | BinaryKernels | 0 | 2.03x | 8.73us | 17.69us | pass | tp measured | torch measured |  |
| less_equal.Tensor | BinaryKernels | 0 | 2.03x | 8.65us | 17.54us | pass | tp measured | torch measured |  |
| threshold_backward | UnaryKernels | 0 | 2.03x | 9.56us | 19.43us | pass | tp measured | torch measured |  |
| rad2deg_ | UnaryKernels | 0 | 2.04x | 7.47us | 15.21us | pass | tp measured | torch measured |  |
| nan_to_num | UnaryKernels | 0 | 2.05x | 8.73us | 17.90us | pass | tp measured | torch measured |  |
| not_equal.Tensor | BinaryKernels | 0 | 2.05x | 8.60us | 17.66us | pass | tp measured | torch measured |  |
| gelu_ | UnaryKernels | 0 | 2.06x | 7.37us | 15.16us | pass | tp measured | torch measured |  |
| less_equal.Scalar | BinaryKernels | 0 | 2.07x | 8.70us | 17.99us | pass | tp measured | torch measured |  |
| greater_equal.Tensor | BinaryKernels | 0 | 2.07x | 8.47us | 17.52us | pass | tp measured | torch measured |  |
| rot90 | ShapeKernels | 0 | 2.08x | 10.87us | 22.56us | pass | tp measured | torch measured |  |
| isneginf | LogicalKernels | 0 | 2.08x | 9.45us | 19.62us | pass | tp measured | torch measured |  |
| hardswish_backward | ActivationKernels | 0 | 2.08x | 9.82us | 20.42us | pass | tp measured | torch measured |  |
| less.Scalar | BinaryKernels | 0 | 2.08x | 8.68us | 18.04us | pass | tp measured | torch measured |  |
| sgn_ | UnaryKernels | 0 | 2.08x | 7.19us | 14.96us | pass | tp measured | torch measured |  |
| embedding | ConvPoolKernels | 0 | 2.08x | 9.00us | 18.73us | pass | tp measured | torch measured |  |
| index_select | IndexKernels | 0 | 2.08x | 10.53us | 21.93us | pass | tp measured | torch measured |  |
| greater_equal.Scalar | BinaryKernels | 0 | 2.09x | 8.71us | 18.20us | pass | tp measured | torch measured |  |
| prelu | ActivationKernels | 0 | 2.09x | 10.06us | 21.01us | pass | tp measured | torch measured |  |
| greater.Tensor | BinaryKernels | 0 | 2.09x | 8.66us | 18.09us | pass | tp measured | torch measured |  |
| not_equal.Scalar | BinaryKernels | 0 | 2.10x | 8.67us | 18.20us | pass | tp measured | torch measured |  |
| norm | ReduceKernels | 0 | 2.10x | 9.61us | 20.17us | pass | tp measured | torch measured |  |
| not_equal | BinaryKernels | 0 | 2.11x | 8.65us | 18.22us | pass | tp measured | torch measured |  |
| bitwise_and.Scalar_Tensor | BinaryKernels | 0 | 2.11x | 8.68us | 18.30us | pass | tp measured | torch measured |  |
| min | ReduceKernels | 0 | 2.11x | 8.19us | 17.26us | pass | tp measured | torch measured |  |
| max | ReduceKernels | 0 | 2.11x | 8.32us | 17.55us | pass | tp measured | torch measured |  |
| greater_equal | BinaryKernels | 0 | 2.12x | 8.80us | 18.63us | pass | tp measured | torch measured |  |
| deg2rad | UnaryKernels | 0 | 2.12x | 10.66us | 22.60us | pass | tp measured | torch measured |  |
| arcsinh | UnaryKernels | 0 | 2.13x | 8.18us | 17.38us | pass | tp measured | torch measured |  |
| greater | BinaryKernels | 0 | 2.13x | 8.65us | 18.39us | pass | tp measured | torch measured |  |
| rad2deg | UnaryKernels | 0 | 2.13x | 10.50us | 22.41us | pass | tp measured | torch measured |  |
| is_signed | ShapeKernels | 0 | 2.15x | 0.86us | 1.86us | pass | tp measured | torch measured |  |
| less_equal | BinaryKernels | 0 | 2.16x | 8.46us | 18.25us | pass | tp measured | torch measured |  |
| less | BinaryKernels | 0 | 2.17x | 8.47us | 18.35us | pass | tp measured | torch measured |  |
| renorm_ | NormalizationKernels | 0 | 2.17x | 20.56us | 44.57us | pass | tp measured | torch measured |  |
| mean.dim | ReduceKernels | 0 | 2.17x | 10.52us | 22.81us | pass | tp measured | torch measured |  |
| greater.Scalar | BinaryKernels | 0 | 2.17x | 8.48us | 18.42us | pass | tp measured | torch measured |  |
| arccosh | UnaryKernels | 0 | 2.17x | 7.93us | 17.22us | pass | tp measured | torch measured |  |
| log_softmax | ReduceKernels | 0 | 2.18x | 9.93us | 21.64us | pass | tp measured | torch measured |  |
| bitwise_or.Scalar_Tensor | BinaryKernels | 0 | 2.18x | 8.47us | 18.48us | pass | tp measured | torch measured |  |
| arctanh | UnaryKernels | 0 | 2.18x | 7.75us | 16.91us | pass | tp measured | torch measured |  |
| mm | MatmulKernels | 0 | 2.19x | 8.59us | 18.84us | pass | tp measured | torch measured |  |
| permute | ShapeKernels | 0 | 2.19x | 3.11us | 6.83us | pass | tp measured | torch measured |  |
| mean | ReduceKernels | 0 | 2.20x | 9.21us | 20.22us | pass | tp measured | torch measured |  |
| linalg_norm | ReduceKernels | 0 | 2.20x | 10.25us | 22.54us | pass | tp measured | torch measured |  |
| vdot | MatmulKernels | 4 | 2.20x | 8.59us | 18.89us | pass | tp measured | torch measured |  |
| is_distributed | ShapeKernels | 0 | 2.20x | 0.83us | 1.82us | pass | tp measured | torch measured |  |
| take | IndexKernels | 0 | 2.21x | 8.06us | 17.78us | pass | tp measured | torch measured |  |
| amin | ReduceKernels | 0 | 2.21x | 8.96us | 19.77us | pass | tp measured | torch measured |  |
| linalg_vector_norm | ReduceKernels | 0 | 2.21x | 10.07us | 22.27us | pass | tp measured | torch measured |  |
| constant_pad_nd | ShapeKernels | 0 | 2.21x | 14.16us | 31.33us | pass | tp measured | torch measured |  |
| max_pool2d_with_indices | ConvPoolKernels | 0 | 2.21x | 28.81us | 63.81us | pass | tp measured | torch measured |  |
| amax | ReduceKernels | 0 | 2.22x | 9.06us | 20.13us | pass | tp measured | torch measured |  |
| dot | MatmulKernels | 4 | 2.23x | 8.71us | 19.47us | pass | tp measured | torch measured |  |
| gelu | UnaryKernels | 0 | 2.24x | 8.94us | 19.99us | pass | tp measured | torch measured |  |
| frobenius_norm.dim | ReduceKernels | 0 | 2.25x | 9.86us | 22.20us | pass | tp measured | torch measured |  |
| prod | ReduceKernels | 0 | 2.25x | 8.06us | 18.14us | pass | tp measured | torch measured |  |
| argmin | IndexKernels | 0 | 2.26x | 8.73us | 19.70us | pass | tp measured | torch measured |  |
| sign | UnaryKernels | 0 | 2.27x | 7.62us | 17.31us | pass | tp measured | torch measured |  |
| _amp_update_scale_ | AmpKernels | 0 | 2.27x | 10.46us | 23.79us | pass | tp measured | torch measured |  |
| arcsin | UnaryKernels | 0 | 2.28x | 7.91us | 18.00us | pass | tp measured | torch measured |  |
| matmul | MatmulKernels | 0 | 2.29x | 8.57us | 19.66us | pass | tp measured | torch measured |  |
| exp2 | UnaryKernels | 0 | 2.30x | 7.63us | 17.54us | pass | tp measured | torch measured |  |
| isclose | LogicalKernels | 0 | 2.31x | 8.60us | 19.89us | pass | tp measured | torch measured |  |
| zeros_like | CopyKernels | 0 | 2.32x | 8.59us | 19.96us | pass | tp measured | torch measured |  |
| arctan | UnaryKernels | 0 | 2.33x | 7.59us | 17.66us | pass | tp measured | torch measured |  |
| diag | ShapeKernels | 0 | 2.37x | 8.87us | 21.06us | pass | tp measured | torch measured |  |
| nansum | ReduceKernels | 0 | 2.38x | 9.65us | 22.94us | pass | tp measured | torch measured |  |
| bitwise_xor.Scalar_Tensor | BinaryKernels | 0 | 2.39x | 7.75us | 18.49us | pass | tp measured | torch measured |  |
| arccos | UnaryKernels | 0 | 2.39x | 7.70us | 18.41us | pass | tp measured | torch measured |  |
| empty_like | CopyKernels | 0 | 2.40x | 3.38us | 8.10us | fail: max/diff/=8.66e+09 | tp measured | torch measured |  |
| xlogy.Scalar_Other | BinaryKernels | 0 | 2.41x | 7.78us | 18.72us | pass | tp measured | torch measured |  |
| is_contiguous | ShapeKernels | 0 | 2.42x | 0.77us | 1.86us | pass | tp measured | torch measured |  |
| absolute | UnaryKernels | 0 | 2.44x | 7.43us | 18.17us | pass | tp measured | torch measured |  |
| silu_backward | UnaryKernels | 0 | 2.45x | 7.32us | 17.95us | pass | tp measured | torch measured |  |
| _softmax | ReduceKernels | 0 | 2.46x | 8.71us | 21.41us | pass | tp measured | torch measured |  |
| xlogy.Scalar_Self | BinaryKernels | 0 | 2.48x | 7.65us | 18.93us | pass | tp measured | torch measured |  |
| diagonal | ShapeKernels | 3 | 2.49x | 2.80us | 6.98us | pass | tp measured | torch measured |  |
| isfinite | LogicalKernels | 0 | 2.51x | 7.38us | 18.53us | pass | tp measured | torch measured |  |
| bitwise_left_shift_.Tensor_Scalar | BinaryKernels | 0 | 2.51x | 31.67us | 79.62us | pass | tp measured | torch measured |  |
| _log_softmax | ReduceKernels | 0 | 2.52x | 8.42us | 21.19us | pass | tp measured | torch measured |  |
| upsample_nearest1d | ConvPoolKernels | 0 | 2.53x | 8.95us | 22.62us | pass | tp measured | torch measured |  |
| mish_backward | ActivationKernels | 0 | 2.54x | 7.57us | 19.23us | pass | tp measured | torch measured |  |
| max_pool1d_with_indices | ConvPoolKernels | 0 | 2.55x | 29.27us | 74.62us | pass | tp measured | torch measured |  |
| fake_quantize_per_tensor_affine | FakeQuantKernels | 0 | 2.55x | 35.68us | 91.09us | pass | tp measured | torch measured |  |
| fake_quantize_per_tensor_affine_cachemask | FakeQuantKernels | 0 | 2.56x | 35.62us | 91.20us | pass | tp measured | torch measured |  |
| isinf | LogicalKernels | 0 | 2.56x | 9.14us | 23.43us | pass | tp measured | torch measured |  |
| is_complex | ShapeKernels | 0 | 2.56x | 0.72us | 1.86us | pass | tp measured | torch measured |  |
| isreal | MiscKernels | 0 | 2.60x | 7.37us | 19.19us | pass | tp measured | torch measured |  |
| glu | ActivationKernels | 0 | 2.61x | 7.83us | 20.48us | pass | tp measured | torch measured |  |
| upsample_nearest3d | ConvPoolKernels | 0 | 2.64x | 8.94us | 23.57us | pass | tp measured | torch measured |  |
| max_pool1d | ConvPoolKernels | 0 | 2.64x | 29.02us | 76.62us | pass | tp measured | torch measured |  |
| logit_ | UnaryKernels | 0 | 2.66x | 8.18us | 21.77us | pass | tp measured | torch measured |  |
| signbit | UnaryKernels | 0 | 2.69x | 7.26us | 19.51us | pass | tp measured | torch measured |  |
| is_floating_point | ShapeKernels | 0 | 2.73x | 0.70us | 1.90us | pass | tp measured | torch measured |  |
| angle | UnaryKernels | 0 | 2.74x | 8.89us | 24.36us | pass | tp measured | torch measured |  |
| dim | ShapeKernels | 0 | 2.76x | 0.63us | 1.74us | pass | tp measured | torch measured |  |
| ones_like | CopyKernels | 0 | 2.78x | 7.92us | 21.99us | pass | tp measured | torch measured |  |
| size | ShapeKernels | 0 | 2.78x | 0.77us | 2.13us | pass | tp measured | torch measured |  |
| numel | ShapeKernels | 0 | 2.81x | 0.63us | 1.78us | pass | tp measured | torch measured |  |
| full_like | CopyKernels | 0 | 2.82x | 7.77us | 21.87us | pass | tp measured | torch measured |  |
| bitwise_left_shift.Tensor_Scalar | BinaryKernels | 0 | 2.82x | 32.07us | 90.48us | pass | tp measured | torch measured |  |
| stride | ShapeKernels | 0 | 2.86x | 0.73us | 2.09us | pass | tp measured | torch measured |  |
| ger | MatmulKernels | 4 | 2.91x | 7.70us | 22.39us | pass | tp measured | torch measured |  |
| linalg_cross | MatmulKernels | 3 | 2.92x | 8.17us | 23.81us | pass | tp measured | torch measured |  |
| logit_backward | UnaryKernels | 0 | 2.97x | 8.59us | 25.51us | pass | tp measured | torch measured |  |
| digamma_ | UnaryKernels | 0 | 3.02x | 25.87us | 78.04us | pass | tp measured | torch measured |  |
| linalg_diagonal | ShapeKernels | 3 | 3.04x | 2.89us | 8.76us | pass | tp measured | torch measured |  |
| lgamma_ | UnaryKernels | 0 | 3.07x | 25.22us | 77.39us | pass | tp measured | torch measured |  |
| rrelu_with_noise | ActivationKernels | 0 | 3.13x | 12.77us | 39.94us | pass | tp measured | torch measured |  |
| digamma | UnaryKernels | 0 | 3.25x | 26.43us | 85.78us | pass | tp measured | torch measured |  |
| lgamma | UnaryKernels | 0 | 3.26x | 26.14us | 85.25us | pass | tp measured | torch measured |  |
| logit | UnaryKernels | 0 | 3.38x | 7.69us | 25.99us | pass | tp measured | torch measured |  |
| bitwise_right_shift_.Tensor | BinaryKernels | 0 | 3.47x | 28.66us | 99.47us | pass | tp measured | torch measured |  |
| gelu_backward | UnaryKernels | 0 | 3.50x | 8.84us | 30.98us | pass | tp measured | torch measured |  |
| bitwise_right_shift.Tensor | BinaryKernels | 0 | 3.68x | 29.02us | 106.76us | pass | tp measured | torch measured |  |
| corrcoef | MiscKernels | 0 | 3.72x | 66.03us | 245.49us | pass | tp measured | torch measured |  |
| fmax | BinaryKernels | 0 | 3.80x | 28.13us | 106.95us | pass | tp measured | torch measured |  |
| max_pool2d | ConvPoolKernels | 0 | 3.83x | 16.69us | 63.99us | pass | tp measured | torch measured |  |
| fmin | BinaryKernels | 0 | 3.86x | 27.77us | 107.29us | pass | tp measured | torch measured |  |
| all.dims | LogicalKernels | 0 | 3.89x | 13.88us | 53.92us | pass | tp measured | torch measured |  |
| any.dims | LogicalKernels | 0 | 4.00x | 13.79us | 55.11us | pass | tp measured | torch measured |  |
| bitwise_left_shift_.Tensor | BinaryKernels | 0 | 4.18x | 23.95us | 100.20us | pass | tp measured | torch measured |  |
| bitwise_left_shift.Tensor | BinaryKernels | 0 | 4.32x | 24.75us | 107.02us | pass | tp measured | torch measured |  |
| repeat | ShapeKernels | 0 | 6.35x | 3.06us | 19.42us | pass | tp measured | torch measured |  |
| pixel_unshuffle | ShapeKernels | 3 | 6.38x | 5.35us | 34.13us | pass | tp measured | torch measured |  |
| pixel_shuffle | ShapeKernels | 3 | 6.49x | 5.20us | 33.75us | pass | tp measured | torch measured |  |
| fake_quantize_per_channel_affine_cachemask | FakeQuantKernels | 4 | 8.04x | 17.45us | 140.32us | pass | tp measured | torch measured |  |
| copysign.Scalar | BinaryKernels | 0 | 8.67x | 11.55us | 100.13us | pass | tp measured | torch measured |  |
| fake_quantize_per_channel_affine | FakeQuantKernels | 4 | 11.16x | 12.57us | 140.30us | pass | tp measured | torch measured |  |
| heaviside | BinaryKernels | 0 | 12.30x | 8.68us | 106.77us | pass | tp measured | torch measured |  |
| linalg_slogdet | MatmulKernels | 3 | 13.04x | 33.57us | 437.93us | pass | tp measured | torch measured |  |
| fmod.Scalar | BinaryKernels | 0 | 19.62x | 10.95us | 214.81us | pass | tp measured | torch measured |  |
| floor_divide.Scalar | BinaryKernels | 0 | 19.68x | 10.78us | 212.21us | pass | tp measured | torch measured |  |
| fmod_.Scalar | BinaryKernels | 0 | 25.21x | 8.46us | 213.19us | pass | tp measured | torch measured |  |
| floor_divide_.Scalar | BinaryKernels | 0 | 29.04x | 7.29us | 211.80us | pass | tp measured | torch measured |  |
| dequantize.self | QuantizerKernels | 0 | 63.56x | 0.90us | 56.96us | pass | tp measured | torch measured |  |
| log_sigmoid_backward | ActivationKernels | 0 |  |  | 18.05us |  | tp failed | torch measured | TypeError: log_sigmoid_backward() takes 2 positional arguments but 3 were given |
| tanhshrink | ActivationKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| choose_scale_float8 | AffineQuantKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| dequantize_affine | AffineQuantKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| quantize_affine | AffineQuantKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _scaled_dot_product_attention_math | AttentionKernels | 3 |  |  | 189.25us |  | tp failed | torch measured | TypeError: where condition must be a boolean tensor |
| _transform_bias_rescale_qkv | AttentionKernels |  |  |  |  |  | bad inputs |  | RuntimeError: Expected D % num_head == 0 to be true, but got false. (Could this error message be improved? If so, please report an enhancement request to PyTorch.) |
| _transform_bias_rescale_qkv | AttentionKernels | 3 |  |  | 27.03us |  |  | torch measured | missing TensorPlay case |
| fused_rope | AttentionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| rotary_embedding | AttentionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| rotary_embedding_backward | AttentionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| scaled_dot_product_attention_backward | AttentionKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| __iand__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "bitwise_and_cpu" not implemented for 'Float' |
| __iand__.Tensor | BinaryKernels | 1 |  |  | 11.59us |  | no reference | torch measured | no binding on this side |
| __ilshift__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "lshift_cpu" not implemented for 'Float' |
| __ilshift__.Tensor | BinaryKernels | 1 |  |  | 25.33us |  | no reference | torch measured | no binding on this side |
| __ior__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "bitwise_or_cpu" not implemented for 'Float' |
| __ior__.Tensor | BinaryKernels | 1 |  |  | 15.28us |  | no reference | torch measured | no binding on this side |
| __irshift__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: "rshift_cpu" not implemented for 'Float' |
| __irshift__.Scalar | BinaryKernels | 1 |  |  | 62.95us |  |  | torch measured | missing TensorPlay case |
| __irshift__.Tensor | BinaryKernels | 1 |  |  | 29.50us |  | no reference | torch measured | no binding on this side |
| __ixor__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "bitwise_xor_cpu" not implemented for 'Float' |
| __ixor__.Tensor | BinaryKernels | 1 |  |  | 12.34us |  | no reference | torch measured | no binding on this side |
| __lshift__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "lshift_cpu" not implemented for 'Float' |
| __rshift__.Scalar | BinaryKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: "rshift_cpu" not implemented for 'Float' |
| __rshift__.Scalar | BinaryKernels | 0 |  |  | 70.05us |  |  | torch measured | missing TensorPlay case |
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
| adaptive_avg_pool3d_backward | ConvPoolKernels | 3 |  |  | 26.91us |  | tp failed | torch measured | TypeError: adaptive_avg_pool3d_backward() got an unexpected keyword argument 'grad_input' |
| adaptive_max_pool1d | ConvPoolKernels | 0 |  |  | 30.31us |  | tp failed | torch measured | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnAdaptiveMaxPool2d workspace query failed: [PID: 157201] 2026-12-10-17:44:12.037.897 AclNN_Parameter_Error(EZ1001): Te |
| adaptive_max_pool2d | ConvPoolKernels | 0 |  |  | 24.77us |  | tp failed | torch measured | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnAdaptiveMaxPool2d workspace query failed: [PID: 157201] 2026-12-10-17:44:12.034.420 AclNN_Parameter_Error(EZ1001): Te |
| adaptive_max_pool2d_backward | ConvPoolKernels | 3 |  |  | 18.07us |  | tp failed | torch measured | TypeError: adaptive_max_pool2d_backward() takes 2 positional arguments but 3 were given |
| adaptive_max_pool2d_with_indices | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| adaptive_max_pool2d_with_indices_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| adaptive_max_pool3d_backward | ConvPoolKernels | 3 |  | 281.99us |  | pass | tp measured |  | missing torch_npu case |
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
| convolution_overrideable | ConvPoolKernels | 0 |  |  | 32.70us |  |  | torch measured | missing TensorPlay case |
| deform_conv2d | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| deform_conv2d_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| max_pool2d_backward | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::max_pool2d_backward' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selec |
| max_pool2d_with_indices_backward | ConvPoolKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected a tensor of dimension 4 and tensor.size[2] == 7 but got: dimension 4 and tensor.size[2] = 4 |
| max_pool3d_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| max_pool3d_with_indices_backward | ConvPoolKernels | 3 |  | 289.83us |  | pass | tp measured |  | missing torch_npu case |
| max_pool3d_with_indices_backward | ConvPoolKernels |  |  |  |  |  |  | bad inputs | RuntimeError: max_pool3d_with_indices_backward:../third_party/op-plugin/op_plugin/ops/opapi/MaxPool3dWithIndicesBackwardKernelNpuOpApi.cpp:86 NPU function error: call aclnnMaxPool3dWithArgmaxBackward |
| max_unpool2d | ConvPoolKernels | 3 |  |  |  |  | tp failed |  | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnMaxUnpool2d workspace query failed: [PID: 157201] 2026-12-10-17:44:11.928.256 AclNN_Parameter_Error(EZ1001): The outp |
| max_unpool2d | ConvPoolKernels | 5 |  |  | 22.68us |  |  | torch measured | missing TensorPlay case |
| max_unpool2d_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| max_unpool3d | ConvPoolKernels | 3 |  | 226.93us |  | fail: max/diff/=1.8 | tp measured |  | missing torch_npu case |
| max_unpool3d | ConvPoolKernels |  |  |  |  |  |  | bad inputs | RuntimeError: max_unpool3d:../third_party/op-plugin/op_plugin/ops/opapi/StructKernelNpuOpApi.cpp:2256 NPU function error: call aclnnMaxUnpool3d failed, error code is 161002 [ERROR] 2026-12-10-17:44:03 |
| max_unpool3d_backward | ConvPoolKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| upsample_linear1d | ConvPoolKernels | 0 |  |  | 23.36us |  | tp failed | torch measured | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnUpsampleLinear1d workspace query failed: [PID: 157201] 2026-12-10-17:44:12.223.862 AclNN_Parameter_Error(EZ1001): Sca |
| contiguous | CopyKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::contiguous() Expected a value of type 'int' for argument 'memory_format' but instead found type 'NoneType'. Position: 1 Value: None Declaration: aten::contiguous(Tensor(a) self, *, |
| empty | CopyKernels | 0 |  |  | 5.75us |  | host fallback | torch measured | result left the device; the call ran on the host |
| empty.memory_format | CopyKernels | 0 |  |  | 5.79us |  | host fallback | torch measured | result left the device; the call ran on the host |
| full | CopyKernels | 0 |  |  | 7.63us |  | host fallback | torch measured | result left the device; the call ran on the host |
| ones | CopyKernels | 0 |  |  | 7.47us |  | host fallback | torch measured | result left the device; the call ran on the host |
| zeros | CopyKernels | 0 |  |  | 7.54us |  | host fallback | torch measured | result left the device; the call ran on the host |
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
| index_add | IndexKernels |  |  |  |  |  | tp faulted |  | benchmark subprocess exited with status 139 |
| index_add | IndexKernels | 0 |  |  | 84.96us |  |  | torch measured | missing TensorPlay case |
| index_add_ | IndexKernels |  |  |  |  |  | tp faulted |  | benchmark subprocess exited with status 139 |
| index_add_ | IndexKernels | 0 |  |  | 39.75us |  |  | torch measured | missing TensorPlay case |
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
| smooth_l1_loss | LossKernels | 3 |  | 15.99us |  | pass | tp measured |  | missing torch_npu case |
| smooth_l1_loss | LossKernels |  |  |  |  |  |  | bad inputs | RuntimeError: smooth_l1_loss:../third_party/op-plugin/op_plugin/ops/opapi/SmoothL1LossKernelNpuOpApi.cpp:42 NPU function error: call aclnnSmoothL1Loss failed, error code is 161002 [ERROR] 2026-12-10-1 |
| smooth_l1_loss_backward | LossKernels | 3 |  | 306.72us |  | pass | tp measured |  | missing torch_npu case |
| smooth_l1_loss_backward | LossKernels |  |  |  |  |  |  | bad inputs | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| soft_margin_loss | LossKernels | 3 |  | 15.18us |  | pass | tp measured |  | missing torch_npu case |
| soft_margin_loss | LossKernels |  |  |  |  |  |  | bad inputs | RuntimeError: soft_margin_loss:../third_party/op-plugin/op_plugin/ops/opapi/StructKernelNpuOpApi.cpp:3176 NPU function error: call aclnnSoftMarginLoss failed, error code is 161002 [ERROR] 2026-12-10-1 |
| soft_margin_loss_backward | LossKernels | 3 |  | 304.63us |  | pass | tp measured |  | missing torch_npu case |
| soft_margin_loss_backward | LossKernels |  |  |  |  |  |  | bad inputs | RuntimeError: The size of tensor a (8) must match the size of tensor b (4) at non-singleton dimension 1 |
| _cholesky_solve_helper | MatmulKernels | 0 |  | 571.27us |  | fail: max/diff/=2.01e+03 | tp measured |  | missing torch_npu case |
| _cholesky_solve_helper | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| _compute_linear_combination | MatmulKernels | 0 |  | 222.56us |  | fail: max/diff/=2.39e+28 | tp measured |  | missing torch_npu case |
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
| cholesky_inverse | MatmulKernels | 3 |  | 83.58us |  | pass | tp measured |  | missing torch_npu case |
| cholesky_inverse | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| cholesky_solve | MatmulKernels | 3 |  | 62.34us |  | pass | tp measured |  | missing torch_npu case |
| cholesky_solve | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| cross | MatmulKernels | 3 |  | 8.78us |  | pass | tp measured |  | missing torch_npu case |
| cross | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| grouped_mm | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| inner | MatmulKernels | 0 |  | 15.02us |  | pass | tp measured |  | missing torch_npu case |
| inner | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| inner_backward_other | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| inner_backward_self | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| kron | MatmulKernels | 0 |  | 17.04us |  | pass | tp measured |  | missing torch_npu case |
| kron | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_cholesky | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: linalg.cholesky: A must be batches of square matrices, but they are 6 by 8 matrices |
| linalg_cholesky_ex | MatmulKernels | 3 |  |  |  |  | tp failed |  | RuntimeError: Calling linalg.cholesky on a CPU tensor requires a LAPACK library. TensorPlay resolves one at runtime from numpy's bundled OpenBLAS (install numpy and import it first, or set TP_LAPACK_L |
| linalg_cholesky_ex | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_cond | MatmulKernels | 0 |  | 49.34us |  | pass | tp measured |  | missing torch_npu case |
| linalg_cond | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_cond.p_str | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: linalg.cond(ord=sum): A must be batches of square matrices, but they are 6 by 8 matrices |
| linalg_matrix_norm | MatmulKernels | 0 |  | 24.93us |  | pass | tp measured |  | missing torch_npu case |
| linalg_matrix_norm | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_norm.str_ord | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: linalg.matrix_norm: Order sum not supported. |
| linalg_matrix_power | MatmulKernels | 3 |  | 17.19us |  | pass | tp measured |  | missing torch_npu case |
| linalg_matrix_power | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank | MatmulKernels | 0 |  | 91.05us |  | pass | tp measured |  | missing torch_npu case |
| linalg_matrix_rank | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank.atol_rtol_float | MatmulKernels | 0 |  | 91.58us |  | pass | tp measured |  | missing torch_npu case |
| linalg_matrix_rank.atol_rtol_float | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank.atol_rtol_tensor | MatmulKernels | 0 |  |  |  |  | tp failed |  | RuntimeError: Calling linalg.svd on a CPU tensor requires a LAPACK library. TensorPlay resolves one at runtime from numpy's bundled OpenBLAS (install numpy and import it first, or set TP_LAPACK_LIB to |
| linalg_matrix_rank.atol_rtol_tensor | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_rank.tol_tensor | MatmulKernels | 0 |  |  |  |  | tp failed |  | RuntimeError: Calling linalg.svd on a CPU tensor requires a LAPACK library. TensorPlay resolves one at runtime from numpy's bundled OpenBLAS (install numpy and import it first, or set TP_LAPACK_LIB to |
| linalg_matrix_rank.tol_tensor | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_matrix_sqrth | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| linalg_multi_dot | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: multi_dot(): tensors 0 and 1 with shapes [4, 5] and [4, 5] cannot be multiplied |
| linalg_polar | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| linalg_qr | MatmulKernels | 0 |  | 37.82us |  | pass | tp measured |  | missing torch_npu case |
| linalg_qr | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_solve_triangular | MatmulKernels | 3 |  | 49.51us |  | pass | tp measured |  | missing torch_npu case |
| linalg_solve_triangular | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| linalg_tensorinv | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected self to satisfy the requirement prod(self.shape[ind:]) == prod(self.shape[:ind]), but got 8 != 6 |
| linalg_tensorsolve | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected self to satisfy the requirement prod(self.shape[other.ndim:]) == prod(self.shape[:other.ndim]), but got 1 != 48 |
| linear | MatmulKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: mat1 and mat2 shapes cannot be multiplied (1x4 and 5x6) |
| matmul_backward_other | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| matmul_backward_self | MatmulKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| matrix_power | MatmulKernels | 3 |  | 17.02us |  | pass | tp measured |  | missing torch_npu case |
| matrix_power | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| mv | MatmulKernels | 0 |  | 8.67us |  | pass | tp measured |  | missing torch_npu case |
| mv | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| nuclear_norm | MatmulKernels | 0 |  | 43.94us |  | pass | tp measured |  | missing torch_npu case |
| nuclear_norm | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| outer | MatmulKernels | 4 |  | 8.02us |  | pass | tp measured |  | missing torch_npu case |
| outer | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| svd | MatmulKernels | 0 |  | 40.39us |  | fail: max/diff/=0.801 | tp measured |  | missing torch_npu case |
| svd | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| triangular_solve | MatmulKernels | 3 |  | 30.66us |  | pass | tp measured |  | missing torch_npu case |
| triangular_solve | MatmulKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507035 |
| _assert_async.msg | MiscKernels | 0 |  |  | 31.33us |  | tp failed | torch measured | TypeError: _assert_async() takes 1 positional argument but 2 were given |
| _cumulative_trapezoid_backward | MiscKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _functional_assert_async.msg | MiscKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Boolean value of Tensor with more than one value is ambiguous |
| _trapezoid_backward | MiscKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| arange | MiscKernels | 0 |  |  | 7.10us |  | host fallback | torch measured | result left the device; the call ran on the host |
| arange.end | MiscKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| box_iou | MiscKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| cov | MiscKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: cov(): expected fweights to have one or fewer dimensions but got fweights with 2 dimensions |
| eye | MiscKernels | 0 |  |  | 6.48us |  | host fallback | torch measured | result left the device; the call ran on the host |
| linspace | MiscKernels | 0 |  |  | 6.19us |  | host fallback | torch measured | result left the device; the call ran on the host |
| logspace | MiscKernels | 0 |  |  | 6.75us |  | host fallback | torch measured | result left the device; the call ran on the host |
| mse_loss | MiscKernels | 3 |  | 237.03us |  | pass | tp measured |  | missing torch_npu case |
| mse_loss | MiscKernels |  |  |  |  |  |  | bad inputs | RuntimeError: mse_loss:../third_party/op-plugin/op_plugin/ops/opapi/MseLossKernelNpuOpApi.cpp:48 NPU function error: call aclnnMseLoss failed, error code is 161002 [ERROR] 2026-12-10-17:48:14 (PID:167 |
| _fused_rms_norm | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::_fused_rms_norm() is missing value for argument 'eps'. Declaration: aten::_fused_rms_norm(Tensor input, int[] normalized_shape, Tensor? weight, float? eps) -> (Tensor, Tensor) |
| _fused_rms_norm_backward | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::_fused_rms_norm_backward' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the |
| batch_norm | NormalizationKernels | 0 |  |  | 27.91us |  | tp failed | torch measured | TypeError: batch_norm() takes 8 positional arguments but 9 were given |
| batch_norm_backward | NormalizationKernels | 5 |  |  | 1583.60us |  | tp failed | torch measured | TypeError: batch_norm_backward() takes from 2 to 7 positional arguments but 11 were given |
| batch_norm_backward_elemt | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::batch_norm_backward_elemt' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the |
| batch_norm_backward_reduce | NormalizationKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: Could not run 'aten::batch_norm_backward_reduce' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during th |
| batch_norm_backward_reduce | NormalizationKernels | 5 |  |  | 55.99us |  |  | torch measured | missing TensorPlay case |
| batch_norm_elemt | NormalizationKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: Could not run 'aten::batch_norm_elemt' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selectiv |
| batch_norm_elemt | NormalizationKernels | 0 |  |  | 33.77us |  |  | torch measured | missing TensorPlay case |
| batch_norm_gather_stats_with_counts | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::batch_norm_gather_stats_with_counts' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted |
| batch_norm_stats | NormalizationKernels |  |  |  |  |  | bad inputs |  | NotImplementedError: Could not run 'aten::batch_norm_stats' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selectiv |
| batch_norm_stats | NormalizationKernels | 0 |  |  | 20.92us |  |  | torch measured | missing TensorPlay case |
| cross_entropy_loss | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | ValueError: Expected input batch_size (6) to match target batch_size (4). |
| group_norm | NormalizationKernels | 0 |  |  | 53.09us |  | tp failed | torch measured | TypeError: group_norm() takes from 2 to 5 positional arguments but 6 were given |
| group_norm_backward | NormalizationKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| instance_norm | NormalizationKernels | 0 |  |  | 145.52us |  | tp failed | torch measured | TypeError: instance_norm() takes from 1 to 8 positional arguments but 9 were given |
| instance_norm_backward | NormalizationKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| layer_norm | NormalizationKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected weight to be of same shape as normalized_shape, but got weight of shape [4] and normalized_shape = [0, 1] |
| layer_norm_backward | NormalizationKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| native_batch_norm_backward | NormalizationKernels | 0 |  |  |  |  | tp failed |  | RuntimeError: Expected status == ACL_SUCCESS to be true, but got false. aclnn aclnnBatchNormBackward workspace query failed: [PID: 170992] 2026-12-10-17:49:37.733.167 AclNN_Parameter_Error(EZ1001): Ex |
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
| bernoulli.p | RandomKernels | 0 |  | 25.12us |  | pass | tp measured |  | missing torch_npu case |
| bernoulli.p | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| bernoulli_.Tensor | RandomKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Expected p_in >= 0 && p_in <= 1 to be true, but got false. (Could this error message be improved? If so, please report an enhancement request to PyTorch.) |
| bernoulli_.float | RandomKernels | 0 |  | 24.51us |  | pass | tp measured |  | missing torch_npu case |
| bernoulli_.float | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| cauchy_ | RandomKernels | 0 |  | 86.19us |  | fail: max/diff/=83.2 | tp measured |  | missing torch_npu case |
| cauchy_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| exponential_ | RandomKernels | 0 |  | 74.98us |  | fail: max/diff/=5.41 | tp measured |  | missing torch_npu case |
| exponential_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| geometric_ | RandomKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: geometric_ expects p to be in (0, 1), but got p=1 |
| log_normal_ | RandomKernels | 0 |  | 47.83us |  | fail: max/diff/=13 | tp measured |  | missing torch_npu case |
| log_normal_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| multinomial | RandomKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: probability tensor contains either `inf`, `nan` or element < 0 |
| native_alpha_dropout | RandomKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| native_dropout | RandomKernels | 0 |  | 99.12us |  | pass | tp measured |  | missing torch_npu case |
| native_dropout | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| native_dropout_backward | RandomKernels | 0 |  | 23.71us |  | pass | tp measured |  | missing torch_npu case |
| native_dropout_backward | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| native_dropout_double_backward | RandomKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| native_feature_dropout | RandomKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| normal_ | RandomKernels | 0 |  | 40.35us |  | fail: max/diff/=3.68 | tp measured |  | missing torch_npu case |
| normal_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| rand | RandomKernels | 0 |  |  | 6.57us |  | host fallback | torch measured | result left the device; the call ran on the host |
| randint | RandomKernels | 0 |  |  | 8.91us |  | host fallback | torch measured | result left the device; the call ran on the host |
| randint_like | RandomKernels | 0 |  | 66.01us |  | pass | tp measured |  | missing torch_npu case |
| randint_like | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| randn | RandomKernels | 0 |  |  | 6.47us |  | host fallback | torch measured | result left the device; the call ran on the host |
| random_ | RandomKernels | 0 |  | 39.10us |  | fail: max/diff/=1.65e+07 | tp measured |  | missing torch_npu case |
| random_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| randperm | RandomKernels | 0 |  |  | 8.04us |  | host fallback | torch measured | result left the device; the call ran on the host |
| uniform_ | RandomKernels | 0 |  | 39.24us |  | pass | tp measured |  | missing torch_npu case |
| uniform_ | RandomKernels |  |  |  |  |  |  | bad inputs | RuntimeError: ACL stream synchronize failed, error code:507018 |
| _log_softmax_backward_data | ReduceKernels | 0 |  |  | 19.65us |  | tp failed | torch measured | TypeError: _log_softmax_backward_data() received an invalid combination of arguments - got (Tensor, Tensor, int, int), but expected one of: * _log_softmax_backward_data(Tensor grad_output, Tensor out |
| _softmax_backward_data | ReduceKernels | 0 |  |  | 20.05us |  | tp failed | torch measured | TypeError: _softmax_backward_data() received an invalid combination of arguments - got (Tensor, Tensor, int, int), but expected one of: * _softmax_backward_data(Tensor grad_output, Tensor output, int |
| _sum_dim_backward | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| linalg__powsum | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| linalg_norm.ord_str | ReduceKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: linalg.matrix_norm: Order sum not supported. |
| mean_dim_backward | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| nanmean | ReduceKernels | 0 |  |  | 65.28us |  | tp failed | torch measured | TypeError: nanmean() received an invalid combination of arguments - got (Tensor, list, bool), but expected one of: * nanmean(Tensor self, int? dim=None, bool keepdim=False, *, DType? dtype=None): nan |
| native_norm | ReduceKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: Could not run 'aten::native_norm' with arguments from the 'CPU' backend. This could be because the operator doesn't exist for this backend, or was omitted during the selective/cus |
| native_norm.ScalarOpt_dim_dtype | ReduceKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: aten::native_norm() is missing value for argument 'dtype'. Declaration: aten::native_norm.ScalarOpt_dim_dtype(Tensor self, Scalar? p, int[1] dim, bool keepdim, ScalarType? dtype) -> Tens |
| norm.dim | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| prod.dim_IntList | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| sum_abs_error | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| sum_squared_error | ReduceKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _convert_indices_from_coo_to_csr | SelectKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Input is supposed to be a vector, but got 2 dimensional tensor. |
| bincount | SelectKernels |  |  |  |  |  | bad inputs | bad inputs | NotImplementedError: "bincount_cpu" not implemented for 'Float' |
| nanmedian.dim_values | SelectKernels | 0 |  |  |  |  | tp failed |  | TypeError: nanmedian() got an unexpected keyword argument 'values' |
| nanmedian.dim_values | SelectKernels |  |  |  |  |  |  | bad inputs | RuntimeError: _copy_from_and_resize now only support copy with same size, or dst.numel() == 0! [ERROR] 2026-12-10-17:51:13 (PID:175134, Device:0, RankID:-1) ERR01007 OPS feature not supported |
| one_hot | SelectKernels |  |  |  |  |  | bad inputs |  | RuntimeError: one_hot is only applicable to index tensor of type LongTensor. |
| one_hot | SelectKernels | 1 |  |  | 34.28us |  |  | torch measured | missing TensorPlay case |
| unique | SelectKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| _chunk_cat | ShapeKernels | 0 |  |  | 27.00us |  | tp failed | torch measured | NotImplementedError: Kernel not found for op: _chunk_cat on backend: CPU |
| _version | ShapeKernels | 0 |  |  | 1.91us |  | no reference | torch measured | no binding on this side |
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
| diagonal_backward | ShapeKernels | 7 |  |  | 26.41us |  |  | torch measured | missing TensorPlay case |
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
| size.int | ShapeKernels | 0 |  |  | 2.77us |  | tp failed | torch measured | TypeError: size() takes 1 positional argument but 2 were given |
| slice_backward | ShapeKernels |  |  |  |  |  | bad inputs |  | RuntimeError: The size of tensor a (0) must match the size of tensor b (6) at non-singleton dimension 0 |
| slice_backward | ShapeKernels | 0 |  |  | 24.22us |  |  | torch measured | missing TensorPlay case |
| squeeze_backward | ShapeKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| stride.int | ShapeKernels | 0 |  |  | 2.81us |  | tp failed | torch measured | TypeError: stride() takes 1 positional argument but 2 were given |
| trace_backward | ShapeKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: index_fill_ only supports a 0-dimensional value tensor, but got tensor with 2 dimension(s). |
| unfold_backward | ShapeKernels |  |  |  |  |  | bad inputs |  | RuntimeError: output with shape [0, 1, 1] doesn't match the broadcast shape [0, 6, 8] |
| unfold_backward | ShapeKernels | 5 |  |  | 20.98us |  |  | torch measured | missing TensorPlay case |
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
| _to_sparse.sparse_dim | SparseKernels | 0 |  |  | 201.45us |  | no reference | torch measured | no binding on this side |
| _to_sparse_bsc | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse_bsc: blocksize needs to be positive, but got [0, 1] |
| _to_sparse_bsr | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse_bsr: blocksize needs to be positive, but got [0, 1] |
| _to_sparse_csc | SparseKernels | 3 |  |  | 169.63us |  | no reference | torch measured | no binding on this side |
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
| to_dense | SparseKernels | 0 |  |  | 3.70us |  | tp failed | torch measured | TypeError: to_dense() got an unexpected keyword argument 'masked_grad' |
| to_sparse | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse: blocksize needs to be positive, but got [0, 1] |
| to_sparse.sparse_dim | SparseKernels | 0 |  |  | 202.48us |  | tp failed | torch measured | TypeError: to_sparse: too many positional arguments |
| to_sparse_bsc | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse_bsc: blocksize needs to be positive, but got [0, 1] |
| to_sparse_bsr | SparseKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: dense_to_sparse_bsr: blocksize needs to be positive, but got [0, 1] |
| to_sparse_csr | SparseKernels | 3 |  |  | 166.28us |  | tp failed | torch measured | TypeError: to_sparse_csr() takes 1 positional argument but 2 were given |
| fft_fft2 | SpectralKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Invalid number of data points (0) specified |
| fft_fft2_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_fft_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_ifft2 | SpectralKernels |  |  |  |  |  | bad inputs | bad inputs | RuntimeError: Invalid number of data points (0) specified |
| fft_ifft2_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_ifft_backward | SpectralKernels |  |  |  |  |  | no reference | no reference | aten name has no callable entry |
| fft_irfft | SpectralKernels | 0 |  |  | 131.43us |  | tp failed | torch measured | RuntimeError: Expected is_cplx(self.dtype()) to be true, but got false. fft.irfft expects a complex input |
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
