#pragma once

// Device-dispatch entry points exported by the core library.  The operator
// header those declarations come from also pulls in the autograd surface,
// which this extension does not link against, so only the signatures the
// device compositions here need are repeated.

#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "Tensor.h"

namespace tensorplay {
namespace tpx {
namespace ops {

Tensor add(const Tensor& self, const Tensor& other, Scalar alpha);
Tensor add(const Tensor& self, Scalar other, Scalar alpha);
Tensor sub(const Tensor& self, const Tensor& other, Scalar alpha);
Tensor sub(const Tensor& self, Scalar other, Scalar alpha);
Tensor mul(const Tensor& self, const Tensor& other);
Tensor mul(const Tensor& self, Scalar other);
Tensor div(const Tensor& self, const Tensor& other);
Tensor relu(const Tensor& self);
Tensor relu6(const Tensor& self);
Tensor leaky_relu(const Tensor& self, Scalar negative_slope);
Tensor elu(const Tensor& self, Scalar alpha, Scalar scale, Scalar input_scale);
Tensor hardswish(const Tensor& self);
Tensor hardsigmoid(const Tensor& self);
Tensor clamp(const Tensor& self, std::optional<Scalar> min, std::optional<Scalar> max);
Tensor conv1d(const Tensor& input, const Tensor& weight, const std::optional<Tensor>& bias,
              const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
              const std::vector<int64_t>& dilation, int64_t groups);
Tensor conv2d(const Tensor& input, const Tensor& weight, const std::optional<Tensor>& bias,
              const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
              const std::vector<int64_t>& dilation, int64_t groups);
Tensor conv3d(const Tensor& input, const Tensor& weight, const std::optional<Tensor>& bias,
              const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
              const std::vector<int64_t>& dilation, int64_t groups);
Tensor max_pool2d(const Tensor& self, const std::vector<int64_t>& kernel_size,
                  const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                  const std::vector<int64_t>& dilation, bool ceil_mode);
Tensor max_pool3d(const Tensor& self, const std::vector<int64_t>& kernel_size,
                  const std::vector<int64_t>& stride, const std::vector<int64_t>& padding,
                  const std::vector<int64_t>& dilation, bool ceil_mode);
Tensor linear(const Tensor& input, const Tensor& weight, const std::optional<Tensor>& bias);
Tensor batch_norm(const Tensor& input, const std::optional<Tensor>& weight,
                  const std::optional<Tensor>& bias, const std::optional<Tensor>& running_mean,
                  const std::optional<Tensor>& running_var, bool training, double momentum,
                  double eps);
Tensor layer_norm(const Tensor& input, const std::vector<int64_t>& normalized_shape,
                  const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
                  double eps);
Tensor group_norm(const Tensor& input, int64_t num_groups,
                  const std::optional<Tensor>& weight, const std::optional<Tensor>& bias,
                  double eps);
Tensor instance_norm(const Tensor& input, const std::optional<Tensor>& weight,
                     const std::optional<Tensor>& bias, const std::optional<Tensor>& running_mean,
                     const std::optional<Tensor>& running_var, bool use_input_stats,
                     double momentum, double eps);
Tensor neg(const Tensor& self);
Tensor sigmoid(const Tensor& self);
Tensor tanh(const Tensor& self);
Tensor sqrt(const Tensor& self);
Tensor mm(const Tensor& self, const Tensor& mat2);
Tensor matmul(const Tensor& self, const Tensor& other);
Tensor cat(const std::vector<Tensor>& tensors, int64_t dim);
Tensor stack(const std::vector<Tensor>& tensors, int64_t dim);
Tensor narrow(const Tensor& self, int64_t dim, int64_t start, int64_t length);
Tensor reshape(const Tensor& self, const std::vector<int64_t>& shape);
Tensor transpose(const Tensor& self, int64_t dim0, int64_t dim1);
Tensor unsqueeze(const Tensor& self, int64_t dim);
Tensor squeeze(const Tensor& self, int64_t dim);
Tensor view_as_real(const Tensor& self);
Tensor view_as_complex(const Tensor& self);
Tensor as_strided(const Tensor& self, const std::vector<int64_t>& size,
                  const std::vector<int64_t>& stride, std::optional<int64_t> storage_offset);
Tensor reflection_pad1d(const Tensor& self, const std::vector<int64_t>& padding);
Tensor reflection_pad1d_backward(const Tensor& grad_output, const Tensor& self,
                                 const std::vector<int64_t>& padding);
Tensor constant_pad_nd(const Tensor& self, const std::vector<int64_t>& pad, Scalar value);
Tensor constant_pad_nd_backward(const Tensor& grad_output, const std::vector<int64_t>& pad);
Tensor unfold_backward(const Tensor& grad_output, const std::vector<int64_t>& input_sizes,
                       int64_t dim, int64_t size, int64_t step);
Tensor dropout(const Tensor& input, double p, bool train);
Tensor tril(const Tensor& self, int64_t diagonal);
Tensor fft_rfft(const Tensor& self, int64_t n, int64_t dim, std::string norm);
Tensor fft_irfft(const Tensor& self, int64_t n, int64_t dim, std::string norm);
Tensor clamp_min(const Tensor& self, Scalar min);
Tensor sum(const Tensor& self, DType dtype);
Tensor sum(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim, DType dtype);
Tensor mean(const Tensor& self, DType dtype);
Tensor where(const Tensor& condition, const Tensor& self, const Tensor& other);
Tensor eq(const Tensor& self, Scalar other);
std::tuple<Tensor, Tensor> _ctc_loss(const Tensor& log_probs, const Tensor& targets,
                                     const Tensor& input_lengths,
                                     const Tensor& target_lengths, int64_t blank,
                                     bool zero_infinity);
std::tuple<Tensor, Tensor, Tensor> _linalg_svd(const Tensor& A, bool full_matrices,
                                              bool compute_uv,
                                              std::optional<std::string> driver);

}  // namespace ops
}  // namespace tpx
}  // namespace tensorplay