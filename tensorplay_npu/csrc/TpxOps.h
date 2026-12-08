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
Tensor mul(const Tensor& self, const Tensor& other);
Tensor mul(const Tensor& self, Scalar other);
Tensor div(const Tensor& self, const Tensor& other);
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
Tensor constant_pad_nd(const Tensor& self, const std::vector<int64_t>& pad, Scalar value);
Tensor dropout(const Tensor& input, double p, bool train);
Tensor tril(const Tensor& self, int64_t diagonal);
Tensor fft_rfft(const Tensor& self, int64_t n, int64_t dim, std::string norm);
Tensor clamp_min(const Tensor& self, Scalar min);
Tensor sum(const Tensor& self, DType dtype);
Tensor sum(const Tensor& self, const std::vector<int64_t>& dim, bool keepdim, DType dtype);
Tensor mean(const Tensor& self, DType dtype);
Tensor where(const Tensor& condition, const Tensor& self, const Tensor& other);
Tensor eq(const Tensor& self, Scalar other);
Tensor zeros_like(const Tensor& self, DType dtype);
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