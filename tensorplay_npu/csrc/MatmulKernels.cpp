// Matrix products through the Ascend operator library: mm, bmm, addmm and
// the general batched matmul.  Every case is one operator call; the library
// owns the tiling and the cube configuration.

#include <algorithm>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "OutWrite.h"
#include "TpxOps.h"
#include "Utils.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;

// The cube multiplies float16, bfloat16 and float32; a pair the device
// cannot multiply runs on the host.
bool native_pair(const Tensor& a, const Tensor& b) {
    return a.device().is_privateuse1() && b.device().is_privateuse1() &&
           a.dtype() == b.dtype() && is_native_float(a.dtype()) && a.dim() >= 1 &&
           b.dim() >= 1 && a.dim() <= kMaxAclDims && b.dim() <= kMaxAclDims &&
           !has_negative_stride(a) && !has_negative_stride(b);
}

const OpApi& mm_api() {
    static const OpApi api("aclnnMm");
    return api;
}

const OpApi& bmm_api() {
    static const OpApi api("aclnnBatchMatMul");
    return api;
}

const OpApi& matmul_api() {
    static const OpApi api("aclnnMatmul");
    return api;
}

const OpApi& addmm_api() {
    static const OpApi api("aclnnAddmm");
    return api;
}

// Cube compute math mode for matmul ops:
//   0 = KEEP_DTYPE (strict FP32 accumulation & cube precision)
//   1 = ALLOW_FP32_DOWN_PRECISION
//   2 = USE_FP16
//   3 = USE_HF32 (Huawei Float32, TF32-equivalent on Ascend Cube)
// Configurable via TP_NPU_CUBE_MATH_TYPE=<0|1|2|3> or TP_NPU_ALLOW_HF32=1.
int8_t matmul_cube_math_type(DType dtype) {
    if (dtype != DType::Float32) return 0;
    static const int8_t fp32_mode = []() -> int8_t {
        if (const char* explicit_mode = std::getenv("TP_NPU_CUBE_MATH_TYPE")) {
            if (*explicit_mode != '\0') {
                const int val = std::atoi(explicit_mode);
                if (val >= 0 && val <= 4) return static_cast<int8_t>(val);
            }
        }
        if (const char* hf32 = std::getenv("TP_NPU_ALLOW_HF32")) {
            if (hf32[0] == '1' || hf32[0] == 't' || hf32[0] == 'T') return 3;
        }
        return 0;
    }();
    return fp32_mode;
}

// One product of dense operands into a fresh result of ``shape``.
Tensor product(const OpApi& api, const Tensor& a, const Tensor& b,
               const std::vector<int64_t>& shape) {
    const int index = index_of(a.device());
    Tensor out = empty_on(shape, a.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(a);
    const AclTensorRef yr = args.tensor(b);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, yr, outr, matmul_cube_math_type(a.dtype()));
    return out;
}

// [.., M, K] @ [.., K, N] -> broadcast batch + [M, N], with the operand
// shapes as the product and the scalar case of two 1-d operands dropped.
std::optional<std::vector<int64_t>> matmul_shape(const Tensor& a, const Tensor& b) {
    const int64_t da = a.dim();
    const int64_t db = b.dim();
    const std::vector<int64_t> sa = a.sizes().vec();
    const std::vector<int64_t> sb = b.sizes().vec();
    const int64_t inner_a = sa[static_cast<size_t>(da - 1)];
    const int64_t inner_b = sb[static_cast<size_t>(db - 1 == 0 ? 0 : db - 2)];
    if (inner_a != inner_b) return std::nullopt;
    std::vector<int64_t> shape;
    if (da > 2 || db > 2) {
        std::vector<int64_t> batch_a;
        std::vector<int64_t> batch_b;
        if (da > 2) batch_a.assign(sa.begin(), sa.end() - 2);
        if (db > 2) batch_b.assign(sb.begin(), sb.end() - 2);
        shape = broadcast_shapes(IntArrayRef(batch_a), IntArrayRef(batch_b));
    }
    if (da > 1) shape.push_back(sa[static_cast<size_t>(da - 2)]);
    if (db > 1) shape.push_back(sb[static_cast<size_t>(db - 1)]);
    return shape;
}

Tensor mm_kernel(const Tensor& self, const Tensor& mat2) {
    if (!native_pair(self, mat2) || self.dim() != 2 || mat2.dim() != 2 || !mm_api().valid()) {
        return cpu_fallback::Kernel<"mm", sig::mm>::call(self, mat2);
    }
    TP_CHECK(self.sizes()[1] == mat2.sizes()[0], "mm: shapes ", self.sizes()[0], "x",
             self.sizes()[1], " and ", mat2.sizes()[0], "x", mat2.sizes()[1],
             " cannot be multiplied");
    return product(mm_api(), self, mat2, {self.sizes()[0], mat2.sizes()[1]});
}

Tensor bmm_kernel(const Tensor& self, const Tensor& mat2) {
    if (!native_pair(self, mat2) || self.dim() != 3 || mat2.dim() != 3 || !bmm_api().valid()) {
        return cpu_fallback::Kernel<"bmm", sig::bmm>::call(self, mat2);
    }
    TP_CHECK(self.sizes()[0] == mat2.sizes()[0] && self.sizes()[2] == mat2.sizes()[1],
             "bmm: batch or inner dimensions do not match");
    return product(bmm_api(), self, mat2,
                   {self.sizes()[0], self.sizes()[1], mat2.sizes()[2]});
}

Tensor addmm_kernel(const Tensor& self, const Tensor& mat1, const Tensor& mat2,
                    const Scalar& beta, const Scalar& alpha) {
    if (!native_pair(mat1, mat2) || mat1.dim() != 2 || mat2.dim() != 2 ||
        !self.device().is_privateuse1() || self.dtype() != mat1.dtype() ||
        self.dim() > 2 || has_negative_stride(self) || !addmm_api().valid()) {
        return cpu_fallback::Kernel<"addmm", sig::addmm>::call(self, mat1, mat2, beta, alpha);
    }
    TP_CHECK(mat1.sizes()[1] == mat2.sizes()[0], "addmm: shapes ", mat1.sizes()[0], "x",
             mat1.sizes()[1], " and ", mat2.sizes()[0], "x", mat2.sizes()[1],
             " cannot be multiplied");
    const std::vector<int64_t> shape = {mat1.sizes()[0], mat2.sizes()[1]};
    const int index = index_of(mat1.device());
    Tensor out = empty_on(shape, mat1.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef biasr = args.tensor(self);
    const AclTensorRef xr = args.tensor(mat1);
    const AclTensorRef yr = args.tensor(mat2);
    const AclTensorRef outr = args.tensor(out);
    addmm_api().run(index, biasr, xr, yr, args.scalar(beta, self.dtype()),
                    args.scalar(alpha, self.dtype()), outr, matmul_cube_math_type(mat1.dtype()));
    return out;
}

// The writing form of the biased product: the addend receives the result
// instead of a fresh tensor, so it has to already carry the product's shape.
Tensor& addmm__kernel(Tensor& self, const Tensor& mat1, const Tensor& mat2,
                      const Scalar& beta, const Scalar& alpha) {
    static const OpApi inplace("aclnnInplaceAddmm");
    const bool native = native_pair(mat1, mat2) && mat1.dim() == 2 && mat2.dim() == 2 &&
                        self.device().is_privateuse1() && self.dtype() == mat1.dtype() &&
                        self.dim() == 2 && self.sizes()[0] == mat1.sizes()[0] &&
                        self.sizes()[1] == mat2.sizes()[1] && self.is_contiguous() &&
                        !has_negative_stride(self) && inplace.valid();
    if (!native) {
        return cpu_fallback::Kernel<"addmm_", sig::addmm_>::call(self, mat1, mat2, beta, alpha);
    }
    TP_CHECK(mat1.sizes()[1] == mat2.sizes()[0], "addmm_: shapes ", mat1.sizes()[0], "x",
             mat1.sizes()[1], " and ", mat2.sizes()[0], "x", mat2.sizes()[1],
             " cannot be multiplied");
    if (self.numel() == 0) return self;
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef xr = args.tensor(mat1);
    const AclTensorRef yr = args.tensor(mat2);
    inplace.run(index_of(self.device()), selfr, xr, yr, args.scalar(beta, self.dtype()),
                args.scalar(alpha, self.dtype()), matmul_cube_math_type(mat1.dtype()));
    return self;
}

Tensor matmul_kernel(const Tensor& self, const Tensor& other) {
    if (!native_pair(self, other) || !matmul_api().valid()) {
        return cpu_fallback::Kernel<"matmul", sig::matmul>::call(self, other);
    }
    const std::optional<std::vector<int64_t>> shape = matmul_shape(self, other);
    // Two 1-d operands produce a 0-d result, which the operator sees as a
    // 1-element tensor; the host keeps that shape exact.
    if (!shape || shape->empty()) {
        return cpu_fallback::Kernel<"matmul", sig::matmul>::call(self, other);
    }
    const int64_t inner = self.sizes()[self.dim() - 1];
    if (inner == 0) {
        Tensor out = empty_on(*shape, self.dtype(), index_of(self.device()));
        if (out.numel() > 0) out.zero_();
        return out;
    }
    return product(matmul_api(), self, other, *shape);
}

// [.., K] @ [N, K]^T -> [.., N]: fast path avoids reshape/view overhead for 2D
// inputs and dispatches directly to aclnnAddmm / aclnnMm.
Tensor linear_kernel(const Tensor& input, const Tensor& weight,
                     const std::optional<Tensor>& bias) {
    const bool has_bias = bias.has_value() && bias->defined();
    const bool native = input.device().is_privateuse1() && weight.device().is_privateuse1() &&
                        input.dtype() == weight.dtype() && is_native_float(input.dtype()) &&
                        input.dim() >= 1 && weight.dim() == 2 &&
                        !has_negative_stride(input) && !has_negative_stride(weight) &&
                        weight.sizes()[1] > 0;
    if (!native) {
        return cpu_fallback::Kernel<"linear", sig::linear>::call(input, weight, bias);
    }
    const int64_t in_features = weight.sizes()[1];
    const int64_t out_features = weight.sizes()[0];
    TP_CHECK(input.sizes()[input.dim() - 1] == in_features, "linear: input has ",
             input.sizes()[input.dim() - 1], " features, weight expects ", in_features);
    std::vector<int64_t> out_shape(input.sizes().begin(), input.sizes().end());
    out_shape[static_cast<size_t>(out_shape.size() - 1)] = out_features;
    if (input.numel() == 0) {
        return empty_on(out_shape, input.dtype(), index_of(input.device()));
    }
    const Tensor wt = weight.t();
    if (input.dim() == 2) {
        return has_bias ? addmm_kernel(*bias, input, wt, Scalar(1), Scalar(1))
                        : mm_kernel(input, wt);
    }
    const Tensor flat = input.reshape({input.numel() / in_features, in_features});
    Tensor out = has_bias ? addmm_kernel(*bias, flat, wt, Scalar(1), Scalar(1))
                          : mm_kernel(flat, wt);
    return out.view(out_shape);
}

// Direct NPU linear_backward: avoids composite dispatch overhead and executes
// grad_input, grad_weight, and grad_bias natively on the device.
std::tuple<Tensor, Tensor, Tensor> linear_backward_kernel(
    const Tensor& self, const Tensor& grad_output, const Tensor& weight,
    const std::vector<bool>& output_mask) {
    const bool want_input = output_mask.size() > 0 && output_mask[0];
    const bool want_weight = output_mask.size() > 1 && output_mask[1];
    const bool want_bias = output_mask.size() > 2 && output_mask[2];
    const bool native = self.device().is_privateuse1() && grad_output.device().is_privateuse1() &&
                        weight.device().is_privateuse1() && is_native_float(self.dtype()) &&
                        self.dtype() == grad_output.dtype() && self.dtype() == weight.dtype() &&
                        self.dim() >= 1 && weight.dim() == 2 &&
                        !has_negative_stride(self) && !has_negative_stride(grad_output) &&
                        !has_negative_stride(weight) && mm_api().valid();
    if (!native) {
        return cpu_fallback::Kernel<"linear_backward", sig::linear_backward>::call(
            self, grad_output, weight, output_mask);
    }
    const int64_t in_features = weight.size(1);
    const int64_t out_features = weight.size(0);
    if (self.numel() == 0 || grad_output.numel() == 0) {
        const int index = index_of(self.device());
        Tensor grad_input, grad_weight, grad_bias;
        if (want_input) grad_input = empty_on(self.sizes().vec(), self.dtype(), index);
        if (want_weight) {
            grad_weight = empty_on(weight.sizes().vec(), weight.dtype(), index);
            if (grad_weight.numel() > 0) grad_weight.zero_();
        }
        if (want_bias) {
            grad_bias = empty_on({out_features}, self.dtype(), index);
            if (grad_bias.numel() > 0) grad_bias.zero_();
        }
        return std::make_tuple(std::move(grad_input), std::move(grad_weight), std::move(grad_bias));
    }
    const bool is_2d = self.dim() == 2 && grad_output.dim() == 2;
    const Tensor grad_2d = is_2d ? grad_output
                                 : grad_output.reshape({grad_output.numel() / out_features, out_features});
    Tensor grad_input, grad_weight, grad_bias;
    if (want_input) {
        Tensor dx = mm_kernel(grad_2d, weight);
        grad_input = is_2d ? dx : dx.view(self.sizes().vec());
    }
    if (want_weight) {
        const Tensor x_2d = is_2d ? self : self.reshape({self.numel() / in_features, in_features});
        grad_weight = mm_kernel(grad_2d.t(), x_2d);
    }
    if (want_bias) {
        grad_bias = grad_2d.sum({0}, /*keepdim=*/false);
    }
    return std::make_tuple(std::move(grad_input), std::move(grad_weight), std::move(grad_bias));
}

// -- matrix-vector products -------------------------------------------------

const OpApi& mv_api() {
    static const OpApi api("aclnnMv");
    return api;
}

const OpApi& addmv_api() {
    static const OpApi api("aclnnAddmv");
    return api;
}

const OpApi& baddbmm_api() {
    static const OpApi api("aclnnBaddbmm");
    return api;
}

Tensor mv_kernel(const Tensor& self, const Tensor& vec) {
    if (!native_pair(self, vec) || self.dim() != 2 || vec.dim() != 1 || !mv_api().valid()) {
        return cpu_fallback::Kernel<"mv", sig::mv>::call(self, vec);
    }
    TP_CHECK(self.sizes()[1] == vec.sizes()[0], "mv: matrix has ", self.sizes()[1],
             " columns but the vector has ", vec.sizes()[0], " elements");
    const int index = index_of(self.device());
    Tensor out = empty_on({self.sizes()[0]}, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef vr = args.tensor(vec);
    const AclTensorRef outr = args.tensor(out);
    mv_api().run(index, xr, vr, outr, matmul_cube_math_type(self.dtype()));
    return out;
}

// ``self`` is the addend: a scalar or one element per row, which the
// operator broadcasts over the product.
bool addmv_operands(const Tensor& self, const Tensor& mat, const Tensor& vec) {
    return native_pair(mat, vec) && mat.dim() == 2 && vec.dim() == 1 &&
           self.device().is_privateuse1() && self.dtype() == mat.dtype() &&
           self.dim() <= 1 && !has_negative_stride(self) &&
           (self.dim() == 0 || self.sizes()[0] == mat.sizes()[0]) &&
           mat.sizes()[1] == vec.sizes()[0] && addmv_api().valid();
}

Tensor addmv_kernel(const Tensor& self, const Tensor& mat, const Tensor& vec,
                    const Scalar& beta, const Scalar& alpha) {
    if (!addmv_operands(self, mat, vec)) {
        return cpu_fallback::Kernel<"addmv", sig::addmv>::call(self, mat, vec, beta, alpha);
    }
    const int index = index_of(mat.device());
    Tensor out = empty_on({mat.sizes()[0]}, mat.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef matr = args.tensor(mat);
    const AclTensorRef vecr = args.tensor(vec);
    const AclTensorRef outr = args.tensor(out);
    // The operator names the product coefficient first.
    addmv_api().run(index, selfr, matr, vecr, args.scalar(alpha, mat.dtype()),
                    args.scalar(beta, mat.dtype()), outr, matmul_cube_math_type(mat.dtype()));
    return out;
}

Tensor& addmv__kernel(Tensor& self, const Tensor& mat, const Tensor& vec, const Scalar& beta,
                      const Scalar& alpha) {
    if (!addmv_operands(self, mat, vec) || self.dim() != 1 || !self.is_contiguous()) {
        return cpu_fallback::Kernel<"addmv_", sig::addmv_>::call(self, mat, vec, beta, alpha);
    }
    const int index = index_of(mat.device());
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef matr = args.tensor(mat);
    const AclTensorRef vecr = args.tensor(vec);
    addmv_api().run(index, selfr, matr, vecr, args.scalar(alpha, mat.dtype()),
                    args.scalar(beta, mat.dtype()), selfr, matmul_cube_math_type(mat.dtype()));
    return self;
}

// The batched product with an addend, over the broadcast batch of the two
// three-dimensional operands.
bool baddbmm_operands(const Tensor& self, const Tensor& batch1, const Tensor& batch2,
                      std::vector<int64_t>* shape) {
    if (!native_pair(batch1, batch2) || !baddbmm_api().valid()) return false;
    const std::optional<std::vector<int64_t>> product = matmul_shape(batch1, batch2);
    if (!product) return false;
    if (broadcast_shapes(self.sizes().vec(), *product) != *product) return false;
    if (self.device().is_privateuse1() && self.dtype() != batch1.dtype()) return false;
    if (!self.device().is_privateuse1() || has_negative_stride(self)) return false;
    *shape = *product;
    return true;
}

// The operator reads three dimensions per operand, so a product whose batch
// spans more leading axes is folded into one and restored afterwards.
std::optional<Tensor> baddbmm_folded(const Tensor& self, const Tensor& batch1,
                                     const Tensor& batch2, const Scalar& beta,
                                     const Scalar& alpha) {
    const int64_t nd = batch1.dim();
    if (nd <= 2 || self.dim() != nd) return std::nullopt;
    if (!batch1.is_contiguous() || !batch2.is_contiguous() || !self.is_contiguous()) {
        return std::nullopt;
    }
    int64_t batch = 1;
    for (int64_t i = 0; i + 2 < nd; ++i) batch *= batch1.size(i);
    const int64_t rows = batch1.size(-2);
    const int64_t inner = batch1.size(-1);
    const int64_t cols = batch2.size(-1);
    const int index = index_of(batch1.device());
    Tensor out = empty_on({batch, rows, cols}, batch1.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self.reshape({batch, rows, cols}));
    const AclTensorRef b1r = args.tensor(batch1.reshape({batch, rows, inner}));
    const AclTensorRef b2r = args.tensor(batch2.reshape({batch, inner, cols}));
    const AclTensorRef outr = args.tensor(out);
    baddbmm_api().run(index, selfr, b1r, b2r, args.scalar(beta, batch1.dtype()),
                      args.scalar(alpha, batch1.dtype()), outr, matmul_cube_math_type(batch1.dtype()));
    return out.reshape(self.sizes().vec());
}

Tensor baddbmm_kernel(const Tensor& self, const Tensor& batch1, const Tensor& batch2,
                      const Scalar& beta, const Scalar& alpha) {
    std::vector<int64_t> shape;
    if (!baddbmm_operands(self, batch1, batch2, &shape)) {
        return cpu_fallback::Kernel<"baddbmm", sig::baddbmm>::call(self, batch1, batch2, beta,
                                                                  alpha);
    }
    if (batch1.dim() != 3) {
        if (auto folded = baddbmm_folded(self, batch1, batch2, beta, alpha)) return *folded;
        return cpu_fallback::Kernel<"baddbmm", sig::baddbmm>::call(self, batch1, batch2, beta,
                                                                  alpha);
    }
    const int index = index_of(batch1.device());
    Tensor out = empty_on(shape, batch1.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef b1r = args.tensor(batch1);
    const AclTensorRef b2r = args.tensor(batch2);
    const AclTensorRef outr = args.tensor(out);
    baddbmm_api().run(index, selfr, b1r, b2r, args.scalar(beta, batch1.dtype()),
                      args.scalar(alpha, batch1.dtype()), outr, matmul_cube_math_type(batch1.dtype()));
    return out;
}

Tensor& baddbmm__kernel(Tensor& self, const Tensor& batch1, const Tensor& batch2,
                        const Scalar& beta, const Scalar& alpha) {
    std::vector<int64_t> shape;
    if (!baddbmm_operands(self, batch1, batch2, &shape) ||
        self.sizes().vec() != shape || !self.is_contiguous()) {
        return cpu_fallback::Kernel<"baddbmm_", sig::baddbmm_>::call(self, batch1, batch2, beta,
                                                                    alpha);
    }
    if (batch1.dim() != 3) {
        if (auto folded = baddbmm_folded(self, batch1, batch2, beta, alpha)) {
            strided_copy(self, *folded);
            return self;
        }
        return cpu_fallback::Kernel<"baddbmm_", sig::baddbmm_>::call(self, batch1, batch2, beta,
                                                                    alpha);
    }
    const int index = index_of(batch1.device());
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef b1r = args.tensor(batch1);
    const AclTensorRef b2r = args.tensor(batch2);
    baddbmm_api().run(index, selfr, b1r, b2r, args.scalar(beta, batch1.dtype()),
                      args.scalar(alpha, batch1.dtype()), selfr, matmul_cube_math_type(batch1.dtype()));
    return self;
}

Tensor addbmm_kernel(const Tensor& self, const Tensor& batch1, const Tensor& batch2,
                     const Scalar& beta, const Scalar& alpha) {
    return baddbmm_kernel(self, batch1, batch2, beta, alpha);
}

Tensor& addbmm__kernel(Tensor& self, const Tensor& batch1, const Tensor& batch2,
                       const Scalar& beta, const Scalar& alpha) {
    return baddbmm__kernel(self, batch1, batch2, beta, alpha);
}

// -- dot --------------------------------------------------------------------

// The scalar product of two equally long vectors.
Tensor dot_kernel(const Tensor& self, const Tensor& tensor) {
    static const OpApi api("aclnnDot");
    const bool native = native_pair(self, tensor) && self.dim() == 1 && tensor.dim() == 1 &&
                        self.numel() == tensor.numel() && self.numel() > 0 && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"dot", sig::dot>::call(self, tensor);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on({}, self.dtype(), index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef yr = args.tensor(tensor);
    const AclTensorRef outr = args.tensor_0d(out);
    api.run(index, xr, yr, outr);
    return out;
}

// -- vdot -------------------------------------------------------------------

// The conjugated scalar product; the device types are all real, where the
// conjugation is the identity.
Tensor vdot_kernel(const Tensor& self, const Tensor& tensor) {
    static const OpApi api("aclnnDot");
    const bool native = native_pair(self, tensor) && self.dim() == 1 && tensor.dim() == 1 &&
                        self.numel() == tensor.numel() && self.numel() > 0 && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"vdot", sig::vdot>::call(self, tensor);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on({}, self.dtype(), index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef yr = args.tensor(tensor);
    const AclTensorRef outr = args.tensor_0d(out);
    api.run(index, xr, yr, outr);
    return out;
}

// -- inverse / linalg.inv / linalg.solve ------------------------------------

// The operator computes in float32; a half/bfloat16 operand is widened for the
// launch and the result narrowed back.
std::optional<Tensor> inverse_on_device(const Tensor& self) {
    static const OpApi api("aclnnInverse");
    const bool narrow = self.dtype() == DType::Float16 || self.dtype() == DType::BFloat16;
    const bool native = self.device().is_privateuse1() && self.dim() >= 2 &&
                        self.dim() <= kMaxAclDims && (narrow || self.dtype() == DType::Float32) &&
                        !has_negative_stride(self) && self.numel() > 0 &&
                        self.sizes()[self.dim() - 1] == self.sizes()[self.dim() - 2] &&
                        api.valid();
    if (!native) return std::nullopt;
    const int index = index_of(self.device());
    const Tensor x = narrow ? cast_on_device(self, DType::Float32) : self;
    Tensor out = empty_on(self.sizes().vec(), x.dtype(), index);
    AclArgs args;
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, outr);
    return narrow ? cast_on_device(out, self.dtype()) : out;
}

Tensor inverse_kernel(const Tensor& self) {
    if (auto inv = inverse_on_device(self)) return *inv;
    return cpu_fallback::Kernel<"inverse", sig::inverse>::call(self);
}

Tensor linalg_inv_kernel(const Tensor& A) {
    if (auto inv = inverse_on_device(A)) return *inv;
    return cpu_fallback::Kernel<"linalg_inv", sig::linalg_inv>::call(A);
}

std::tuple<Tensor, Tensor> linalg_inv_ex_kernel(const Tensor& A, bool check_errors) {
    if (auto inv = inverse_on_device(A)) {
        std::vector<int64_t> batch(A.sizes().begin(), A.sizes().end() - 2);
        Tensor info = empty_on(batch, DType::Int32, index_of(A.device()));
        if (info.numel() > 0) info.zero_();
        return {*inv, info};
    }
    return cpu_fallback::Kernel<"linalg_inv_ex", sig::linalg_inv_ex>::call(A, check_errors);
}

std::optional<Tensor> solve_on_device(const Tensor& A, const Tensor& B, bool left) {
    if (!A.device().is_privateuse1() || !B.device().is_privateuse1() ||
        A.dim() < 2 || B.dim() < 1 || A.dim() > kMaxAclDims || B.dim() > kMaxAclDims ||
        has_negative_stride(A) || has_negative_stride(B) ||
        A.sizes()[A.dim() - 1] != A.sizes()[A.dim() - 2] ||
        A.numel() == 0 || B.numel() == 0) {
        return std::nullopt;
    }
    const DType dtype = binary_result_dtype(A, B);
    if (dtype != DType::Float16 && dtype != DType::BFloat16 && dtype != DType::Float32) {
        return std::nullopt;
    }
    const Tensor A32 = A.dtype() == DType::Float32 ? A : cast_on_device(A, DType::Float32);
    const Tensor B32 = B.dtype() == DType::Float32 ? B : cast_on_device(B, DType::Float32);
    auto invA = inverse_on_device(A32);
    if (!invA) return std::nullopt;
    const bool b_is_vector =
        (B32.dim() == 1) ||
        (left && B32.dim() == A32.dim() - 1 && B32.sizes()[B32.dim() - 1] == A32.sizes()[A32.dim() - 1]);
    Tensor sol;
    if (b_is_vector) {
        sol = matmul_kernel(*invA, B32.unsqueeze(-1)).squeeze(-1);
    } else if (left) {
        sol = matmul_kernel(*invA, B32);
    } else {
        sol = matmul_kernel(B32, *invA);
    }
    if (!sol.device().is_privateuse1()) return std::nullopt;
    return dtype == DType::Float32 ? sol : cast_on_device(sol, dtype);
}

Tensor linalg_solve_kernel(const Tensor& A, const Tensor& B, bool left) {
    if (auto sol = solve_on_device(A, B, left)) return *sol;
    return cpu_fallback::Kernel<"linalg_solve", sig::linalg_solve>::call(A, B, left);
}

std::tuple<Tensor, Tensor> linalg_solve_ex_kernel(const Tensor& A, const Tensor& B, bool left,
                                                  bool check_errors) {
    if (auto sol = solve_on_device(A, B, left)) {
        const std::vector<int64_t> batch_a(A.sizes().begin(), A.sizes().end() - 2);
        const int64_t b_mat_dims =
            (B.dim() == 1 || (left && B.dim() == A.dim() - 1 && B.sizes()[B.dim() - 1] == A.sizes()[A.dim() - 1]))
                ? 1
                : 2;
        const std::vector<int64_t> batch_b(B.sizes().begin(), B.sizes().end() - b_mat_dims);
        const std::vector<int64_t> batch = broadcast_shapes(batch_a, batch_b);
        Tensor info = empty_on(batch, DType::Int32, index_of(A.device()));
        if (info.numel() > 0) info.zero_();
        return {*sol, info};
    }
    return cpu_fallback::Kernel<"linalg_solve_ex", sig::linalg_solve_ex>::call(
        A, B, left, check_errors);
}

// -- ger ----------------------------------------------------------------------

// The outer product of two vectors is the rank-one matrix their lengths
// describe; the operands stay one-dimensional.
Tensor ger_kernel(const Tensor& self, const Tensor& vec2) {
    static const OpApi api("aclnnGer");
    static const OpApi mul_api("aclnnMul");
    const DType dtype = binary_result_dtype(self, vec2);
    const bool native = self.device().is_privateuse1() && vec2.device().is_privateuse1() &&
                        self.dim() == 1 && vec2.dim() == 1 && is_native_float(dtype) &&
                        !has_negative_stride(self) && !has_negative_stride(vec2) &&
                        (dtype == DType::BFloat16 ? mul_api.valid() : api.valid());
    if (!native) {
        return cpu_fallback::Kernel<"ger", sig::ger>::call(self, vec2);
    }
    const int index = index_of(self.device());
    const int64_t m = self.sizes()[0];
    const int64_t n = vec2.sizes()[0];
    Tensor out = empty_on({m, n}, dtype, index);
    if (out.numel() == 0) return out;
    Tensor a = compute_operand(self, dtype);
    Tensor b = compute_operand(vec2, dtype);
    if (dtype == DType::BFloat16) {
        // CANN aclnnGer does not implement DT_BFLOAT16 (EZ1001); broadcast
        // outer product via aclnnMul runs natively in BF16 in a single kernel.
        if (!a.is_contiguous()) a = contiguous_on_device(a);
        if (!b.is_contiguous()) b = contiguous_on_device(b);
        Tensor a2 = a.view({m, 1});
        Tensor b2 = b.view({1, n});
        AclArgs args;
        mul_api.run(index, args.tensor(a2), args.tensor(b2), args.tensor(out));
        return out;
    }
    AclArgs args;
    const AclTensorRef ar = args.tensor(a);
    const AclTensorRef br = args.tensor(b);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, ar, br, outr);
    return out;
}

// -- slogdet and the Cholesky factor ------------------------------------------

// The sign and the logarithm of the absolute determinant, one pair per batch
// entry of the square matrices.
std::tuple<Tensor, Tensor> slogdet_kernel(const Tensor& self) {
    static const OpApi api("aclnnSlogdet");
    const bool native = self.device().is_privateuse1() && self.dim() >= 2 &&
                        self.dim() <= kMaxAclDims && is_native_float(self.dtype()) &&
                        !has_negative_stride(self) &&
                        self.sizes()[self.dim() - 1] == self.sizes()[self.dim() - 2] &&
                        api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"slogdet", sig::slogdet>::call(self);
    }
    std::vector<int64_t> shape(self.sizes().begin(), self.sizes().end() - 2);
    const int index = index_of(self.device());
    Tensor sign = empty_on(shape, self.dtype(), index);
    Tensor logabsdet = empty_on(shape, self.dtype(), index);
    if (sign.numel() > 0) {
        AclArgs args;
        const AclTensorRef selfr = args.tensor(self);
        const AclTensorRef signr = shape.empty() ? args.tensor_0d(sign) : args.tensor(sign);
        const AclTensorRef logr = shape.empty() ? args.tensor_0d(logabsdet)
                                                : args.tensor(logabsdet);
        api.run(index, selfr, signr, logr);
    }
    return std::make_tuple(sign, logabsdet);
}

// The triangular factor of a symmetric positive-definite matrix; the flag
// picks which triangle of the product carries the factor.
Tensor linalg_cholesky_kernel(const Tensor& self, bool upper) {
    static const OpApi api("aclnnLinalgCholesky");
    const bool native = self.device().is_privateuse1() && self.dim() >= 2 &&
                        self.dim() <= kMaxAclDims && is_native_float(self.dtype()) &&
                        !has_negative_stride(self) &&
                        self.sizes()[self.dim() - 1] == self.sizes()[self.dim() - 2] &&
                        api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"linalg_cholesky", sig::linalg_cholesky>::call(self, upper);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(self.sizes().vec(), self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, selfr, upper, outr);
    return out;
}

// -- linalg_qr ----------------------------------------------------------------

// The orthonormal factor and the triangular factor.  ``reduced`` keeps the
// smaller inner extent, ``complete`` the full one, and ``r`` asks only for
// the triangular factor.
std::tuple<Tensor, Tensor> linalg_qr_kernel(const Tensor& self, const std::string& mode) {
    static const OpApi api("aclnnLinalgQr");
    int64_t code = -1;
    if (mode == "reduced") {
        code = 0;
    } else if (mode == "complete") {
        code = 1;
    } else if (mode == "r") {
        code = 2;
    }
    const bool dtype_ok = self.dtype() == DType::Float32 || self.dtype() == DType::Float16;
    const bool native = code >= 0 && self.device().is_privateuse1() && dtype_ok &&
                        self.dim() >= 2 && self.dim() <= kMaxAclDims &&
                        !has_negative_stride(self) && self.numel() > 0 && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"linalg_qr", sig::linalg_qr>::call(self, mode);
    }
    const int64_t m = self.sizes()[self.dim() - 2];
    const int64_t n = self.sizes()[self.dim() - 1];
    const int64_t k = std::min(m, n);
    std::vector<int64_t> batch(self.sizes().begin(), self.sizes().end() - 2);
    std::vector<int64_t> q_shape = batch;
    std::vector<int64_t> r_shape = batch;
    if (code == 0) {
        q_shape.insert(q_shape.end(), {m, k});
        r_shape.insert(r_shape.end(), {k, n});
    } else if (code == 1) {
        q_shape.insert(q_shape.end(), {m, m});
        r_shape.insert(r_shape.end(), {m, n});
    } else {
        // The triangular-factor-only form returns no orthonormal factor.
        q_shape = {0};
        r_shape.insert(r_shape.end(), {k, n});
    }
    const int index = index_of(self.device());
    Tensor q = empty_on(q_shape, self.dtype(), index);
    Tensor r = empty_on(r_shape, self.dtype(), index);
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef qr = args.tensor(q);
    const AclTensorRef rr = args.tensor(r);
    api.run(index, selfr, code, qr, rr);
    return std::make_tuple(q, r);
}

// -- svd ----------------------------------------------------------------------

// The three factors the decomposition names.  ``some`` keeps the smaller inner
// extent of the two orthonormal factors; without them the singular values are
// the only answer the operator computes, and the factor shapes are the full
// ones they would have had.
std::tuple<Tensor, Tensor, Tensor> svd_kernel(const Tensor& self, bool some, bool compute_uv) {
    static const OpApi api("aclnnSvd");
    const bool native = self.device().is_privateuse1() && self.dtype() == DType::Float32 &&
                        self.dim() >= 2 && self.dim() <= kMaxAclDims &&
                        !has_negative_stride(self) && self.numel() > 0 && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"svd", sig::svd>::call(self, some, compute_uv);
    }
    const int64_t m = self.sizes()[self.dim() - 2];
    const int64_t n = self.sizes()[self.dim() - 1];
    const int64_t k = std::min(m, n);
    std::vector<int64_t> batch(self.sizes().begin(), self.sizes().end() - 2);
    std::vector<int64_t> u_shape = batch;
    std::vector<int64_t> v_shape = batch;
    std::vector<int64_t> s_shape = batch;
    u_shape.insert(u_shape.end(), {m, compute_uv && some ? k : m});
    v_shape.insert(v_shape.end(), {n, compute_uv && some ? k : n});
    s_shape.push_back(k);
    const int index = index_of(self.device());
    Tensor u = empty_on(u_shape, self.dtype(), index);
    Tensor s_out = empty_on(s_shape, self.dtype(), index);
    Tensor v = empty_on(v_shape, self.dtype(), index);
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef ur = args.tensor(u);
    const AclTensorRef sr = args.tensor(s_out);
    const AclTensorRef vr = args.tensor(v);
    api.run(index, selfr, !some, compute_uv, sr, ur, vr);
    return std::make_tuple(u, s_out, v);
}

// The singular-value decomposition behind the named-argument entry points.
// The driver only picks a strategy on the host, so a named driver defers to
// the host implementation instead of being silently ignored.
std::tuple<Tensor, Tensor, Tensor> linalg_svd_kernel(
    const Tensor& A, bool full_matrices, bool compute_uv,
    const std::optional<std::string>& driver) {
    if (driver.has_value()) {
        return cpu_fallback::Kernel<"_linalg_svd", sig::_linalg_svd>::call(
            A, full_matrices, compute_uv, driver);
    }
    std::tuple<Tensor, Tensor, Tensor> result =
        svd_kernel(A, !full_matrices, compute_uv);
    if (!compute_uv) {
        // The named form reports the factors as empty when it is asked only
        // for the values, so the buffers the operator filled are narrowed
        // away rather than handed back at their full extent.
        std::get<0>(result) = std::get<0>(result).narrow(-1, 0, 0);
        std::get<2>(result) = std::get<2>(result).narrow(-2, 0, 0);
    }
    return result;
}

// The variant that fills caller-provided buffers: the factors are computed
// once at full extent and written into the destinations, keeping their
// identity so views observe the answer.
std::tuple<Tensor, Tensor, Tensor> linalg_svd_u_kernel(
    const Tensor& A, bool full_matrices, bool compute_uv,
    const std::optional<std::string>& driver, Tensor& U, Tensor& S, Tensor& Vh) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_linalg_svd.U", sig::_linalg_svd__U>::call(
            A, full_matrices, compute_uv, driver, U, S, Vh);
    };
    if (!A.device().is_privateuse1() || driver.has_value() || !U.device().is_privateuse1() ||
        !S.device().is_privateuse1() || !Vh.device().is_privateuse1()) {
        return host();
    }
    std::tuple<Tensor, Tensor, Tensor> result =
        linalg_svd_kernel(A, full_matrices, compute_uv, driver);
    // The decomposition routes some operand shapes elsewhere; the whole
    // operator follows when the answer did not stay on the device.
    if (std::get<0>(result).device() != U.device() || std::get<1>(result).device() != S.device() ||
        std::get<2>(result).device() != Vh.device()) {
        return host();
    }
    write_out(U, std::get<0>(result));
    write_out(S, std::get<1>(result));
    write_out(Vh, std::get<2>(result));
    return std::make_tuple(U, S, Vh);
}

// The sum of the singular values of the trailing matrix.
Tensor nuclear_norm_kernel(const Tensor& self, bool keepdim) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"nuclear_norm", sig::nuclear_norm>::call(self, keepdim);
    };
    if (!self.device().is_privateuse1() || self.dtype() != DType::Float32 ||
        self.dim() < 2 || self.numel() == 0 || has_negative_stride(self) ||
        self.size(-2) == 0 || self.size(-1) == 0) {
        return host();
    }
    const Tensor values = std::get<1>(svd_kernel(self, /*some=*/true, /*compute_uv=*/false));
    if (!values.device().is_privateuse1()) return host();
    Tensor result = values.sum(std::vector<int64_t>{-1}, keepdim);
    // The reduced axis is the innermost of the trailing matrix pair, so a kept
    // axis needs the second unit extent restored.
    if (keepdim) result = result.unsqueeze(-1);
    return result.device().is_privateuse1() ? result : host();
}

// -- matrix norms -------------------------------------------------------------

// The reduced axes have to be the trailing matrix pair, so the operand keeps
// the row-major layout the device operators expect.
bool trailing_matrix_dims(const Tensor& self, const std::vector<int64_t>& dim) {
    if (self.dim() < 2 || dim.size() != 2) return false;
    const int64_t first = dim[0] < 0 ? dim[0] + self.dim() : dim[0];
    const int64_t second = dim[1] < 0 ? dim[1] + self.dim() : dim[1];
    return first == self.dim() - 2 && second == self.dim() - 1;
}

// A non-empty trailing matrix the device can read.  An explicit accumulation
// type may not widen the operand, because the operator writes its own type.
bool matrix_operand(const Tensor& self, const std::optional<DType>& dtype) {
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        self.dim() < 2 || self.dim() > kMaxAclDims || self.numel() == 0 ||
        has_negative_stride(self)) {
        return false;
    }
    return !dtype.has_value() || *dtype == DType::Undefined || *dtype == self.dtype();
}

// The largest or the smallest singular value of the trailing matrix.  The
// reduction covers the inner axis of the trailing pair, so a kept result
// restores the second unit extent.
Tensor extreme_singular_value(const Tensor& self, bool maximum, bool keepdim) {
    const Tensor values = std::get<1>(svd_kernel(self, /*some=*/true, /*compute_uv=*/false));
    if (!values.device().is_privateuse1()) return Tensor();
    const std::vector<int64_t> axis{-1};
    Tensor result = maximum ? Tensor::amax(values, axis, keepdim)
                            : Tensor::amin(values, axis, keepdim);
    if (!result.device().is_privateuse1()) return Tensor();
    if (keepdim) result = result.unsqueeze(-1);
    return result;
}

// The largest column sum, largest row sum or their smallest counterparts.  The
// axis order decides which of the two sides is summed first; a removed axis
// shifts the index of the one that follows when nothing is kept.
Tensor matrix_norm_kernel(const Tensor& self, const Scalar& ord, const std::vector<int64_t>& dim,
                          bool keepdim, std::optional<DType> dtype) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"linalg_matrix_norm", sig::linalg_matrix_norm>::call(
            self, ord, dim, keepdim, dtype);
    };
    if (!matrix_operand(self, dtype) || !trailing_matrix_dims(self, dim) || ord.isComplex()) {
        return host();
    }
    const double value = ord.toDouble();
    const double absolute = std::abs(value);
    if (absolute == 2.0) {
        if (self.dtype() != DType::Float32) return host();
        const Tensor out = extreme_singular_value(self, value > 0.0, keepdim);
        return out.defined() ? out : host();
    }
    if (absolute != 1.0 && !std::isinf(absolute)) return host();
    int64_t first = self.dim() - 2;
    int64_t second = self.dim() - 1;
    if (std::isinf(absolute)) std::swap(first, second);
    const Tensor column = self.abs().sum(std::vector<int64_t>{first}, keepdim);
    if (!column.device().is_privateuse1()) return host();
    if (!keepdim && second > first) --second;
    const std::vector<int64_t> axis{second};
    const Tensor result = value > 0.0 ? Tensor::amax(column, axis, keepdim)
                                      : Tensor::amin(column, axis, keepdim);
    return result.device().is_privateuse1() ? result : host();
}

// The Frobenius order is the vector norm over both matrix axes; the nuclear
// order sums the singular values.
Tensor matrix_norm_string_kernel(const Tensor& self, const std::string& ord,
                                 const std::vector<int64_t>& dim, bool keepdim,
                                 std::optional<DType> dtype) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"linalg_matrix_norm.str_ord",
                                    sig::linalg_matrix_norm__str_ord>::call(self, ord, dim,
                                                                            keepdim, dtype);
    };
    if (!matrix_operand(self, dtype) || !trailing_matrix_dims(self, dim)) return host();
    if (ord == "fro") {
        const std::vector<int64_t> axes{self.dim() - 2, self.dim() - 1};
        const Tensor out = self.norm(axes, 2.0, keepdim);
        return out.device().is_privateuse1() ? out : host();
    }
    if (ord == "nuc" && self.dtype() == DType::Float32) {
        return nuclear_norm_kernel(self, keepdim);
    }
    return host();
}

// -- condition numbers --------------------------------------------------------

// The ratio between the largest and the smallest singular value, read with the
// reciprocal order when the negative spectral order is asked for.
Tensor spectral_cond(const Tensor& self, bool inverted) {
    const Tensor values = std::get<1>(svd_kernel(self, /*some=*/true, /*compute_uv=*/false));
    if (!values.device().is_privateuse1()) return Tensor();
    const std::vector<int64_t> axis{-1};
    const Tensor largest = Tensor::amax(values, axis, true);
    const Tensor smallest = Tensor::amin(values, axis, true);
    if (!largest.device().is_privateuse1() || !smallest.device().is_privateuse1()) {
        return Tensor();
    }
    const Tensor ratio = inverted ? smallest.div(largest) : largest.div(smallest);
    if (!ratio.device().is_privateuse1()) return Tensor();
    return ratio.squeeze(-1);
}

// An infinite factor stays infinite even against a zero partner.
Tensor cond_finish(const Tensor& product) {
    const Scalar infinity(std::numeric_limits<double>::infinity());
    return product.nan_to_num(infinity, std::optional<Scalar>(infinity),
                              std::optional<Scalar>(-std::numeric_limits<double>::infinity()));
}

Tensor cond_kernel(const Tensor& self, const std::optional<Scalar>& p) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"linalg_cond", sig::linalg_cond>::call(self, p);
    };
    const Scalar order = p.value_or(Scalar(2));
    if (!matrix_operand(self, std::nullopt) || order.isComplex()) return host();
    const double value = order.toDouble();
    const double absolute = std::abs(value);
    if (absolute == 2.0) {
        if (self.dtype() != DType::Float32) return host();
        const Tensor out = spectral_cond(self, value < 0.0);
        return out.defined() ? out : host();
    }
    if (absolute != 1.0 && !std::isinf(absolute)) return host();
    if (self.size(-2) != self.size(-1)) return host();
    const Tensor inverse = inverse_kernel(self);
    if (!inverse.device().is_privateuse1()) return host();
    const std::vector<int64_t> dim{-2, -1};
    const Tensor forward = matrix_norm_kernel(self, order, dim, false, std::nullopt);
    if (!forward.device().is_privateuse1()) return host();
    const Tensor backward = matrix_norm_kernel(inverse, order, dim, false, std::nullopt);
    if (!backward.device().is_privateuse1()) return host();
    const Tensor product = forward.mul(backward);
    return product.device().is_privateuse1() ? cond_finish(product) : host();
}

Tensor cond_string_kernel(const Tensor& self, const std::string& p) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"linalg_cond.p_str", sig::linalg_cond__p_str>::call(self, p);
    };
    if (!matrix_operand(self, std::nullopt) || (p != "fro" && p != "nuc")) return host();
    if (self.size(-2) != self.size(-1)) return host();
    if (p == "nuc") {
        if (self.dtype() != DType::Float32) return host();
        const Tensor values = std::get<1>(svd_kernel(self, /*some=*/true, /*compute_uv=*/false));
        if (!values.device().is_privateuse1()) return host();
        const std::vector<int64_t> axis{-1};
        const Tensor total = values.sum(axis, false);
        const Tensor reciprocal = values.reciprocal().sum(axis, false);
        if (!total.device().is_privateuse1() || !reciprocal.device().is_privateuse1()) {
            return host();
        }
        const Tensor out = total.mul(reciprocal);
        return out.device().is_privateuse1() ? out : host();
    }
    const Tensor inverse = inverse_kernel(self);
    if (!inverse.device().is_privateuse1()) return host();
    const std::vector<int64_t> dim{-2, -1};
    const Tensor forward = matrix_norm_string_kernel(self, p, dim, false, std::nullopt);
    if (!forward.device().is_privateuse1()) return host();
    const Tensor backward = matrix_norm_string_kernel(inverse, p, dim, false, std::nullopt);
    if (!backward.device().is_privateuse1()) return host();
    const Tensor product = forward.mul(backward);
    return product.device().is_privateuse1() ? cond_finish(product) : host();
}

// -- matrix rank --------------------------------------------------------------

// The machine epsilon of the accumulation type, used as the relative
// tolerance when none is asked for.
double machine_epsilon(DType dtype) {
    switch (dtype) {
        case DType::Float64: return std::numeric_limits<double>::epsilon();
        case DType::Float16: return 0.0009765625;
        case DType::BFloat16: return 0.0078125;
        default: return std::numeric_limits<float>::epsilon();
    }
}

// The number of singular values above max(atol, rtol * largest).  The count is
// taken in float and then widened to the 64-bit result type, which is exact
// because a rank never approaches the float mantissa.
std::optional<Tensor> rank_on_device(const Tensor& self, double atol, double rtol) {
    if (!matrix_operand(self, std::nullopt) || self.dtype() != DType::Float32) {
        return std::nullopt;
    }
    const Tensor values = std::get<1>(svd_kernel(self, /*some=*/true, /*compute_uv=*/false));
    if (!values.device().is_privateuse1()) return std::nullopt;
    const std::vector<int64_t> axis{-1};
    const Tensor largest = Tensor::amax(values, axis, true);
    if (!largest.device().is_privateuse1()) return std::nullopt;
    const Tensor scaled = largest.mul(Scalar(rtol));
    if (!scaled.device().is_privateuse1()) return std::nullopt;
    const Tensor threshold = Tensor::where(scaled.lt(Scalar(atol)), Scalar(atol), scaled);
    if (!threshold.device().is_privateuse1()) return std::nullopt;
    const Tensor above = values.gt(threshold);
    if (!above.device().is_privateuse1()) return std::nullopt;
    const Tensor counted = cast_on_device(above, self.dtype()).sum(axis, false);
    if (!counted.device().is_privateuse1()) return std::nullopt;
    return cast_on_device(counted, DType::Int64);
}

// The relative tolerance the family falls back on when none is given.
double default_rtol(const Tensor& self, bool has_atol, double atol) {
    if (has_atol && atol > 0.0) return 0.0;
    return machine_epsilon(self.dtype()) *
           static_cast<double>(std::max(self.size(-1), self.size(-2)));
}

Tensor matrix_rank_kernel(const Tensor& self, double tol, bool hermitian) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"linalg_matrix_rank", sig::linalg_matrix_rank>::call(
            self, tol, hermitian);
    };
    if (hermitian) return host();
    if (auto r = rank_on_device(self, tol, 0.0)) return *r;
    return host();
}

// A tolerance that lives in host memory, so it can be read without a device
// round-trip; a tolerance on the device defers to the host kernel.
bool host_tolerance(const Tensor& tol, double* value) {
    if (!tol.device().is_cpu() || tol.numel() != 1) return false;
    *value = tol.item().toDouble();
    return true;
}

Tensor matrix_rank_tol_tensor_kernel(const Tensor& input, const Tensor& tol, bool hermitian) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"linalg_matrix_rank.tol_tensor",
                                    sig::linalg_matrix_rank__tol_tensor>::call(input, tol,
                                                                               hermitian);
    };
    double value = 0.0;
    if (hermitian || !host_tolerance(tol, &value)) return host();
    if (auto r = rank_on_device(input, value, 0.0)) return *r;
    return host();
}

Tensor matrix_rank_atol_rtol_float_kernel(const Tensor& self, std::optional<double> atol,
                                          std::optional<double> rtol, bool hermitian) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"linalg_matrix_rank.atol_rtol_float",
                                    sig::linalg_matrix_rank__atol_rtol_float>::call(
            self, atol, rtol, hermitian);
    };
    if (hermitian || !self.device().is_privateuse1() || self.dim() < 2) return host();
    const double absolute = atol.value_or(0.0);
    const double relative = rtol.value_or(default_rtol(self, atol.has_value(), absolute));
    if (auto r = rank_on_device(self, absolute, relative)) return *r;
    return host();
}

Tensor matrix_rank_atol_rtol_tensor_kernel(const Tensor& input, const std::optional<Tensor>& atol,
                                           const std::optional<Tensor>& rtol, bool hermitian) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"linalg_matrix_rank.atol_rtol_tensor",
                                    sig::linalg_matrix_rank__atol_rtol_tensor>::call(
            input, atol, rtol, hermitian);
    };
    if (hermitian || !input.device().is_privateuse1() || input.dim() < 2) return host();
    const bool has_atol = atol.has_value() && atol->defined();
    const bool has_rtol = rtol.has_value() && rtol->defined();
    double absolute = 0.0;
    if (has_atol && !host_tolerance(*atol, &absolute)) return host();
    double relative = 0.0;
    if (has_rtol && !host_tolerance(*rtol, &relative)) return host();
    if (!has_rtol) relative = default_rtol(input, has_atol, absolute);
    if (auto r = rank_on_device(input, absolute, relative)) return *r;
    return host();
}

// -- triangular_solve ---------------------------------------------------------

// Solving against a triangular operand returns the solution and the
// triangular operand's own copy; the batch of the triangular operand has to
// be the one the solution carries, which is the shape both outputs describe.
std::tuple<Tensor, Tensor> triangular_solve_kernel(const Tensor& self, const Tensor& A, bool upper,
                                                   bool transpose, bool unitriangular) {
    static const OpApi api("aclnnTriangularSolve");
    const bool native = self.device().is_privateuse1() && A.device().is_privateuse1() &&
                        self.dtype() == DType::Float32 && A.dtype() == DType::Float32 &&
                        self.dim() >= 2 && self.dim() <= kMaxAclDims && A.dim() >= 2 &&
                        A.dim() <= kMaxAclDims && !has_negative_stride(self) &&
                        !has_negative_stride(A) && self.numel() > 0 && A.numel() > 0 &&
                        A.sizes()[A.dim() - 1] == A.sizes()[A.dim() - 2] && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"triangular_solve", sig::triangular_solve>::call(
            self, A, upper, transpose, unitriangular);
    }
    std::vector<int64_t> batch_a(A.sizes().begin(), A.sizes().end() - 2);
    std::vector<int64_t> batch_self(self.sizes().begin(), self.sizes().end() - 2);
    std::vector<int64_t> batch = broadcast_shapes(batch_a, batch_self);
    // The operator fills the triangular copy in the broadcast batch; the
    // answer is that copy only when the operand's own batch is already it.
    if (batch != batch_a || batch.size() + 2 > kMaxAclDims) {
        return cpu_fallback::Kernel<"triangular_solve", sig::triangular_solve>::call(
            self, A, upper, transpose, unitriangular);
    }
    std::vector<int64_t> x_shape = batch;
    x_shape.push_back(self.sizes()[self.dim() - 2]);
    x_shape.push_back(self.sizes()[self.dim() - 1]);
    const int index = index_of(self.device());
    Tensor x = empty_on(x_shape, self.dtype(), index);
    Tensor m = empty_on(A.sizes().vec(), A.dtype(), index);
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef ar = args.tensor(A);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef mr = args.tensor(m);
    api.run(index, selfr, ar, upper, transpose, unitriangular, xr, mr);
    return std::make_tuple(x, m);
}

// -- the three-wide vector product -------------------------------------------

Tensor linalg_cross_kernel(const Tensor& self, const Tensor& other, int64_t dim) {
    static const OpApi api("aclnnLinalgCross");
    if (!native_pair(self, other) || self.dim() != other.dim() || !api.valid()) {
        return cpu_fallback::Kernel<"linalg_cross", sig::linalg_cross>::call(self, other, dim);
    }
    const int64_t nd = self.dim();
    const int64_t axis = dim < 0 ? dim + nd : dim;
    TP_CHECK(axis >= 0 && axis < nd, "linalg_cross: dimension ", dim, " out of range for rank ",
             nd);
    TP_CHECK(self.sizes()[axis] == 3 && other.sizes()[axis] == 3,
             "linalg_cross: the product axis must hold three elements, got ",
             self.sizes()[axis], " and ", other.sizes()[axis]);
    const std::vector<int64_t> shape = broadcast_shapes(self.sizes(), other.sizes());
    if (shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"linalg_cross", sig::linalg_cross>::call(self, other, dim);
    }
    const int index = index_of(self.device());
    Tensor out = empty_on(shape, self.dtype(), index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef xr = args.tensor(self);
    const AclTensorRef yr = args.tensor(other);
    const AclTensorRef outr = args.tensor(out);
    api.run(index, xr, yr, axis, outr);
    return out;
}

// The named spelling of the three-wide product: an explicit axis is the only
// form forwarded to the device operator, because the implicit axis depends on
// the first extent of three and that rule stays on the host.
Tensor cross_kernel(const Tensor& self, const Tensor& other, std::optional<int64_t> dim) {
    if (!dim.has_value()) {
        return cpu_fallback::Kernel<"cross", sig::cross>::call(self, other, dim);
    }
    return linalg_cross_kernel(self, other, *dim);
}

// -- cholesky, the named spellings -------------------------------------------

// The plain name takes the same operand and the same triangle flag as the
// fully qualified one.
Tensor cholesky_kernel(const Tensor& self, bool upper) {
    return linalg_cholesky_kernel(self, upper);
}

// The factor together with a per-matrix status word.  Every entry of the
// status is zero when the factorization succeeded, and a matrix that is not
// positive definite makes the operator refuse, which is exactly what the
// raising form of the check asks for.  The non-raising form has to carry the
// failing index back instead, so only the raising form stays on the device.
std::tuple<Tensor, Tensor> linalg_cholesky_ex_kernel(const Tensor& A, bool upper,
                                                     bool check_errors) {
    static const OpApi api("aclnnLinalgCholesky");
    const bool native = check_errors && A.device().is_privateuse1() && A.dim() >= 2 &&
                        A.dim() <= kMaxAclDims && is_native_float(A.dtype()) &&
                        !has_negative_stride(A) &&
                        A.sizes()[A.dim() - 1] == A.sizes()[A.dim() - 2] && api.valid();
    if (!native) {
        return cpu_fallback::Kernel<"linalg_cholesky_ex", sig::linalg_cholesky_ex>::call(
            A, upper, check_errors);
    }
    const int index = index_of(A.device());
    Tensor factor = empty_on(A.sizes().vec(), A.dtype(), index);
    const std::vector<int64_t> batch(A.sizes().begin(), A.sizes().end() - 2);
    Tensor info = Tensor::zeros(batch, DType::Int32, A.device());
    if (factor.numel() == 0) return std::make_tuple(factor, info);
    AclArgs args;
    const AclTensorRef ar = args.tensor(A);
    const AclTensorRef fr = args.tensor(factor);
    api.run(index, ar, upper, fr);
    return std::make_tuple(factor, info);
}

// -- solving against a Cholesky factor ---------------------------------------

// A matrix described by its triangular factor is solved in two passes over
// that factor: the triangle the factor occupies first (transposed for an
// upper factor), then the opposite triangle against the intermediate answer.
// A pass that leaves the device ends the composition, and the whole solve is
// redone by the host kernel so the answer keeps one device.
Tensor cholesky_solve_kernel(const Tensor& self, const Tensor& input2, bool upper) {
    if (self.device().is_privateuse1() && input2.device().is_privateuse1() &&
        self.dtype() == DType::Float32 && input2.dtype() == DType::Float32) {
        auto first = triangular_solve_kernel(self, input2, upper, upper, false);
        if (std::get<0>(first).device().is_privateuse1()) {
            auto second =
                triangular_solve_kernel(std::get<0>(first), input2, upper, !upper, false);
            if (std::get<0>(second).device().is_privateuse1()) return std::get<0>(second);
        }
    }
    return cpu_fallback::Kernel<"cholesky_solve", sig::cholesky_solve>::call(self, input2, upper);
}

// The inverse of a positive-definite matrix that is given by its triangular
// factor is the solution of the factor against the identity.
Tensor cholesky_inverse_kernel(const Tensor& self, bool upper) {
    const bool native = self.device().is_privateuse1() && self.dtype() == DType::Float32 &&
                        self.dim() >= 2 && self.dim() <= kMaxAclDims && self.numel() > 0 &&
                        !has_negative_stride(self) &&
                        self.sizes()[self.dim() - 1] == self.sizes()[self.dim() - 2];
    if (native) {
        const int64_t n = self.sizes()[self.dim() - 1];
        Tensor eye = Tensor::eye(n, n, DType::Float32, self.device());
        auto first = triangular_solve_kernel(eye, self, upper, upper, false);
        if (std::get<0>(first).device().is_privateuse1()) {
            auto second = triangular_solve_kernel(std::get<0>(first), self, upper, !upper, false);
            if (std::get<0>(second).device().is_privateuse1()) return std::get<0>(second);
        }
    }
    return cpu_fallback::Kernel<"cholesky_inverse", sig::cholesky_inverse>::call(self, upper);
}

// -- matrix powers -----------------------------------------------------------

// A square matrix raised to an exponent: a negative exponent inverts the
// matrix first, and the exponent's binary digits drive the squaring.  The
// zero exponent is the identity broadcast over the batch.
Tensor matrix_power_kernel(const Tensor& self, int64_t n) {
    const bool native = self.device().is_privateuse1() && self.dim() >= 2 &&
                        self.dim() <= kMaxAclDims && is_native_float(self.dtype()) &&
                        !has_negative_stride(self) && self.numel() > 0 &&
                        self.sizes()[self.dim() - 1] == self.sizes()[self.dim() - 2];
    if (!native || n == std::numeric_limits<int64_t>::min()) {
        return cpu_fallback::Kernel<"matrix_power", sig::matrix_power>::call(self, n);
    }
    const int64_t exponent = n;
    if (n == 0) {
        const int64_t order = self.sizes()[self.dim() - 1];
        Tensor eye = Tensor::eye(order, order, self.dtype(), self.device());
        if (self.dim() == 2) return eye;
        return eye.expand(self.sizes().vec()).clone();
    }
    if (n == 1) return self.clone();
    Tensor base = self;
    if (n < 0) {
        base = inverse_kernel(self);
        if (!base.device().is_privateuse1()) {
            return cpu_fallback::Kernel<"matrix_power", sig::matrix_power>::call(self, exponent);
        }
        if (n == -1) return base;
        n = -n;
    }
    Tensor square;
    Tensor result;
    while (n > 0) {
        const int64_t bit = n % 2;
        n /= 2;
        square = square.defined() ? matmul_kernel(square, square) : base;
        if (bit == 1) result = result.defined() ? matmul_kernel(result, square) : square;
    }
    if (!result.defined() || !result.device().is_privateuse1()) {
        return cpu_fallback::Kernel<"matrix_power", sig::matrix_power>::call(self, exponent);
    }
    return result;
}

// -- contractions and products of two operands -------------------------------

// The outer product of two vectors is the rank-one product the operator
// library already runs; a mixed-type or non-vector pair stays with the host,
// whose rules for those cases are its own.
Tensor outer_kernel(const Tensor& self, const Tensor& vec2) {
    const bool native = self.device().is_privateuse1() && vec2.device().is_privateuse1() &&
                        self.dim() == 1 && vec2.dim() == 1 &&
                        self.dtype() == vec2.dtype() && is_native_float(self.dtype()) &&
                        !has_negative_stride(self) && !has_negative_stride(vec2);
    if (native) {
        Tensor out = ger_kernel(self, vec2);
        if (out.device().is_privateuse1()) return out;
    }
    return cpu_fallback::Kernel<"outer", sig::outer>::call(self, vec2);
}

// The contraction of the trailing axis: vectors take the dot product, and
// higher ranks flatten their leading axes into one product against the
// transposed partner before the result shape is restored.
Tensor inner_kernel(const Tensor& self, const Tensor& other) {
    const bool native = self.device().is_privateuse1() && other.device().is_privateuse1() &&
                        self.dtype() == other.dtype() && is_native_float(self.dtype()) &&
                        !has_negative_stride(self) && !has_negative_stride(other) &&
                        self.dim() >= 1 && other.dim() >= 1 && self.dim() <= kMaxAclDims &&
                        other.dim() <= kMaxAclDims &&
                        self.sizes()[self.dim() - 1] == other.sizes()[other.dim() - 1];
    if (!native) {
        return cpu_fallback::Kernel<"inner", sig::inner>::call(self, other);
    }
    const int64_t n = self.sizes()[self.dim() - 1];
    if (self.dim() == 1 && other.dim() == 1) {
        Tensor out = dot_kernel(self, other);
        if (out.device().is_privateuse1()) return out;
        return cpu_fallback::Kernel<"inner", sig::inner>::call(self, other);
    }
    std::vector<int64_t> out_shape(self.sizes().begin(), self.sizes().end() - 1);
    out_shape.insert(out_shape.end(), other.sizes().begin(), other.sizes().end() - 1);
    if (n == 0 || out_shape.size() > kMaxAclDims) {
        return cpu_fallback::Kernel<"inner", sig::inner>::call(self, other);
    }
    int64_t rows_self = 1;
    for (int64_t i = 0; i + 1 < self.dim(); ++i) rows_self *= self.sizes()[i];
    int64_t rows_other = 1;
    for (int64_t i = 0; i + 1 < other.dim(); ++i) rows_other *= other.sizes()[i];
    Tensor a = self.reshape({rows_self, n});
    Tensor b = other.reshape({rows_other, n}).transpose(0, 1);
    Tensor product = matmul_kernel(a, b);
    if (!product.device().is_privateuse1()) {
        return cpu_fallback::Kernel<"inner", sig::inner>::call(self, other);
    }
    return product.reshape(out_shape);
}

// -- gradients of the contractions -------------------------------------------

// Every operand of these adjoints is a dense floating-point tensor the cube
// can read; anything else takes the host.
bool native_gradient_operand(const Tensor& t) {
    return t.device().is_privateuse1() && is_native_float(t.dtype()) &&
           t.dim() <= kMaxAclDims && !has_negative_stride(t);
}

// Fold ``input`` onto ``target`` by summing every axis the target broadcast
// over -- the leading axes the target does not have included -- and viewing
// the kept extents back to the target shape.  A size the target cannot
// broadcast to is not this path's to answer.
std::optional<Tensor> sum_to_shape_device(const Tensor& input,
                                          const std::vector<int64_t>& target) {
    const std::vector<int64_t> source = input.sizes().vec();
    if (target.size() > source.size()) return std::nullopt;
    const int64_t leading = static_cast<int64_t>(source.size()) -
                            static_cast<int64_t>(target.size());
    std::vector<int64_t> dims;
    for (int64_t i = 0; i < leading; ++i) dims.push_back(i);
    for (size_t i = 0; i < target.size(); ++i) {
        const int64_t extent = source[static_cast<size_t>(leading) + i];
        if (target[i] != 1 && target[i] != extent) return std::nullopt;
        if (target[i] == 1 && extent != 1) {
            dims.push_back(leading + static_cast<int64_t>(i));
        }
    }
    if (dims.empty()) {
        return source == target ? input : input.reshape(target);
    }
    Tensor folded = input.sum(dims, /*keepdim=*/true);
    if (!folded.device().is_privateuse1()) return std::nullopt;
    return folded.reshape(target);
}

// The gradient of one product operand is the incoming gradient contracted
// with the other operand.  A vector operand is lifted to a row or a column
// for the product and lowered again afterwards; the batch axes the product
// broadcast over are summed back onto the operand's shape.
Tensor matmul_backward_self_kernel(const Tensor& grad_output, const Tensor& self,
                                   const Tensor& other) {
    auto host = [&] {
        return cpu_fallback::Kernel<"matmul_backward_self",
                                    sig::matmul_backward_self>::call(grad_output, self, other);
    };
    if (!native_gradient_operand(grad_output) || !native_gradient_operand(self) ||
        !native_gradient_operand(other) || grad_output.dtype() != other.dtype()) {
        return host();
    }
    const bool self_vector = self.dim() == 1;
    const bool other_vector = other.dim() == 1;
    const Tensor self_matrix = self_vector ? self.unsqueeze(0) : self;
    const Tensor other_matrix = other_vector ? other.unsqueeze(-1) : other;
    Tensor grad_matrix = grad_output;
    if (self_vector && other_vector) {
        grad_matrix = grad_output.unsqueeze(0).unsqueeze(0);
    } else if (self_vector) {
        grad_matrix = grad_output.unsqueeze(-2);
    } else if (other_vector) {
        grad_matrix = grad_output.unsqueeze(-1);
    }
    Tensor grad = matmul_kernel(grad_matrix, other_matrix.transpose(-2, -1));
    if (!grad.device().is_privateuse1()) return host();
    const std::optional<Tensor> folded =
        sum_to_shape_device(grad, self_matrix.sizes().vec());
    if (!folded) return host();
    grad = *folded;
    if (self_vector) grad = grad.squeeze(0);
    if (grad.dtype() != self.dtype()) grad = cast_on_device(grad, self.dtype());
    return grad.device().is_privateuse1() ? grad : host();
}

Tensor matmul_backward_other_kernel(const Tensor& grad_output, const Tensor& self,
                                    const Tensor& other) {
    auto host = [&] {
        return cpu_fallback::Kernel<"matmul_backward_other",
                                    sig::matmul_backward_other>::call(grad_output, self, other);
    };
    if (!native_gradient_operand(grad_output) || !native_gradient_operand(self) ||
        !native_gradient_operand(other) || grad_output.dtype() != self.dtype()) {
        return host();
    }
    const bool self_vector = self.dim() == 1;
    const bool other_vector = other.dim() == 1;
    const Tensor self_matrix = self_vector ? self.unsqueeze(0) : self;
    const Tensor other_matrix = other_vector ? other.unsqueeze(-1) : other;
    Tensor grad_matrix = grad_output;
    if (self_vector && other_vector) {
        grad_matrix = grad_output.unsqueeze(0).unsqueeze(0);
    } else if (self_vector) {
        grad_matrix = grad_output.unsqueeze(-2);
    } else if (other_vector) {
        grad_matrix = grad_output.unsqueeze(-1);
    }
    Tensor grad = matmul_kernel(self_matrix.transpose(-2, -1), grad_matrix);
    if (!grad.device().is_privateuse1()) return host();
    const std::optional<Tensor> folded =
        sum_to_shape_device(grad, other_matrix.sizes().vec());
    if (!folded) return host();
    grad = *folded;
    if (other_vector) grad = grad.squeeze(-1);
    if (grad.dtype() != other.dtype()) grad = cast_on_device(grad, other.dtype());
    return grad.device().is_privateuse1() ? grad : host();
}

// The contraction of the trailing axis in reverse: the product of the
// incoming gradient with the other operand, viewed back to the operand's
// shape.  Both operands are flattened to (rows, n) the way the forward
// contraction reads them; a scalar operand contracts to a single answer.
int64_t inner_rows_of(const Tensor& t) {
    int64_t rows = 1;
    for (int64_t d = 0; d + 1 < t.dim(); ++d) rows *= t.sizes()[d];
    return rows;
}

Tensor inner_backward_self_kernel(const Tensor& grad_output, const Tensor& self,
                                  const Tensor& other) {
    auto host = [&] {
        return cpu_fallback::Kernel<"inner_backward_self",
                                    sig::inner_backward_self>::call(grad_output, self, other);
    };
    if (!native_gradient_operand(grad_output) || !native_gradient_operand(self) ||
        !native_gradient_operand(other) || grad_output.dtype() != self.dtype() ||
        grad_output.dtype() != other.dtype()) {
        return host();
    }
    const std::vector<int64_t> shape = self.sizes().vec();
    if (self.dim() == 0) {
        Tensor total = grad_output.mul(other).sum();
        if (!total.device().is_privateuse1()) return host();
        return total.reshape(shape);
    }
    if (other.dim() == 0) return grad_output.mul(other);
    const int64_t rows_a = inner_rows_of(self);
    const int64_t rows_b = inner_rows_of(other);
    const int64_t inner = other.sizes()[other.dim() - 1];
    Tensor grad2 = grad_output.reshape({rows_a, rows_b});
    Tensor out = matmul_kernel(grad2, other.reshape({rows_b, inner})).reshape(shape);
    return out.device().is_privateuse1() ? out : host();
}

Tensor inner_backward_other_kernel(const Tensor& grad_output, const Tensor& self,
                                   const Tensor& other) {
    auto host = [&] {
        return cpu_fallback::Kernel<"inner_backward_other",
                                    sig::inner_backward_other>::call(grad_output, self, other);
    };
    if (!native_gradient_operand(grad_output) || !native_gradient_operand(self) ||
        !native_gradient_operand(other) || grad_output.dtype() != self.dtype() ||
        grad_output.dtype() != other.dtype()) {
        return host();
    }
    const std::vector<int64_t> shape = other.sizes().vec();
    if (other.dim() == 0) {
        Tensor total = grad_output.mul(self).sum();
        if (!total.device().is_privateuse1()) return host();
        return total.reshape(shape);
    }
    if (self.dim() == 0) return grad_output.mul(self);
    const int64_t rows_a = inner_rows_of(self);
    const int64_t rows_b = inner_rows_of(other);
    const int64_t inner = self.sizes()[self.dim() - 1];
    Tensor grad2 = grad_output.reshape({rows_a, rows_b});
    Tensor out = matmul_kernel(grad2.transpose(0, 1), self.reshape({rows_a, inner}))
                     .reshape(shape);
    return out.device().is_privateuse1() ? out : host();
}

// The Kronecker product interleaves one factor into every position of the
// other, which is a broadcast product over interleaved extents followed by a
// view back to the combined shape.
Tensor kron_kernel(const Tensor& self, const Tensor& other) {    const int64_t maxdim = std::max(self.dim(), other.dim());
    const bool native = self.device().is_privateuse1() && other.device().is_privateuse1() &&
                        self.dtype() == other.dtype() && is_native_float(self.dtype()) &&
                        !has_negative_stride(self) && !has_negative_stride(other) &&
                        2 * maxdim <= kMaxAclDims;
    if (!native) {
        return cpu_fallback::Kernel<"kron", sig::kron>::call(self, other);
    }
    const int64_t pad_self = maxdim - self.dim();
    const int64_t pad_other = maxdim - other.dim();
    std::vector<int64_t> a_shape(2 * maxdim);
    std::vector<int64_t> b_shape(2 * maxdim);
    std::vector<int64_t> result_shape(maxdim);
    for (int64_t i = 0; i < maxdim; ++i) {
        a_shape[2 * i] = i >= pad_self ? self.sizes()[i - pad_self] : 1;
        a_shape[2 * i + 1] = 1;
        b_shape[2 * i] = 1;
        b_shape[2 * i + 1] = i >= pad_other ? other.sizes()[i - pad_other] : 1;
        result_shape[i] = a_shape[2 * i] * b_shape[2 * i + 1];
    }
    Tensor product = self.reshape(a_shape).mul(other.reshape(b_shape));
    if (!product.device().is_privateuse1()) {
        return cpu_fallback::Kernel<"kron", sig::kron>::call(self, other);
    }
    return product.reshape(result_shape);
}

// -- triangular systems ------------------------------------------------------

// A triangular system in the operand's own precision.  The operator solves
// A X = B for a triangular A; a right-side system is the transposed left
// system, X A = B  <=>  A^T X^T = B^T.
Tensor solve_triangular_kernel(const Tensor& A, const Tensor& B, bool upper, bool left,
                               bool unitriangular) {
    static const OpApi api("aclnnTriangularSolve");
    auto host = [&]() {
        return cpu_fallback::Kernel<"linalg_solve_triangular",
                                    sig::linalg_solve_triangular>::call(A, B, upper, left,
                                                                        unitriangular);
    };
    const bool real = A.dtype() == DType::Float32 || A.dtype() == DType::Float64;
    if (!api.valid() || !A.device().is_privateuse1() || !B.device().is_privateuse1() ||
        !real || A.dtype() != B.dtype() || A.dim() < 2 || B.dim() < 2 ||
        A.dim() > kMaxAclDims || B.dim() > kMaxAclDims ||
        A.sizes()[A.dim() - 1] != A.sizes()[A.dim() - 2] || has_negative_stride(A) ||
        has_negative_stride(B) || (unitriangular && A.dtype() != DType::Float32)) {
        return host();
    }
    const int64_t n = A.sizes()[A.dim() - 1];
    if (left ? B.sizes()[B.dim() - 2] != n : B.sizes()[B.dim() - 1] != n) return host();
    const int64_t rhs = left ? B.sizes()[B.dim() - 1] : B.sizes()[B.dim() - 2];
    const std::vector<int64_t> batch_a(A.sizes().begin(), A.sizes().end() - 2);
    const std::vector<int64_t> batch_b(B.sizes().begin(), B.sizes().end() - 2);
    const std::vector<int64_t> batch =
        broadcast_shapes(IntArrayRef(batch_a), IntArrayRef(batch_b));
    if (static_cast<int64_t>(batch.size()) + 2 > kMaxAclDims) return host();
    std::vector<int64_t> a_shape = batch;
    a_shape.push_back(n);
    a_shape.push_back(n);
    std::vector<int64_t> b_shape = batch;
    if (left) {
        b_shape.push_back(n);
        b_shape.push_back(rhs);
    } else {
        b_shape.push_back(rhs);
        b_shape.push_back(n);
    }
    const Tensor a = A.sizes().vec() == a_shape ? A : A.expand(a_shape);
    const Tensor b = B.sizes().vec() == b_shape ? B : B.expand(b_shape);
    if (!a.device().is_privateuse1() || !b.device().is_privateuse1()) return host();
    const int index = index_of(A.device());
    std::vector<int64_t> x_shape = batch;
    x_shape.push_back(n);
    x_shape.push_back(rhs);
    Tensor x = empty_on(x_shape, A.dtype(), index);
    Tensor work = empty_on(a_shape, A.dtype(), index);
    const Tensor bt = left ? b : b.transpose(-2, -1);
    const Tensor at = left ? a : a.transpose(-2, -1);
    const bool solve_upper = left ? upper : !upper;
    AclArgs args;
    const AclTensorRef br = args.tensor(bt);
    const AclTensorRef ar = args.tensor(at);
    const AclTensorRef xr = args.tensor(x);
    const AclTensorRef wr = args.tensor(work);
    api.run(index, br, ar, solve_upper, false, unitriangular, xr, wr);
    const Tensor out = left ? x : x.transpose(-2, -1);
    return out.device().is_privateuse1() ? out : host();
}

// -- matrix chain products ---------------------------------------------------

// The product of a chain of matrices, associated by the cheapest pairwise
// order so the intermediate extents stay small.  A leading or trailing vector
// enters as a row or a column and the result returns to rank zero when both
// ends are vectors.
Tensor multi_dot_kernel(const std::vector<Tensor>& tensors) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"linalg_multi_dot", sig::linalg_multi_dot>::call(tensors);
    };
    const size_t count = tensors.size();
    if (count < 2) return host();
    const Tensor& first = tensors.front();
    const Tensor& last = tensors.back();
    if (!first.defined() || !last.defined()) return host();
    const bool first_vector = first.dim() == 1;
    const bool last_vector = last.dim() == 1;
    if ((!first_vector && first.dim() != 2) || (!last_vector && last.dim() != 2)) return host();
    for (size_t i = 0; i < count; ++i) {
        const Tensor& t = tensors[i];
        if (!t.defined() || !t.device().is_privateuse1() || t.dtype() != first.dtype() ||
            !is_native_float(t.dtype()) || has_negative_stride(t)) {
            return host();
        }
        if (i > 0 && i + 1 < count && t.dim() != 2) return host();
    }
    std::vector<Tensor> matrices(count);
    std::vector<int64_t> output_shape;
    matrices[0] = first_vector ? first.unsqueeze(0) : first;
    matrices[count - 1] = last_vector ? last.unsqueeze(-1) : last;
    if (!first_vector) output_shape.push_back(first.sizes()[0]);
    if (!last_vector) output_shape.push_back(last.sizes()[last.dim() - 1]);
    for (size_t i = 1; i + 1 < count; ++i) matrices[i] = tensors[i];
    for (size_t i = 1; i < count; ++i) {
        if (matrices[i - 1].sizes()[1] != matrices[i].sizes()[0]) {
            return cpu_fallback::Kernel<"linalg_multi_dot", sig::linalg_multi_dot>::call(
                tensors);
        }
    }
    std::vector<int64_t> dimensions(count + 1);
    dimensions[0] = matrices[0].sizes()[0];
    for (size_t i = 0; i < count; ++i) dimensions[i + 1] = matrices[i].sizes()[1];
    std::vector<std::vector<int64_t>> costs(count, std::vector<int64_t>(count, 0));
    std::vector<std::vector<size_t>> splits(count, std::vector<size_t>(count, 0));
    for (size_t length = 2; length <= count; ++length) {
        for (size_t start = 0; start + length <= count; ++start) {
            const size_t end = start + length - 1;
            int64_t best = std::numeric_limits<int64_t>::max();
            for (size_t middle = start; middle < end; ++middle) {
                const int64_t candidate =
                    costs[start][middle] + costs[middle + 1][end] +
                    dimensions[start] * dimensions[middle + 1] * dimensions[end + 1];
                if (candidate < best) {
                    best = candidate;
                    splits[start][end] = middle;
                }
            }
            costs[start][end] = best;
        }
    }
    std::function<Tensor(size_t, size_t)> multiply = [&](size_t start, size_t end) -> Tensor {
        if (start == end) return matrices[start];
        const size_t middle = splits[start][end];
        return matmul_kernel(multiply(start, middle), multiply(middle + 1, end));
    };
    const Tensor result = multiply(0, count - 1);
    if (!result.device().is_privateuse1()) return host();
    return result.reshape(output_shape);
}

// Each output row is one coefficient row applied to the input's first axis:
// the two operands flatten to a matrix product whose rows are the outputs.
Tensor compute_linear_combination_kernel(const Tensor& input, const Tensor& coefficients) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"_compute_linear_combination",
                                    sig::_compute_linear_combination>::call(input, coefficients);
    };
    if (!input.device().is_privateuse1() || !coefficients.device().is_privateuse1() ||
        !is_native_float(input.dtype()) || input.dim() < 1 || coefficients.dim() != 2 ||
        coefficients.size(1) != input.size(0) || coefficients.size(0) == 0 ||
        input.numel() == 0 || has_negative_stride(input) ||
        has_negative_stride(coefficients)) {
        return host();
    }
    const Tensor coeffs = compute_operand(coefficients, input.dtype());
    const int64_t rows = input.size(0);
    const Tensor flat = input.reshape({rows, input.numel() / rows});
    const Tensor product = coeffs.mm(flat);
    if (!product.device().is_privateuse1()) return host();
    std::vector<int64_t> shape = input.sizes().vec();
    shape[0] = coefficients.size(0);
    const Tensor out = product.reshape(shape);
    return out.device().is_privateuse1() ? out : host();
}

// -- grouped matrix product -------------------------------------------------

namespace ops = tensorplay::tpx::ops;

const OpApi& grouped_matmul_v5_api() {
    static const OpApi api("aclnnGroupedMatmulV5");
    return api;
}

const OpApi& grouped_matmul_v4_api() {
    static const OpApi api("aclnnGroupedMatmulV4");
    return api;
}

// One matrix of M rows on the left, a group of weight matrices on the right,
// and the cumulative row ends of each group.  Uses CANN 9.2 aclnnGroupedMatmulV5
// (with automatic fallback to aclnnGroupedMatmulV4).
Tensor grouped_mm_kernel(const Tensor& self, const Tensor& mat2, const Tensor& offs) {
    auto host = [&] {
        return cpu_fallback::Kernel<"grouped_mm", sig::grouped_mm>::call(self, mat2, offs);
    };
    const bool has_v5 = grouped_matmul_v5_api().valid();
    const bool has_v4 = grouped_matmul_v4_api().valid();
    if (!self.device().is_privateuse1() || !mat2.device().is_privateuse1() ||
        !offs.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        mat2.dtype() != self.dtype() || self.dim() != 2 || mat2.dim() != 3 ||
        offs.dim() != 1 || self.size(1) != mat2.size(1) || offs.size(0) != mat2.size(0) ||
        (offs.dtype() != DType::Int32 && offs.dtype() != DType::Int64) ||
        self.size(0) == 0 || has_negative_stride(self) || has_negative_stride(mat2) ||
        has_negative_stride(offs) || (!has_v5 && !has_v4)) {
        return host();
    }
    const int index = index_of(self.device());
    const int64_t M = self.size(0);
    const int64_t N = mat2.size(2);
    Tensor out = empty_on({M, N}, self.dtype(), index);
    Tensor group_list = offs.dtype() == DType::Int64
                            ? (offs.is_contiguous() ? offs : contiguous_on_device(offs))
                            : cast_on_device(offs, DType::Int64);
    const std::vector<Tensor> xs = {self.is_contiguous() ? self : contiguous_on_device(self)};
    const std::vector<Tensor> weights = {mat2.is_contiguous() ? mat2 : contiguous_on_device(mat2)};
    const std::vector<Tensor> none;
    const std::vector<Tensor> results = {out};
    AclArgs args;
    const AclTensorListRef xr = args.tensor_list(xs);
    const AclTensorListRef wr = args.tensor_list(weights);
    const AclTensorListRef br = args.tensor_list(none);
    const AclTensorListRef scr = args.tensor_list(none);
    const AclTensorListRef ofr = args.tensor_list(none);
    const AclTensorListRef asr = args.tensor_list(none);
    const AclTensorListRef aor = args.tensor_list(none);
    const AclTensorListRef ptr = args.tensor_list(none);
    const AclTensorRef glr = args.tensor_format(group_list, ACL_FORMAT_ND);
    const AclTensorListRef air = args.tensor_list(none);
    const AclTensorListRef aqsr = args.tensor_list(none);
    const AclTensorListRef aqor = args.tensor_list(none);
    const AclTensorListRef resr = args.tensor_list(results);
    const AclTensorListRef actr = args.tensor_list(none);
    const AclTensorListRef dqr = args.tensor_list(none);
    // Split along the M (row) axis (splitItem=3, groupType=0), cumulative group list (0), no act (0).
    if (has_v5) {
        const AclIntArrayRef tuning = args.ints({});
        grouped_matmul_v5_api().run(index, xr, wr, br, scr, ofr, asr, aor, ptr, glr, air, aqsr,
                                    aqor, static_cast<int64_t>(3), static_cast<int64_t>(0),
                                    static_cast<int64_t>(0), static_cast<int64_t>(0), tuning, resr,
                                    actr, dqr);
    } else {
        grouped_matmul_v4_api().run(index, xr, wr, br, scr, ofr, asr, aor, ptr, glr, air, aqsr,
                                    aqor, static_cast<int64_t>(3), static_cast<int64_t>(0),
                                    static_cast<int64_t>(0), static_cast<int64_t>(0), resr, actr,
                                    dqr);
    }
    return out;
}

// -- principal square root of a symmetric matrix ----------------------------

// The square root is rebuilt from the singular value decomposition of the
// symmetric matrix: for a symmetric operand the signed eigenvalue is the
// singular value times the inner product of the two singular directions, and
// the clamped square roots recombine into U diag(sqrt) V^T.
Tensor linalg_matrix_sqrth_kernel(const Tensor& self) {
    auto host = [&] { return cpu_fallback::Kernel<"linalg_matrix_sqrth",
                                                  sig::linalg_matrix_sqrth>::call(self); };
    if (!self.device().is_privateuse1() || self.dtype() != DType::Float32 ||
        self.dim() < 2 || self.dim() > 8 || self.size(-1) != self.size(-2) ||
        self.numel() == 0 || has_negative_stride(self)) {
        return host();
    }
    const Tensor lower = ops::tril(self, 0);
    const Tensor a = ops::add(lower, ops::transpose(ops::tril(self, -1), -2, -1), Scalar(1));
    auto svd = ops::_linalg_svd(a, false, true, std::nullopt);
    const Tensor& u = std::get<0>(svd);
    const Tensor& s = std::get<1>(svd);
    const Tensor& vh = std::get<2>(svd);
    const Tensor signs =
        ops::sum(ops::mul(u, ops::transpose(vh, -2, -1)), {-2}, false, DType::Undefined);
    const Tensor sqrt_eigvals = ops::sqrt(ops::clamp_min(ops::mul(s, signs), Scalar(0)));
    const Tensor rebuilt = ops::matmul(ops::mul(u, ops::unsqueeze(sqrt_eigvals, -2)), vh);
    // The reconstruction is symmetric up to round-off; make it exact.
    const Tensor symmetric = ops::add(rebuilt, ops::transpose(rebuilt, -2, -1), Scalar(1));
    return ops::mul(symmetric, Scalar(0.5));
}

// -- polar factorisation -----------------------------------------------------

// The unitary factor is the product of the two orthonormal factors; the
// Hermitian factor recombines the singular values between them.  Averaging
// the result with its transpose restores the symmetry the computation only
// carries up to round-off.
std::tuple<Tensor, Tensor> linalg_polar_kernel(const Tensor& A) {
    auto host = [&] {
        return cpu_fallback::Kernel<"linalg_polar", sig::linalg_polar>::call(A);
    };
    if (!A.device().is_privateuse1() || A.dtype() != DType::Float32 || A.dim() < 2 ||
        A.dim() > kMaxAclDims || A.numel() == 0 || A.size(-2) < A.size(-1) ||
        has_negative_stride(A)) {
        return host();
    }
    auto svd = ops::_linalg_svd(A, false, true, std::nullopt);
    const Tensor& u = std::get<0>(svd);
    const Tensor& s = std::get<1>(svd);
    const Tensor& vh = std::get<2>(svd);
    if (!u.device().is_privateuse1() || !vh.device().is_privateuse1()) return host();
    const Tensor scaled = ops::mul(ops::unsqueeze(s, -1), vh);
    Tensor h = ops::matmul(ops::transpose(vh, -2, -1), scaled);
    h = ops::mul(ops::add(h, ops::transpose(h, -2, -1), Scalar(1)), Scalar(0.5));
    const Tensor up = ops::matmul(u, vh);
    if (!h.device().is_privateuse1() || !up.device().is_privateuse1()) return host();
    return {up.contiguous(), h.contiguous()};
}

// -- tensor inverse and solve over trailing dimensions ----------------------

// Splitting the rank at ``ind`` turns the operand into the square matrix the
// trailing block indexes; inverting it and restoring the trailing block in
// front gives the tensor inverse.
Tensor linalg_tensorinv_kernel(const Tensor& self, int64_t ind) {
    auto host = [&] {
        return cpu_fallback::Kernel<"linalg_tensorinv", sig::linalg_tensorinv>::call(self, ind);
    };
    if (!self.device().is_privateuse1() ||
        (self.dtype() != DType::Float32 && self.dtype() != DType::Float16) ||
        self.dim() == 0 || self.dim() > kMaxAclDims || ind <= 0 || ind > self.dim() ||
        has_negative_stride(self) || self.numel() == 0) {
        return host();
    }
    const std::vector<int64_t> shape = self.sizes().vec();
    int64_t front = 1;
    for (int64_t i = 0; i < ind; ++i) front *= shape[static_cast<size_t>(i)];
    int64_t tail = 1;
    for (int64_t i = ind; i < static_cast<int64_t>(shape.size()); ++i)
        tail *= shape[static_cast<size_t>(i)];
    if (front == 0 || front != tail) return host();
    std::vector<int64_t> result_shape(shape.begin() + ind, shape.end());
    result_shape.insert(result_shape.end(), shape.begin(), shape.begin() + ind);
    const Tensor matrix = ops::reshape(self, {tail, front});
    const Tensor inverse = matrix.inverse();
    if (!inverse.device().is_privateuse1()) return host();
    return ops::reshape(inverse, result_shape);
}

// The right-hand side occupies the leading dimensions of the operand; the
// remaining block is the square matrix to invert, and the product with the
// flattened right-hand side is reshaped back over that block.
Tensor linalg_tensorsolve_kernel(const Tensor& self, const Tensor& other,
                                 const std::optional<std::vector<int64_t>>& dims) {
    auto host = [&] {
        return cpu_fallback::Kernel<"linalg_tensorsolve", sig::linalg_tensorsolve>::call(
            self, other, dims);
    };
    if (!self.device().is_privateuse1() || !other.device().is_privateuse1() ||
        self.dtype() != other.dtype() ||
        (self.dtype() != DType::Float32 && self.dtype() != DType::Float16) ||
        self.dim() == 0 || self.dim() > kMaxAclDims ||
        has_negative_stride(self) || has_negative_stride(other) ||
        self.numel() == 0 || other.numel() == 0) {
        return host();
    }
    Tensor working = self;
    if (dims.has_value() && !dims->empty()) {
        const int64_t ndim = self.dim();
        std::vector<int64_t> normalized;
        normalized.reserve(dims->size());
        std::vector<bool> selected(static_cast<size_t>(ndim), false);
        for (int64_t dim : *dims) {
            if (dim < 0) dim += ndim;
            if (dim < 0 || dim >= ndim || selected[static_cast<size_t>(dim)]) return host();
            selected[static_cast<size_t>(dim)] = true;
            normalized.push_back(dim);
        }
        std::vector<int64_t> destination;
        destination.reserve(normalized.size());
        const int64_t first_destination = ndim - static_cast<int64_t>(normalized.size());
        for (size_t i = 0; i < normalized.size(); ++i)
            destination.push_back(first_destination + static_cast<int64_t>(i));
        working = working.movedim(normalized, destination);
    }
    if (other.dim() > working.dim()) return host();
    const std::vector<int64_t> working_shape = working.sizes().vec();
    const auto split = working_shape.begin() + other.dim();
    const std::vector<int64_t> result_shape(split, working_shape.end());
    int64_t result_product = 1;
    for (int64_t size : result_shape) result_product *= size;
    if (result_product == 0 || result_product != other.numel()) return host();
    const Tensor matrix = ops::reshape(working, {result_product, result_product});
    const Tensor rhs = ops::reshape(other, {result_product});
    const Tensor inverse = matrix.inverse();
    if (!inverse.device().is_privateuse1()) return host();
    const Tensor solved = inverse.mv(rhs);
    if (!solved.device().is_privateuse1()) return host();
    return ops::reshape(solved, result_shape);
}

// -- chain products ----------------------------------------------------------

// The chain product takes the cheapest pairwise order, the same dynamic
// program multi_dot runs, so the intermediate extents stay small; each pair
// multiplies through the cube.  Anything that is not a stack of dense 2-D
// native-floating-point device tensors goes to the host.
Tensor chain_matmul_kernel(const std::vector<Tensor>& matrices) {
    auto host = [&]() {
        return cpu_fallback::Kernel<"chain_matmul", sig::chain_matmul>::call(matrices);
    };
    if (matrices.size() < 2) return host();
    for (const Tensor& t : matrices) {
        if (!t.defined() || !t.device().is_privateuse1() || t.dim() != 2 ||
            t.dtype() != matrices[0].dtype() || !is_native_float(t.dtype()) ||
            has_negative_stride(t)) {
            return host();
        }
    }
    Tensor out = multi_dot_kernel(matrices);
    if (!out.device().is_privateuse1()) return host();
    return out;
}

// The out form writes the folded result through the caller-provided tensor.
Tensor& chain_matmul_out_kernel(const std::vector<Tensor>& matrices, Tensor& out) {
    const Tensor value = chain_matmul_kernel(matrices);
    out.copy_(value);
    return out;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUMatmulKernels) {
    m.impl("mm", static_cast<sig::mm*>(&mm_kernel));
    m.impl("bmm", static_cast<sig::bmm*>(&bmm_kernel));
    m.impl("addmm", static_cast<sig::addmm*>(&addmm_kernel));
    m.impl("addmm_", static_cast<sig::addmm_*>(&addmm__kernel));
    m.impl("matmul", static_cast<sig::matmul*>(&matmul_kernel));
    m.impl("grouped_mm", static_cast<sig::grouped_mm*>(&grouped_mm_kernel));
    m.impl("linalg_matrix_sqrth",
           static_cast<sig::linalg_matrix_sqrth*>(&linalg_matrix_sqrth_kernel));
    m.impl("linalg_tensorinv", static_cast<sig::linalg_tensorinv*>(&linalg_tensorinv_kernel));
    m.impl("linalg_tensorsolve", static_cast<sig::linalg_tensorsolve*>(&linalg_tensorsolve_kernel));
    m.impl("linalg_polar", static_cast<sig::linalg_polar*>(&linalg_polar_kernel));
    m.impl("linear", static_cast<sig::linear*>(&linear_kernel));
    m.impl("linear_backward", static_cast<sig::linear_backward*>(&linear_backward_kernel));
    m.impl("dot", static_cast<sig::dot*>(&dot_kernel));
    m.impl("vdot", static_cast<sig::vdot*>(&vdot_kernel));
    m.impl("inverse", static_cast<sig::inverse*>(&inverse_kernel));
    m.impl("linalg_inv", static_cast<sig::linalg_inv*>(&linalg_inv_kernel));
    m.impl("linalg_inv_ex", static_cast<sig::linalg_inv_ex*>(&linalg_inv_ex_kernel));
    m.impl("linalg_solve", static_cast<sig::linalg_solve*>(&linalg_solve_kernel));
    m.impl("linalg_solve_ex", static_cast<sig::linalg_solve_ex*>(&linalg_solve_ex_kernel));
    m.impl("linalg_cross", static_cast<sig::linalg_cross*>(&linalg_cross_kernel));
    m.impl("ger", static_cast<sig::ger*>(&ger_kernel));
    m.impl("slogdet", static_cast<sig::slogdet*>(&slogdet_kernel));
    m.impl("linalg_slogdet",
           static_cast<sig::linalg_slogdet*>(&slogdet_kernel));
    m.impl("linalg_cholesky", static_cast<sig::linalg_cholesky*>(&linalg_cholesky_kernel));
    m.impl("cholesky", static_cast<sig::cholesky*>(&cholesky_kernel));
    m.impl("linalg_cholesky_ex",
           static_cast<sig::linalg_cholesky_ex*>(&linalg_cholesky_ex_kernel));
    m.impl("cholesky_solve", static_cast<sig::cholesky_solve*>(&cholesky_solve_kernel));
    m.impl("_cholesky_solve_helper",
           static_cast<sig::_cholesky_solve_helper*>(&cholesky_solve_kernel));
    m.impl("cholesky_inverse", static_cast<sig::cholesky_inverse*>(&cholesky_inverse_kernel));
    m.impl("matrix_power", static_cast<sig::matrix_power*>(&matrix_power_kernel));
    m.impl("linalg_matrix_power",
           static_cast<sig::linalg_matrix_power*>(&matrix_power_kernel));
    m.impl("outer", static_cast<sig::outer*>(&outer_kernel));
    m.impl("inner", static_cast<sig::inner*>(&inner_kernel));
    m.impl("matmul_backward_self",
           static_cast<sig::matmul_backward_self*>(&matmul_backward_self_kernel));
    m.impl("matmul_backward_other",
           static_cast<sig::matmul_backward_other*>(&matmul_backward_other_kernel));
    m.impl("inner_backward_self",
           static_cast<sig::inner_backward_self*>(&inner_backward_self_kernel));
    m.impl("inner_backward_other",
           static_cast<sig::inner_backward_other*>(&inner_backward_other_kernel));
    m.impl("kron", static_cast<sig::kron*>(&kron_kernel));
    m.impl("linalg_solve_triangular",
           static_cast<sig::linalg_solve_triangular*>(&solve_triangular_kernel));
    m.impl("linalg_multi_dot", static_cast<sig::linalg_multi_dot*>(&multi_dot_kernel));
    m.impl("_compute_linear_combination",
           static_cast<sig::_compute_linear_combination*>(&compute_linear_combination_kernel));
    m.impl("cross", static_cast<sig::cross*>(&cross_kernel));
    m.impl("linalg_qr", static_cast<sig::linalg_qr*>(&linalg_qr_kernel));
    m.impl("svd", static_cast<sig::svd*>(&svd_kernel));
    m.impl("_linalg_svd", static_cast<sig::_linalg_svd*>(&linalg_svd_kernel));
    m.impl("_linalg_svd.U", static_cast<sig::_linalg_svd__U*>(&linalg_svd_u_kernel));
    m.impl("nuclear_norm", static_cast<sig::nuclear_norm*>(&nuclear_norm_kernel));
    m.impl("linalg_matrix_norm", static_cast<sig::linalg_matrix_norm*>(&matrix_norm_kernel));
    m.impl("linalg_matrix_norm.str_ord",
           static_cast<sig::linalg_matrix_norm__str_ord*>(&matrix_norm_string_kernel));
    m.impl("linalg_cond", static_cast<sig::linalg_cond*>(&cond_kernel));
    m.impl("linalg_cond.p_str", static_cast<sig::linalg_cond__p_str*>(&cond_string_kernel));
    m.impl("linalg_matrix_rank", static_cast<sig::linalg_matrix_rank*>(&matrix_rank_kernel));
    m.impl("linalg_matrix_rank.tol_tensor",
           static_cast<sig::linalg_matrix_rank__tol_tensor*>(&matrix_rank_tol_tensor_kernel));
    m.impl("linalg_matrix_rank.atol_rtol_float",
           static_cast<sig::linalg_matrix_rank__atol_rtol_float*>(
               &matrix_rank_atol_rtol_float_kernel));
    m.impl("linalg_matrix_rank.atol_rtol_tensor",
           static_cast<sig::linalg_matrix_rank__atol_rtol_tensor*>(
               &matrix_rank_atol_rtol_tensor_kernel));
    m.impl("triangular_solve",
           static_cast<sig::triangular_solve*>(&triangular_solve_kernel));
    m.impl("mv", static_cast<sig::mv*>(&mv_kernel));
    m.impl("addmv", static_cast<sig::addmv*>(&addmv_kernel));
    m.impl("addmv_", static_cast<sig::addmv_*>(&addmv__kernel));
    m.impl("baddbmm", static_cast<sig::baddbmm*>(&baddbmm_kernel));
    m.impl("chain_matmul", static_cast<sig::chain_matmul*>(&chain_matmul_kernel));
    m.impl("chain_matmul.out",
           static_cast<sig::chain_matmul__out*>(&chain_matmul_out_kernel));
    m.impl("baddbmm_", static_cast<sig::baddbmm_*>(&baddbmm__kernel));
    m.impl("addbmm", static_cast<sig::addbmm*>(&addbmm_kernel));
    m.impl("addbmm_", static_cast<sig::addbmm_*>(&addbmm__kernel));
}

} // namespace npu
} // namespace tensorplay
