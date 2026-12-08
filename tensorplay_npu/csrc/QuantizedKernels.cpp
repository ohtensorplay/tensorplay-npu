// The legacy quantized operator family on the Ascend device.
//
// Every member of the family works on a real-valued view of its integer
// operands: the codes are read as floats, shifted by the zero point and
// scaled onto the real line, the matching real operator runs on the device,
// and the result is placed back on the output grid with one quantize launch.
// Every step is a device operator, so the arithmetic never leaves the device
// even though the integer kernels themselves are not fused.

#include <algorithm>
#include <cmath>
#include <optional>
#include <tuple>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "Quantizer.h"
#include "TpxOps.h"
#include "tensorplay/ops/KernelSignatures.h"
#include "tensorplay/ops/TensorRedispatchGenerated.h"

namespace tensorplay {
namespace npu {

namespace ops = tensorplay::tpx::ops;

namespace {

namespace sig = kernel_signatures;

// The raw codes of a quantized tensor are its integer storage; reading them as
// floats is a plain element-type conversion, and the zero point and scale are
// applied afterwards on the device.
Tensor dequantized_scalar(const Tensor& q, double scale, int64_t zero_point) {
    Tensor f = q.to(DType::Float32);
    if (zero_point != 0) {
        f = ops::sub(f, Scalar(zero_point), Scalar(static_cast<int64_t>(1)));
    }
    if (scale != 1.0) {
        f = ops::mul(f, Scalar(scale));
    }
    return f;
}

// A per-channel parameter vector broadcasts along the axis it describes.
Tensor dequantized_axis(const Tensor& q, const Tensor& scales,
                        const Tensor& zero_points, int64_t axis) {
    Tensor f = q.to(DType::Float32);
    Tensor sc = scales.to(q.device()).to(DType::Float32);
    Tensor zp = zero_points.to(q.device()).to(DType::Float32);
    if (sc.numel() == 1) {
        const double s = sc.item().toDouble();
        const int64_t z = static_cast<int64_t>(std::llround(zp.item().toDouble()));
        return dequantized_scalar(f, s, z);
    }
    std::vector<int64_t> shape(f.dim(), 1);
    shape[axis] = sc.numel();
    Tensor scr = sc.reshape(shape);
    Tensor zpr = zp.reshape(shape);
    return ops::mul(ops::sub(f, zpr, Scalar(static_cast<int64_t>(1))), scr);
}

Tensor requantized(const Tensor& f, double scale, int64_t zero_point) {
    return tensorplay::detail::redispatch_quantize_per_tensor_function(
        f, scale, zero_point, DType::QInt8);
}

bool device_int8(const Tensor& t) {
    return t.device().is_privateuse1() && t.dtype() == DType::QInt8 && t.impl() &&
           t.impl()->has_quantizer();
}

std::optional<Tensor> moved(const std::optional<Tensor>& t, const Device& device) {
    if (t && t->defined() && !t->device().is_privateuse1()) return t->to(device);
    return t;
}

Tensor moved(const Tensor& t, const Device& device) {
    return t.device().is_privateuse1() ? t : t.to(device);
}

// -- elementwise binary -----------------------------------------------------

Tensor quantized_binary_kernel(const Tensor& a, const Tensor& b, double a_scale,
                               int64_t a_zero_point, double b_scale, int64_t b_zero_point,
                               double out_scale, int64_t out_zero_point, int op) {
    if (op == 0) {
        return requantized(ops::add(dequantized_scalar(a, a_scale, a_zero_point),
                                    dequantized_scalar(b, b_scale, b_zero_point),
                                    Scalar(static_cast<int64_t>(1))),
                           out_scale, out_zero_point);
    }
    if (op == 1) {
        return requantized(ops::sub(dequantized_scalar(a, a_scale, a_zero_point),
                                    dequantized_scalar(b, b_scale, b_zero_point),
                                    Scalar(static_cast<int64_t>(1))),
                           out_scale, out_zero_point);
    }
    if (op == 2) {
        return requantized(ops::mul(dequantized_scalar(a, a_scale, a_zero_point),
                                    dequantized_scalar(b, b_scale, b_zero_point)),
                           out_scale, out_zero_point);
    }
    return requantized(ops::div(dequantized_scalar(a, a_scale, a_zero_point),
                                dequantized_scalar(b, b_scale, b_zero_point)),
                       out_scale, out_zero_point);
}

Tensor quantized_add_kernel(const Tensor& a, const Tensor& b, double a_scale,
                            int64_t a_zero_point, double b_scale, int64_t b_zero_point,
                            double out_scale, int64_t out_zero_point) {
    auto host = [&] {
        return cpu_fallback::Kernel<"quantized_add", sig::quantized_add>::call(
            a, b, a_scale, a_zero_point, b_scale, b_zero_point, out_scale, out_zero_point);
    };
    if (!device_int8(a) || !device_int8(b)) return host();
    return quantized_binary_kernel(a, b, a_scale, a_zero_point, b_scale, b_zero_point,
                                   out_scale, out_zero_point, 0);
}

Tensor quantized_sub_kernel(const Tensor& a, const Tensor& b, double a_scale,
                            int64_t a_zero_point, double b_scale, int64_t b_zero_point,
                            double out_scale, int64_t out_zero_point) {
    auto host = [&] {
        return cpu_fallback::Kernel<"quantized_sub", sig::quantized_sub>::call(
            a, b, a_scale, a_zero_point, b_scale, b_zero_point, out_scale, out_zero_point);
    };
    if (!device_int8(a) || !device_int8(b)) return host();
    return quantized_binary_kernel(a, b, a_scale, a_zero_point, b_scale, b_zero_point,
                                   out_scale, out_zero_point, 1);
}

Tensor quantized_mul_kernel(const Tensor& a, const Tensor& b, double a_scale,
                            int64_t a_zero_point, double b_scale, int64_t b_zero_point,
                            double out_scale, int64_t out_zero_point) {
    auto host = [&] {
        return cpu_fallback::Kernel<"quantized_mul", sig::quantized_mul>::call(
            a, b, a_scale, a_zero_point, b_scale, b_zero_point, out_scale, out_zero_point);
    };
    if (!device_int8(a) || !device_int8(b)) return host();
    return quantized_binary_kernel(a, b, a_scale, a_zero_point, b_scale, b_zero_point,
                                   out_scale, out_zero_point, 2);
}

Tensor quantized_div_kernel(const Tensor& a, const Tensor& b, double a_scale,
                            int64_t a_zero_point, double b_scale, int64_t b_zero_point,
                            double out_scale, int64_t out_zero_point) {
    auto host = [&] {
        return cpu_fallback::Kernel<"quantized_div", sig::quantized_div>::call(
            a, b, a_scale, a_zero_point, b_scale, b_zero_point, out_scale, out_zero_point);
    };
    if (!device_int8(a) || !device_int8(b)) return host();
    return quantized_binary_kernel(a, b, a_scale, a_zero_point, b_scale, b_zero_point,
                                   out_scale, out_zero_point, 3);
}

// -- elementwise unary ------------------------------------------------------

Tensor quantized_clamp_kernel(const Tensor& self, double self_scale,
                              int64_t self_zero_point, double out_scale,
                              int64_t out_zero_point, const std::optional<Scalar>& min,
                              const std::optional<Scalar>& max) {
    auto host = [&] {
        return cpu_fallback::Kernel<"quantized_clamp", sig::quantized_clamp>::call(
            self, self_scale, self_zero_point, out_scale, out_zero_point, min, max);
    };
    if (!device_int8(self)) return host();
    return requantized(
        ops::clamp(dequantized_scalar(self, self_scale, self_zero_point), min, max),
        out_scale, out_zero_point);
}

Tensor quantized_relu_kernel(const Tensor& self) {
    if (!device_int8(self)) {
        return cpu_fallback::Kernel<"quantized_relu", sig::quantized_relu>::call(self);
    }
    const double scale = quantized::q_scale(self);
    const int64_t zero_point = quantized::q_zero_point(self);
    return requantized(ops::relu(dequantized_scalar(self, scale, zero_point)), scale,
                       zero_point);
}

Tensor quantized_relu6_kernel(const Tensor& self) {
    if (!device_int8(self)) {
        return cpu_fallback::Kernel<"quantized_relu6", sig::quantized_relu6>::call(self);
    }
    const double scale = quantized::q_scale(self);
    const int64_t zero_point = quantized::q_zero_point(self);
    return requantized(ops::relu6(dequantized_scalar(self, scale, zero_point)), scale,
                       zero_point);
}

Tensor quantized_leaky_relu_kernel(const Tensor& self, double negative_slope,
                                   double out_scale, int64_t out_zero_point) {
    if (!device_int8(self)) {
        return cpu_fallback::Kernel<"quantized_leaky_relu",
                                    sig::quantized_leaky_relu>::call(self, negative_slope,
                                                                     out_scale, out_zero_point);
    }
    const Tensor f = dequantized_scalar(self, quantized::q_scale(self),
                                        quantized::q_zero_point(self));
    return requantized(ops::leaky_relu(f, Scalar(negative_slope)), out_scale, out_zero_point);
}

Tensor quantized_elu_kernel(const Tensor& self, double out_scale, int64_t out_zero_point,
                            double alpha, double scale, double input_scale) {
    if (!device_int8(self)) {
        return cpu_fallback::Kernel<"quantized_elu", sig::quantized_elu>::call(
            self, out_scale, out_zero_point, alpha, scale, input_scale);
    }
    const Tensor f = dequantized_scalar(self, quantized::q_scale(self),
                                        quantized::q_zero_point(self));
    return requantized(ops::elu(f, Scalar(alpha), Scalar(scale), Scalar(input_scale)),
                       out_scale, out_zero_point);
}

Tensor quantized_hardswish_kernel(const Tensor& self, double out_scale,
                                  int64_t out_zero_point) {
    if (!device_int8(self)) {
        return cpu_fallback::Kernel<"quantized_hardswish",
                                    sig::quantized_hardswish>::call(self, out_scale,
                                                                    out_zero_point);
    }
    const Tensor f = dequantized_scalar(self, quantized::q_scale(self),
                                        quantized::q_zero_point(self));
    return requantized(ops::hardswish(f), out_scale, out_zero_point);
}

Tensor quantized_hardsigmoid_kernel(const Tensor& self, double out_scale,
                                    int64_t out_zero_point) {
    if (!device_int8(self)) {
        return cpu_fallback::Kernel<"quantized_hardsigmoid",
                                    sig::quantized_hardsigmoid>::call(self, out_scale,
                                                                      out_zero_point);
    }
    const Tensor f = dequantized_scalar(self, quantized::q_scale(self),
                                        quantized::q_zero_point(self));
    return requantized(ops::hardsigmoid(f), out_scale, out_zero_point);
}

Tensor quantized_sigmoid_kernel(const Tensor& self, double out_scale,
                                int64_t out_zero_point) {
    if (!device_int8(self)) {
        return cpu_fallback::Kernel<"quantized_sigmoid", sig::quantized_sigmoid>::call(
            self, out_scale, out_zero_point);
    }
    const Tensor f = dequantized_scalar(self, quantized::q_scale(self),
                                        quantized::q_zero_point(self));
    return requantized(ops::sigmoid(f), out_scale, out_zero_point);
}

Tensor quantized_tanh_kernel(const Tensor& self, double out_scale, int64_t out_zero_point) {
    if (!device_int8(self)) {
        return cpu_fallback::Kernel<"quantized_tanh", sig::quantized_tanh>::call(
            self, out_scale, out_zero_point);
    }
    const Tensor f = dequantized_scalar(self, quantized::q_scale(self),
                                        quantized::q_zero_point(self));
    return requantized(ops::tanh(f), out_scale, out_zero_point);
}

// -- concatenation ----------------------------------------------------------

Tensor quantized_cat_impl(const std::vector<Tensor>& tensors, int64_t dim,
                          std::optional<double> scale, std::optional<int64_t> zero_point,
                          bool relu) {
    double out_scale = scale.value_or(quantized::q_scale(tensors.front()));
    int64_t out_zero_point = zero_point.value_or(quantized::q_zero_point(tensors.front()));
    std::vector<Tensor> real;
    real.reserve(tensors.size());
    for (const Tensor& t : tensors) {
        real.push_back(dequantized_scalar(t, quantized::q_scale(t), quantized::q_zero_point(t)));
    }
    Tensor out = ops::cat(real, dim);
    if (relu) out = ops::relu(out);
    return requantized(out, out_scale, out_zero_point);
}

Tensor quantized_cat_kernel(const std::vector<Tensor>& tensors, int64_t dim,
                            std::optional<double> scale, std::optional<int64_t> zero_point) {
    auto host = [&] {
        return cpu_fallback::Kernel<"quantized_cat", sig::quantized_cat>::call(
            tensors, dim, scale, zero_point);
    };
    if (tensors.empty()) return host();
    for (const Tensor& t : tensors) {
        if (!device_int8(t)) return host();
    }
    return quantized_cat_impl(tensors, dim, scale, zero_point, false);
}

Tensor quantized_cat_relu_kernel(const std::vector<Tensor>& tensors, int64_t dim,
                                 std::optional<double> scale,
                                 std::optional<int64_t> zero_point) {
    auto host = [&] {
        return cpu_fallback::Kernel<"quantized_cat_relu", sig::quantized_cat_relu>::call(
            tensors, dim, scale, zero_point);
    };
    if (tensors.empty()) return host();
    for (const Tensor& t : tensors) {
        if (!device_int8(t)) return host();
    }
    return quantized_cat_impl(tensors, dim, scale, zero_point, true);
}

// -- pooling ----------------------------------------------------------------

Tensor quantized_max_pool1d_kernel(const Tensor& self,
                                   const std::vector<int64_t>& kernel_size,
                                   const std::vector<int64_t>& stride,
                                   const std::vector<int64_t>& padding,
                                   const std::vector<int64_t>& dilation, bool ceil_mode) {
    if (!device_int8(self)) {
        return cpu_fallback::Kernel<"quantized_max_pool1d",
                                    sig::quantized_max_pool1d>::call(
            self, kernel_size, stride, padding, dilation, ceil_mode);
    }
    const double scale = quantized::q_scale(self);
    const int64_t zero_point = quantized::q_zero_point(self);
    return requantized(tensorplay::detail::redispatch_max_pool1d_function(
                           dequantized_scalar(self, scale, zero_point), kernel_size,
                           stride, padding, dilation, ceil_mode),
                       scale, zero_point);
}

Tensor quantized_max_pool2d_kernel(const Tensor& self,
                                   const std::vector<int64_t>& kernel_size,
                                   const std::vector<int64_t>& stride,
                                   const std::vector<int64_t>& padding,
                                   const std::vector<int64_t>& dilation, bool ceil_mode) {
    if (!device_int8(self)) {
        return cpu_fallback::Kernel<"quantized_max_pool2d",
                                    sig::quantized_max_pool2d>::call(
            self, kernel_size, stride, padding, dilation, ceil_mode);
    }
    const double scale = quantized::q_scale(self);
    const int64_t zero_point = quantized::q_zero_point(self);
    return requantized(ops::max_pool2d(dequantized_scalar(self, scale, zero_point), kernel_size,
                                       stride, padding, dilation, ceil_mode),
                       scale, zero_point);
}

Tensor quantized_max_pool3d_kernel(const Tensor& self,
                                   const std::vector<int64_t>& kernel_size,
                                   const std::vector<int64_t>& stride,
                                   const std::vector<int64_t>& padding,
                                   const std::vector<int64_t>& dilation, bool ceil_mode) {
    if (!device_int8(self)) {
        return cpu_fallback::Kernel<"quantized_max_pool3d",
                                    sig::quantized_max_pool3d>::call(
            self, kernel_size, stride, padding, dilation, ceil_mode);
    }
    const double scale = quantized::q_scale(self);
    const int64_t zero_point = quantized::q_zero_point(self);
    return requantized(ops::max_pool3d(dequantized_scalar(self, scale, zero_point), kernel_size,
                                       stride, padding, dilation, ceil_mode),
                       scale, zero_point);
}

// -- convolution ------------------------------------------------------------

template <typename Conv>
Tensor quantized_conv_impl(const Tensor& input, const Tensor& weight,
                           const std::optional<Tensor>& bias, double input_scale,
                           int64_t input_zero_point, double weight_scale,
                           int64_t weight_zero_point, double out_scale,
                           int64_t out_zero_point, const std::vector<int64_t>& stride,
                           const std::vector<int64_t>& padding,
                           const std::vector<int64_t>& dilation, int64_t groups,
                           Conv conv) {
    Tensor x = dequantized_scalar(input, input_scale, input_zero_point);
    Tensor w = dequantized_scalar(weight, weight_scale, weight_zero_point);
    std::optional<Tensor> b = moved(bias, input.device());
    Tensor out = conv(x, w, b, stride, padding, dilation, groups);
    return requantized(out, out_scale, out_zero_point);
}

Tensor quantized_conv1d_kernel(const Tensor& input, const Tensor& weight,
                               const std::optional<Tensor>& bias, double input_scale,
                               int64_t input_zero_point, double weight_scale,
                               int64_t weight_zero_point, double out_scale,
                               int64_t out_zero_point, const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation, int64_t groups) {
    if (!device_int8(input) || !device_int8(weight)) {
        return cpu_fallback::Kernel<"quantized_conv1d", sig::quantized_conv1d>::call(
            input, weight, bias, input_scale, input_zero_point, weight_scale, weight_zero_point,
            out_scale, out_zero_point, stride, padding, dilation, groups);
    }
    return quantized_conv_impl(input, weight, bias, input_scale, input_zero_point, weight_scale,
                               weight_zero_point, out_scale, out_zero_point, stride, padding,
                               dilation, groups,
                               [](const Tensor& x, const Tensor& w, const std::optional<Tensor>& b,
                                  const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                                  const std::vector<int64_t>& d, int64_t g) {
                                   return ops::conv1d(x, w, b, s, p, d, g);
                               });
}

Tensor quantized_conv2d_kernel(const Tensor& input, const Tensor& weight,
                               const std::optional<Tensor>& bias, double input_scale,
                               int64_t input_zero_point, double weight_scale,
                               int64_t weight_zero_point, double out_scale,
                               int64_t out_zero_point, const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation, int64_t groups) {
    if (!device_int8(input) || !device_int8(weight)) {
        return cpu_fallback::Kernel<"quantized_conv2d", sig::quantized_conv2d>::call(
            input, weight, bias, input_scale, input_zero_point, weight_scale, weight_zero_point,
            out_scale, out_zero_point, stride, padding, dilation, groups);
    }
    return quantized_conv_impl(input, weight, bias, input_scale, input_zero_point, weight_scale,
                               weight_zero_point, out_scale, out_zero_point, stride, padding,
                               dilation, groups,
                               [](const Tensor& x, const Tensor& w, const std::optional<Tensor>& b,
                                  const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                                  const std::vector<int64_t>& d, int64_t g) {
                                   return ops::conv2d(x, w, b, s, p, d, g);
                               });
}

Tensor quantized_conv3d_kernel(const Tensor& input, const Tensor& weight,
                               const std::optional<Tensor>& bias, double input_scale,
                               int64_t input_zero_point, double weight_scale,
                               int64_t weight_zero_point, double out_scale,
                               int64_t out_zero_point, const std::vector<int64_t>& stride,
                               const std::vector<int64_t>& padding,
                               const std::vector<int64_t>& dilation, int64_t groups) {
    if (!device_int8(input) || !device_int8(weight)) {
        return cpu_fallback::Kernel<"quantized_conv3d", sig::quantized_conv3d>::call(
            input, weight, bias, input_scale, input_zero_point, weight_scale, weight_zero_point,
            out_scale, out_zero_point, stride, padding, dilation, groups);
    }
    return quantized_conv_impl(input, weight, bias, input_scale, input_zero_point, weight_scale,
                               weight_zero_point, out_scale, out_zero_point, stride, padding,
                               dilation, groups,
                               [](const Tensor& x, const Tensor& w, const std::optional<Tensor>& b,
                                  const std::vector<int64_t>& s, const std::vector<int64_t>& p,
                                  const std::vector<int64_t>& d, int64_t g) {
                                   return ops::conv3d(x, w, b, s, p, d, g);
                               });
}

// The packed weight is the real-valued filter, kept in the original layout so
// that the run path can hand it straight to the device convolution.  The bias
// stays a plain real vector.
std::tuple<Tensor, Tensor> quantized_conv2d_prepack_kernel(
    const Tensor& weight, const Tensor& weight_scales, const Tensor& weight_zero_points,
    const std::optional<Tensor>& bias, bool transposed) {
    auto host = [&] {
        return cpu_fallback::Kernel<"quantized_conv2d_prepack",
                                    sig::quantized_conv2d_prepack>::call(
            weight, weight_scales, weight_zero_points, bias, transposed);
    };
    if (!device_int8(weight)) return host();
    const int64_t axis = transposed ? 1 : 0;
    Tensor packed = dequantized_axis(weight, weight_scales, weight_zero_points, axis);
    Tensor bias_packed;
    if (bias && bias->defined()) {
        bias_packed = moved(*bias, weight.device()).to(DType::Float32);
    } else {
        bias_packed = Tensor::zeros({weight.size(0)}, DType::Float32, weight.device());
    }
    return std::make_tuple(packed, bias_packed);
}

std::tuple<Tensor, Tensor> quantized_conv2d_unpack_kernel(
    const Tensor& weight_packed, const Tensor& bias_packed,
    const std::vector<int64_t>& weight_sizes, bool transposed, bool depthwise) {
    auto host = [&] {
        return cpu_fallback::Kernel<"quantized_conv2d_unpack",
                                    sig::quantized_conv2d_unpack>::call(
            weight_packed, bias_packed, weight_sizes, transposed, depthwise);
    };
    if (!weight_packed.device().is_privateuse1()) return host();
    return std::make_tuple(ops::reshape(weight_packed, weight_sizes), bias_packed);
}

// -- linear -----------------------------------------------------------------

Tensor quantized_linear_kernel(const Tensor& input, const Tensor& weight,
                               double input_scale, int64_t input_zero_point,
                               const Tensor& weight_scales, const Tensor& weight_zero_points,
                               const std::optional<Tensor>& bias, double out_scale,
                               int64_t out_zero_point) {
    auto host = [&] {
        return cpu_fallback::Kernel<"quantized_linear", sig::quantized_linear>::call(
            input, weight, input_scale, input_zero_point, weight_scales, weight_zero_points,
            bias, out_scale, out_zero_point);
    };
    if (!device_int8(input) || !device_int8(weight)) return host();
    Tensor x = dequantized_scalar(input, input_scale, input_zero_point);
    Tensor w = dequantized_axis(weight, weight_scales, weight_zero_points, 0);
    Tensor out = ops::linear(x, w, moved(bias, input.device()));
    return requantized(out, out_scale, out_zero_point);
}

Tensor quantized_linear_dynamic_kernel(const Tensor& input, const Tensor& weight,
                                       const Tensor& weight_scales,
                                       const Tensor& weight_zero_points,
                                       const std::optional<Tensor>& bias, bool reduce_range) {
    (void)reduce_range;
    auto host = [&] {
        return cpu_fallback::Kernel<"quantized_linear_dynamic",
                                    sig::quantized_linear_dynamic>::call(
            input, weight, weight_scales, weight_zero_points, bias, reduce_range);
    };
    if (!input.device().is_privateuse1() || !device_int8(weight)) return host();
    Tensor x = input.dtype() == DType::Float32 ? input : input.to(DType::Float32);
    Tensor w = dequantized_axis(weight, weight_scales, weight_zero_points, 0);
    return ops::linear(x, w, moved(bias, input.device()));
}

// -- normalization ----------------------------------------------------------

Tensor quantized_batch_norm_impl(const Tensor& input, const std::optional<Tensor>& weight,
                                 const std::optional<Tensor>& bias, const Tensor& mean,
                                 const Tensor& var, double eps, double out_scale,
                                 int64_t out_zero_point, bool relu) {
    const Device device = input.device();
    Tensor x = dequantized_scalar(input, quantized::q_scale(input),
                                  quantized::q_zero_point(input));
    Tensor out = ops::batch_norm(x, moved(weight, device), moved(bias, device),
                                 moved(mean, device), moved(var, device),
                                 /*training=*/false, 0.0, eps);
    if (relu) out = ops::relu(out);
    return requantized(out, out_scale, out_zero_point);
}

Tensor quantized_batch_norm_kernel(const Tensor& input, const std::optional<Tensor>& weight,
                                   const std::optional<Tensor>& bias, const Tensor& mean,
                                   const Tensor& var, double eps, double out_scale,
                                   int64_t out_zero_point) {
    if (!device_int8(input)) {
        return cpu_fallback::Kernel<"quantized_batch_norm", sig::quantized_batch_norm>::call(
            input, weight, bias, mean, var, eps, out_scale, out_zero_point);
    }
    return quantized_batch_norm_impl(input, weight, bias, mean, var, eps, out_scale,
                                     out_zero_point, false);
}

Tensor quantized_batch_norm_relu_kernel(const Tensor& input,
                                        const std::optional<Tensor>& weight,
                                        const std::optional<Tensor>& bias, const Tensor& mean,
                                        const Tensor& var, double eps, double out_scale,
                                        int64_t out_zero_point) {
    if (!device_int8(input)) {
        return cpu_fallback::Kernel<"quantized_batch_norm_relu",
                                    sig::quantized_batch_norm_relu>::call(
            input, weight, bias, mean, var, eps, out_scale, out_zero_point);
    }
    return quantized_batch_norm_impl(input, weight, bias, mean, var, eps, out_scale,
                                     out_zero_point, true);
}

Tensor quantized_layer_norm_kernel(const Tensor& input,
                                   const std::vector<int64_t>& normalized_shape,
                                   const std::optional<Tensor>& weight,
                                   const std::optional<Tensor>& bias, double eps,
                                   double out_scale, int64_t out_zero_point) {
    if (!device_int8(input)) {
        return cpu_fallback::Kernel<"quantized_layer_norm", sig::quantized_layer_norm>::call(
            input, normalized_shape, weight, bias, eps, out_scale, out_zero_point);
    }
    const Device device = input.device();
    Tensor x = dequantized_scalar(input, quantized::q_scale(input),
                                  quantized::q_zero_point(input));
    Tensor out = ops::layer_norm(x, normalized_shape, moved(weight, device),
                                 moved(bias, device), eps);
    return requantized(out, out_scale, out_zero_point);
}

Tensor quantized_group_norm_kernel(const Tensor& input, int64_t num_groups,
                                   const std::optional<Tensor>& weight,
                                   const std::optional<Tensor>& bias, double eps,
                                   double out_scale, int64_t out_zero_point) {
    if (!device_int8(input)) {
        return cpu_fallback::Kernel<"quantized_group_norm", sig::quantized_group_norm>::call(
            input, num_groups, weight, bias, eps, out_scale, out_zero_point);
    }
    const Device device = input.device();
    Tensor x = dequantized_scalar(input, quantized::q_scale(input),
                                  quantized::q_zero_point(input));
    Tensor out =
        ops::group_norm(x, num_groups, moved(weight, device), moved(bias, device), eps);
    return requantized(out, out_scale, out_zero_point);
}

Tensor quantized_instance_norm_kernel(const Tensor& input,
                                      const std::optional<Tensor>& weight,
                                      const std::optional<Tensor>& bias, double eps,
                                      double out_scale, int64_t out_zero_point) {
    if (!device_int8(input)) {
        return cpu_fallback::Kernel<"quantized_instance_norm",
                                    sig::quantized_instance_norm>::call(
            input, weight, bias, eps, out_scale, out_zero_point);
    }
    const Device device = input.device();
    Tensor x = dequantized_scalar(input, quantized::q_scale(input),
                                  quantized::q_zero_point(input));
    Tensor out = ops::instance_norm(x, moved(weight, device), moved(bias, device),
                                    std::nullopt, std::nullopt, /*use_input_stats=*/true, 0.0,
                                    eps);
    return requantized(out, out_scale, out_zero_point);
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUQuantizedKernels) {
    m.impl("quantized_add", static_cast<sig::quantized_add*>(&quantized_add_kernel));
    m.impl("quantized_sub", static_cast<sig::quantized_sub*>(&quantized_sub_kernel));
    m.impl("quantized_mul", static_cast<sig::quantized_mul*>(&quantized_mul_kernel));
    m.impl("quantized_div", static_cast<sig::quantized_div*>(&quantized_div_kernel));
    m.impl("quantized_clamp", static_cast<sig::quantized_clamp*>(&quantized_clamp_kernel));
    m.impl("quantized_relu", static_cast<sig::quantized_relu*>(&quantized_relu_kernel));
    m.impl("quantized_relu6", static_cast<sig::quantized_relu6*>(&quantized_relu6_kernel));
    m.impl("quantized_leaky_relu",
           static_cast<sig::quantized_leaky_relu*>(&quantized_leaky_relu_kernel));
    m.impl("quantized_elu", static_cast<sig::quantized_elu*>(&quantized_elu_kernel));
    m.impl("quantized_hardswish",
           static_cast<sig::quantized_hardswish*>(&quantized_hardswish_kernel));
    m.impl("quantized_hardsigmoid",
           static_cast<sig::quantized_hardsigmoid*>(&quantized_hardsigmoid_kernel));
    m.impl("quantized_sigmoid",
           static_cast<sig::quantized_sigmoid*>(&quantized_sigmoid_kernel));
    m.impl("quantized_tanh", static_cast<sig::quantized_tanh*>(&quantized_tanh_kernel));
    m.impl("quantized_cat", static_cast<sig::quantized_cat*>(&quantized_cat_kernel));
    m.impl("quantized_cat_relu",
           static_cast<sig::quantized_cat_relu*>(&quantized_cat_relu_kernel));
    m.impl("quantized_max_pool1d",
           static_cast<sig::quantized_max_pool1d*>(&quantized_max_pool1d_kernel));
    m.impl("quantized_max_pool2d",
           static_cast<sig::quantized_max_pool2d*>(&quantized_max_pool2d_kernel));
    m.impl("quantized_max_pool3d",
           static_cast<sig::quantized_max_pool3d*>(&quantized_max_pool3d_kernel));
    m.impl("quantized_conv1d", static_cast<sig::quantized_conv1d*>(&quantized_conv1d_kernel));
    m.impl("quantized_conv2d", static_cast<sig::quantized_conv2d*>(&quantized_conv2d_kernel));
    m.impl("quantized_conv3d", static_cast<sig::quantized_conv3d*>(&quantized_conv3d_kernel));
    m.impl("quantized_conv2d_prepack",
           static_cast<sig::quantized_conv2d_prepack*>(&quantized_conv2d_prepack_kernel));
    m.impl("quantized_conv2d_unpack",
           static_cast<sig::quantized_conv2d_unpack*>(&quantized_conv2d_unpack_kernel));
    m.impl("quantized_linear",
           static_cast<sig::quantized_linear*>(&quantized_linear_kernel));
    m.impl("quantized_linear_dynamic",
           static_cast<sig::quantized_linear_dynamic*>(&quantized_linear_dynamic_kernel));
    m.impl("quantized_batch_norm",
           static_cast<sig::quantized_batch_norm*>(&quantized_batch_norm_kernel));
    m.impl("quantized_batch_norm_relu",
           static_cast<sig::quantized_batch_norm_relu*>(&quantized_batch_norm_relu_kernel));
    m.impl("quantized_layer_norm",
           static_cast<sig::quantized_layer_norm*>(&quantized_layer_norm_kernel));
    m.impl("quantized_group_norm",
           static_cast<sig::quantized_group_norm*>(&quantized_group_norm_kernel));
    m.impl("quantized_instance_norm",
           static_cast<sig::quantized_instance_norm*>(&quantized_instance_norm_kernel));
}

}  // namespace npu
}  // namespace tensorplay