// Block-wise affine quantization on the Ascend device.
//
// `block_size` tiles every input dimension into groups; the scale (and the
// optional zero point) carry one entry per group.  Both directions are pure
// elementwise algebra once the per-group parameters are expanded to the input
// shape, so they are composed from device primitives: the parameters are
// reshaped into an interleaved grid, broadcast over each group, and the group
// gap is trimmed to the true extent.  The quantized direction rounds the grid
// position to nearest-even, shifts by the zero point, clamps to the requested
// range and converts to the storage type.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;

// The block grid derived from the shape and the requested granularity.
struct BlockGrid {
    std::vector<int64_t> sizes;
    std::vector<int64_t> blocks;
    std::vector<int64_t> blocks_per_dim;
    int64_t num_blocks = 1;
};

BlockGrid make_block_grid(const std::vector<int64_t>& sizes,
                          const std::vector<int64_t>& block_size) {
    BlockGrid g;
    g.sizes = sizes;
    const int64_t dim = static_cast<int64_t>(sizes.size());
    g.blocks.resize(dim);
    g.blocks_per_dim.resize(dim);
    for (int64_t d = 0; d < dim; ++d) {
        const int64_t b = std::min<int64_t>(block_size[d], sizes[d]);
        g.blocks[d] = b > 0 ? b : 1;
        g.blocks_per_dim[d] = (sizes[d] + g.blocks[d] - 1) / g.blocks[d];
        g.num_blocks *= g.blocks_per_dim[d];
    }
    return g;
}

// A per-group parameter vector becomes a full-size tensor: the flattened grid
// is interleaved with unit axes, broadcast to the group widths, folded back to
// the padded shape and finally trimmed along each axis that the blocks do not
// divide evenly.
Tensor expand_blocks(const Tensor& values, const BlockGrid& g) {
    if (values.numel() == 1) return values;
    const int64_t dim = static_cast<int64_t>(g.sizes.size());
    std::vector<int64_t> interleaved;
    std::vector<int64_t> broadcast;
    std::vector<int64_t> padded;
    interleaved.reserve(static_cast<size_t>(2 * dim));
    broadcast.reserve(static_cast<size_t>(2 * dim));
    padded.resize(static_cast<size_t>(dim));
    for (int64_t d = 0; d < dim; ++d) {
        interleaved.push_back(g.blocks_per_dim[d]);
        interleaved.push_back(1);
        broadcast.push_back(g.blocks_per_dim[d]);
        broadcast.push_back(g.blocks[d]);
        padded[d] = g.blocks_per_dim[d] * g.blocks[d];
    }
    Tensor out = values.reshape(interleaved).expand(broadcast).contiguous();
    out = out.reshape(padded);
    for (int64_t d = 0; d < dim; ++d) {
        if (g.sizes[d] != padded[d]) out = out.narrow(d, 0, g.sizes[d]);
    }
    return out.contiguous();
}

// Nearest-even rounding, matching the default round-to-nearest mode of the
// grid-position computation.  The integer part is floored, the fraction is
// compared with one half, and an exact half only moves up when the floor is
// odd.
Tensor round_half_even(const Tensor& x) {
    const Tensor f = x.floor();
    const Tensor frac = x.sub(f);
    const Tensor two = Tensor::full_like(f, Scalar(2.0), DType::Float32);
    const Tensor odd =
        f.sub(f.div(two).floor().mul(two)).ne(Scalar(0.0));
    const Tensor up =
        frac.gt(Scalar(0.5)).logical_or(frac.eq(Scalar(0.5)).logical_and(odd));
    const Tensor one = Tensor::full_like(f, Scalar(1.0), DType::Float32);
    const Tensor zero = Tensor::full_like(f, Scalar(0.0), DType::Float32);
    return f.add(Tensor::where(up, one, zero));
}

std::pair<int64_t, int64_t> storage_bounds(DType dtype) {
    switch (dtype) {
        case DType::QInt8: return {-128, 127};
        case DType::QUInt8: return {0, 255};
        case DType::QInt32:
            return {std::numeric_limits<int32_t>::min(),
                    std::numeric_limits<int32_t>::max()};
        default:
            TP_THROW(TypeError, "affine quantization requires a quantized dtype");
    }
}

bool device_int_type(DType dtype) {
    return dtype == DType::QInt8 || dtype == DType::QUInt8 || dtype == DType::QInt32;
}

bool device_float_input(const Tensor& t) {
    return t.device().is_privateuse1() &&
           (t.dtype() == DType::Float32 || t.dtype() == DType::Float16 ||
            t.dtype() == DType::BFloat16);
}

// Shared host-side validation of the granularity and parameter shapes.
BlockGrid checked_grid(const Tensor& self, const std::vector<int64_t>& block_size,
                       const Tensor& scales, const std::optional<Tensor>& zero_points,
                       const char* op) {
    const int64_t dim = self.dim();
    if (static_cast<int64_t>(block_size.size()) != dim) {
        TP_THROW(ValueError, std::string(op) +
                                 ": block_size rank must match the input rank");
    }
    for (int64_t d = 0; d < dim; ++d) {
        if (block_size[d] <= 0) {
            TP_THROW(ValueError, std::string(op) +
                                     ": block_size entries must be positive");
        }
    }
    BlockGrid g = make_block_grid(self.sizes().vec(), block_size);
    if (scales.numel() != g.num_blocks && scales.numel() != 1) {
        TP_THROW(ValueError, std::string(op) +
                                 ": scales must have one entry per block");
    }
    if (zero_points.has_value() && zero_points->defined() &&
        zero_points->numel() > 0 && zero_points->numel() != g.num_blocks &&
        zero_points->numel() != 1) {
        TP_THROW(ValueError, std::string(op) +
                                 ": zero_points must have one entry per block, or "
                                 "be a scalar");
    }
    return g;
}

Tensor dequantize_affine_kernel(const Tensor& self, const std::vector<int64_t>& block_size,
                                const Tensor& scales,
                                const std::optional<Tensor>& zero_points) {
    auto host = [&] {
        return cpu_fallback::Kernel<"dequantize_affine", sig::dequantize_affine>::call(
            self, block_size, scales, zero_points);
    };
    if (!self.device().is_privateuse1() || !device_int_type(self.dtype()) ||
        !scales.device().is_privateuse1() || self.dim() > 4 ||
        has_negative_stride(self) || has_negative_stride(scales)) {
        return host();
    }
    const bool has_zero = zero_points.has_value() && zero_points->defined() &&
                          zero_points->numel() > 0;
    if (has_zero && (!zero_points->device().is_privateuse1() ||
                     has_negative_stride(*zero_points))) {
        return host();
    }
    const BlockGrid g = checked_grid(self, block_size, scales, zero_points,
                                     "dequantize_affine");
    const Tensor input = self.contiguous();
    const Tensor sc = expand_blocks(scales.to(DType::Float32).contiguous(), g);
    Tensor real = cast_on_device(input, DType::Float32);
    if (has_zero) {
        const Tensor zp = expand_blocks(
            zero_points->to(DType::Float32).contiguous(), g);
        real = real.sub(zp);
    }
    Tensor out = real.mul(sc);
    if (!out.device().is_privateuse1()) return host();
    return out;
}

Tensor quantize_affine_kernel(const Tensor& self, const std::vector<int64_t>& block_size,
                              const Tensor& scales,
                              const std::optional<Tensor>& zero_points, DType dtype,
                              int64_t quant_min, int64_t quant_max) {
    auto host = [&] {
        return cpu_fallback::Kernel<"quantize_affine", sig::quantize_affine>::call(
            self, block_size, scales, zero_points, dtype, quant_min, quant_max);
    };
    if (!device_float_input(self) || !scales.device().is_privateuse1() ||
        (dtype != DType::QInt8 && dtype != DType::QUInt8) || self.dim() > 4 ||
        has_negative_stride(self) || has_negative_stride(scales) ||
        self.numel() == 0) {
        return host();
    }
    const bool has_zero = zero_points.has_value() && zero_points->defined() &&
                          zero_points->numel() > 0;
    if (has_zero && (!zero_points->device().is_privateuse1() ||
                     has_negative_stride(*zero_points))) {
        return host();
    }
    const DType in_dtype = self.dtype();
    if (!isFloatingType(in_dtype) || !device_float_input(self)) return host();
    const BlockGrid g = checked_grid(self, block_size, scales, zero_points,
                                     "quantize_affine");
    const auto bounds = storage_bounds(dtype);
    const int64_t qmin = quant_min < quant_max ? quant_min : bounds.first;
    const int64_t qmax = quant_max > quant_min ? quant_max : bounds.second;
    if (qmin < bounds.first || qmax > bounds.second) {
        TP_THROW(ValueError,
                 "quantize_affine: quantization range does not fit the output storage");
    }

    // The multiplier is the reciprocal of the per-group scale; a zero scale
    // leaves the value untouched, which is the identity every backend uses.
    const Tensor sc = scales.to(DType::Float32).contiguous();
    const Tensor zero = Tensor::full_like(sc, Scalar(0.0), DType::Float32);
    const Tensor one = Tensor::full_like(sc, Scalar(1.0), DType::Float32);
    const Tensor inv = Tensor::where(sc.eq(Scalar(0.0)), one, sc.reciprocal());
    const Tensor inv_full = expand_blocks(inv, g);
    Tensor position = round_half_even(cast_on_device(self.contiguous(), DType::Float32)
                                          .mul(inv_full));
    if (has_zero) {
        position = position.add(expand_blocks(
            zero_points->to(DType::Float32).contiguous(), g));
    }
    position = position.clamp(std::optional<Scalar>(Scalar(static_cast<double>(qmin))),
                              std::optional<Scalar>(Scalar(static_cast<double>(qmax))));
    Tensor out = cast_on_device(position, dtype);
    if (!out.device().is_privateuse1()) return host();
    return out;
}

// -- float8 scale selection -------------------------------------------------

double float8_max_value(DType dtype) {
    switch (dtype) {
        case DType::Float8_e4m3fn: return 448.0;
        case DType::Float8_e4m3fnuz: return 240.0;
        case DType::Float8_e5m2: return 57344.0;
        case DType::Float8_e5m2fnuz: return 57344.0;
        default:
            TP_THROW(TypeError, "float8 quantization requires a float8 dtype, got ",
                     toString(dtype));
    }
}

// The per-block scale that maps the block's largest magnitude onto the
// representable range: the magnitude is folded over the within-block axes of
// the tiled view, bounded by the requested window, and divided by the type's
// maximum.  Every step runs on the device; only shapes are inspected on the
// host.
Tensor choose_scale_float8_kernel(const Tensor& self,
                                  const std::vector<int64_t>& block_size,
                                  DType float8_dtype,
                                  std::optional<double> hp_value_lb,
                                  std::optional<double> hp_value_ub) {
    auto host = [&] {
        return cpu_fallback::Kernel<"choose_scale_float8", sig::choose_scale_float8>::call(
            self, block_size, float8_dtype, hp_value_lb, hp_value_ub);
    };
    if (!self.device().is_privateuse1() ||
        !(self.dtype() == DType::Float32 || self.dtype() == DType::Float16 ||
          self.dtype() == DType::BFloat16) ||
        has_negative_stride(self) || self.dim() > 4 || !isFloat8Type(float8_dtype)) {
        return host();
    }
    const int64_t dim = self.dim();
    if (static_cast<int64_t>(block_size.size()) != dim) {
        TP_THROW(ValueError, "choose_scale_float8: block_size rank must match the input rank");
    }
    std::vector<int64_t> blocks(static_cast<size_t>(dim));
    std::vector<int64_t> per_dim(static_cast<size_t>(dim));
    for (int64_t d = 0; d < dim; ++d) {
        if (block_size[d] <= 0 || self.size(d) % block_size[d] != 0) {
            TP_THROW(ValueError, "choose_scale_float8: input size must be divisible by "
                       "block_size along every dimension");
        }
        blocks[d] = block_size[d];
        per_dim[d] = self.size(d) / block_size[d];
    }
    const int64_t index = index_of(self.device());
    Tensor out = empty_on(per_dim, DType::Float32, index);
    if (self.numel() == 0) return out;
    std::vector<int64_t> tiled;
    std::vector<int64_t> reduced;
    tiled.reserve(static_cast<size_t>(2 * dim));
    for (int64_t d = 0; d < dim; ++d) {
        tiled.push_back(per_dim[d]);
        tiled.push_back(blocks[d]);
        reduced.push_back(2 * d + 1);
    }
    const Tensor x = cast_on_device(self.contiguous(), DType::Float32);
    Tensor folded = Tensor::amax(x.reshape(tiled).abs(), reduced, true);
    folded = folded.reshape(per_dim);
    if (hp_value_lb.has_value()) {
        folded = folded.clamp(std::optional<Scalar>(Scalar(*hp_value_lb)), std::nullopt);
    }
    if (hp_value_ub.has_value()) {
        folded = folded.clamp(std::nullopt, std::optional<Scalar>(Scalar(*hp_value_ub)));
    }
    Tensor scale = folded.div(Scalar(float8_max_value(float8_dtype)));
    if (!scale.device().is_privateuse1()) return host();
    return scale;
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUAffineQuantKernels) {
    m.impl("quantize_affine",
           static_cast<sig::quantize_affine*>(&quantize_affine_kernel));
    m.impl("dequantize_affine",
           static_cast<sig::dequantize_affine*>(&dequantize_affine_kernel));
    m.impl("choose_scale_float8",
           static_cast<sig::choose_scale_float8*>(&choose_scale_float8_kernel));
}

}  // namespace npu
}  // namespace tensorplay