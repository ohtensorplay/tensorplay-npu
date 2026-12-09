#pragma once

// The affine grid a quantization step maps its range onto.
//
// The derivation is host-side scalar arithmetic in double precision: the range
// is widened so zero stays exactly representable, a degenerate window takes the
// unit step, and the zero point is the anchor with the smaller accumulated
// error.  The symmetric flag moves the anchor to the midpoint when the range
// straddles zero.  Keeping it in one place lets the observer and the dynamic
// quantizer answer with the same grid.

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "Exception.h"

namespace tensorplay {
namespace npu {

struct AffineParams {
    double scale;
    int64_t zero_point;
};

inline AffineParams choose_affine_params(double min, double max, int64_t qmin,
                                         int64_t qmax, bool symmetric) {
    constexpr double kSmallScale = 6.1e-5;
    TP_CHECK(min <= max, "choose qparams: min must be <= max");
    if (min < 0 && max > 0 && symmetric) {
        const int64_t symmetric_qmin = -((qmax - qmin) / 2 + 1);
        const int64_t symmetric_qmax = (qmax - qmin) / 2;
        const double max_scale =
            std::max(std::fabs(min / static_cast<double>(symmetric_qmin)),
                     std::fabs(max / static_cast<double>(symmetric_qmax)));
        min = max_scale * static_cast<double>(symmetric_qmin);
        max = max_scale * static_cast<double>(symmetric_qmax);
    }
    min = std::min(min, 0.0);
    max = std::max(max, 0.0);
    TP_CHECK(qmin < qmax, "choose qparams: qmin must be < qmax");

    double scale = (max - min) / static_cast<double>(qmax - qmin);
    if (static_cast<float>(scale) == 0.0f ||
        std::isinf(1.0f / static_cast<float>(scale))) {
        scale = 0.1;
    }
    // A subnormal-range step would collapse the grid; widen the range instead.
    if (scale < kSmallScale) {
        const double original_scale = scale;
        scale = kSmallScale;
        if (min == 0.0) {
            max = kSmallScale * static_cast<double>(qmax - qmin);
        } else if (max == 0.0) {
            min = -kSmallScale * static_cast<double>(qmax - qmin);
        } else {
            const double amplifier = kSmallScale / original_scale;
            min *= amplifier;
            max *= amplifier;
        }
    }

    const double zero_point_from_min = static_cast<double>(qmin) - min / scale;
    const double zero_point_from_max = static_cast<double>(qmax) - max / scale;
    const double zero_point_from_min_error =
        std::abs(static_cast<double>(qmin)) - std::abs(min / scale);
    const double zero_point_from_max_error =
        std::abs(static_cast<double>(qmax)) - std::abs(max / scale);
    double anchor = zero_point_from_min_error < zero_point_from_max_error
                        ? zero_point_from_min
                        : zero_point_from_max;
    if (min < 0 && max > 0 && symmetric) {
        anchor = static_cast<double>(qmin + qmax) / 2.0;
    }

    int64_t zero_point = 0;
    if (anchor < static_cast<double>(qmin)) {
        zero_point = qmin;
    } else if (anchor > static_cast<double>(qmax)) {
        zero_point = qmax;
    } else {
        zero_point = static_cast<int64_t>(std::nearbyint(anchor));
    }
    return {scale, zero_point};
}

}  // namespace npu
}  // namespace tensorplay
