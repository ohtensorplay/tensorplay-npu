// Spectral transforms: the real-input FFT through the Ascend operator library
// and the short-time transform as a device composition over that FFT.

#include <optional>
#include <string>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "TpxOps.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;
namespace ops = tensorplay::tpx::ops;

const OpApi& rfft_api() {
    static const OpApi api("aclRfft1D");
    return api;
}

// ``backward`` keeps the unnormalised transform, ``forward`` scales by 1/n and
// ``ortho`` by 1/sqrt(n); the operator library names these by number.
int64_t rfft_norm_code(const std::string& norm) {
    if (norm == "backward") return 1;
    if (norm == "forward") return 2;
    if (norm == "ortho") return 3;
    return 0;
}

// Padding of the trailing time axis by one lane on each side.
Tensor pad_time(const Tensor& x, int64_t pad, const std::string& mode) {
    const std::vector<int64_t> lanes = {pad, pad};
    if (mode == "reflect") return ops::reflection_pad1d(x, lanes);
    return ops::constant_pad_nd(x, lanes, Scalar(0));
}

// -- real-input FFT ---------------------------------------------------------

Tensor fft_rfft_kernel(const Tensor& self, int64_t n, int64_t dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_rfft", sig::fft_rfft>::call(self, n, dim, norm);
    };
    const int64_t ndim = self.dim();
    const int64_t d = dim < 0 ? dim + ndim : dim;
    const int64_t code = rfft_norm_code(norm);
    if (!self.device().is_privateuse1() || self.dtype() != DType::Float32 || ndim < 1 ||
        d < 0 || d >= ndim || has_negative_stride(self) || code == 0 ||
        !rfft_api().valid()) {
        return host();
    }
    const int64_t N = self.size(d);
    // A length different from the current extent needs an input reshape the
    // launch does not express, so those calls keep the host result.
    if (!(n == -1 || (n >= 1 && n == N))) return host();
    const int64_t length = n > 0 ? n : N;
    if (length < 1) return host();

    std::vector<int64_t> out_shape;
    out_shape.reserve(static_cast<size_t>(ndim) + 1);
    for (int64_t i = 0; i < d; ++i) out_shape.push_back(self.size(i));
    out_shape.push_back(length / 2 + 1);
    for (int64_t i = d + 1; i < ndim; ++i) out_shape.push_back(self.size(i));
    out_shape.push_back(2);

    const int index = index_of(self.device());
    Tensor pairs = empty_on(out_shape, DType::Float32, index);
    // The transform fills real/imaginary pairs; folding the trailing axis turns
    // them into complex elements without a copy.
    if (pairs.numel() == 0) return ops::view_as_complex(pairs);
    AclArgs args;
    const AclTensorRef sr = args.tensor_format(self, ACL_FORMAT_ND);
    const AclTensorRef outr = args.tensor_format(pairs, ACL_FORMAT_ND);
    rfft_api().run(index, sr, length, d, code, outr);
    return ops::view_as_complex(pairs);
}

// -- short-time Fourier transform -------------------------------------------

Tensor stft_kernel(const Tensor& self, int64_t n_fft, std::optional<int64_t> hop_length,
                   std::optional<int64_t> win_length, const std::optional<Tensor>& window,
                   bool center, const std::string& pad_mode, bool normalized, bool onesided,
                   bool return_complex) {
    auto host = [&] {
        return cpu_fallback::Kernel<"stft", sig::stft>::call(
            self, n_fft, hop_length, win_length, window, center, pad_mode, normalized,
            onesided, return_complex);
    };
    if (!self.device().is_privateuse1() || self.dtype() != DType::Float32 ||
        (self.dim() != 1 && self.dim() != 2) || !onesided ||
        (pad_mode != "constant" && pad_mode != "reflect") || n_fft <= 0 ||
        !rfft_api().valid()) {
        return host();
    }
    const int64_t hop = hop_length.value_or(n_fft >> 2);
    const int64_t win = win_length.value_or(n_fft);
    if (hop <= 0 || win <= 0 || win > n_fft) return host();
    if (window.has_value() && window->defined() &&
        (window->dim() != 1 || window->size(0) != win || window->dtype() != DType::Float32)) {
        return host();
    }

    Tensor x = self.contiguous();
    const bool was_1d = x.dim() == 1;
    if (was_1d) x = ops::unsqueeze(x, 0);
    if (center) x = pad_time(x, n_fft / 2, pad_mode);
    if (x.size(1) < n_fft) return host();

    const int64_t frames = (x.size(1) - n_fft) / hop + 1;
    Tensor windows = ops::as_strided(
        x, {x.size(0), frames, n_fft},
        {x.stride(0), hop * x.stride(1), x.stride(1)}, std::nullopt);
    if (window.has_value() && window->defined()) {
        Tensor w = *window;
        if (win < n_fft) {
            // The window occupies the centred span of the transform length;
            // positions outside it contribute nothing.
            const int64_t left = (n_fft - win) / 2;
            w = ops::constant_pad_nd(w, {left, n_fft - win - left}, Scalar(0));
        }
        windows = ops::mul(windows, w);
    }

    Tensor out = ops::fft_rfft(windows, n_fft, -1, normalized ? "ortho" : "backward");
    out = ops::transpose(out, -2, -1);
    if (was_1d) out = ops::squeeze(out, 0);
    return return_complex ? out : ops::view_as_real(out);
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUSpectralKernels) {
    m.impl("fft_rfft", static_cast<sig::fft_rfft*>(&fft_rfft_kernel));
    m.impl("stft", static_cast<sig::stft*>(&stft_kernel));
}

}  // namespace npu
}  // namespace tensorplay