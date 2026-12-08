// Spectral transforms: the real-input FFT through the Ascend operator library
// and the short-time transform as a device composition over that FFT.

#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "TpxOps.h"
#include "tensorplay/ops/KernelSignatures.h"
#include "tensorplay/ops/TensorRedispatchGenerated.h"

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

// -- complex transforms -----------------------------------------------------
//
// The operator library exposes a real-input transform only.  A complex
// transform splits into two real transforms, one of each plane, and the two
// spectra recombine with the cross terms of complex multiplication.  A real
// transform returns half the spectrum, which the conjugate symmetry expands to
// the full length.

int64_t norm_dim(int64_t dim, int64_t ndim) { return dim < 0 ? dim + ndim : dim; }

bool valid_norm(const std::string& norm) {
    return norm == "backward" || norm == "forward" || norm == "ortho";
}

// Scale the unnormalised transform for the chosen convention.  ``backward``
// leaves the forward transform plain and divides the inverse by the signal
// size; ``forward`` does the opposite; ``ortho`` divides both by its root.
double norm_scale(const std::string& norm, int64_t total, bool inverse) {
    if (total <= 0) return 1.0;
    if (norm == "backward") {
        return inverse ? 1.0 / static_cast<double>(total) : 1.0;
    }
    if (norm == "forward") {
        return inverse ? 1.0 : 1.0 / static_cast<double>(total);
    }
    return 1.0 / std::sqrt(static_cast<double>(total));
}

Tensor permute_dims(const Tensor& t, const std::vector<int64_t>& perm) {
    return tensorplay::detail::redispatch_permute_function(t, perm);
}

Tensor flip_dim(const Tensor& t, int64_t dim) {
    return tensorplay::detail::redispatch_flip_function(t, {dim});
}

std::vector<int64_t> inverse_perm(const std::vector<int64_t>& perm) {
    std::vector<int64_t> inv(perm.size());
    for (size_t i = 0; i < perm.size(); ++i) {
        inv[static_cast<size_t>(perm[i])] = static_cast<int64_t>(i);
    }
    return inv;
}

// Move ``dim`` to the innermost position so the trailing-axis helpers apply.
std::pair<Tensor, std::vector<int64_t>> to_last(const Tensor& t, int64_t dim) {
    const int64_t ndim = t.dim();
    std::vector<int64_t> perm;
    perm.reserve(static_cast<size_t>(ndim));
    for (int64_t i = 0; i < ndim; ++i) {
        if (i != dim) perm.push_back(i);
    }
    perm.push_back(dim);
    return {permute_dims(t, perm), perm};
}

Tensor resize_last(const Tensor& x, int64_t length) {
    const int64_t current = x.size(-1);
    if (length == current) return x;
    if (length < current) return ops::narrow(x, -1, 0, length);
    return ops::constant_pad_nd(x, {0, length - current}, Scalar(0));
}

// Pad or trim ``t`` along ``dim`` to ``length``.
Tensor resize_dim(const Tensor& t, int64_t dim, int64_t length) {
    if (t.size(dim) == length) return t;
    auto [moved, perm] = to_last(t, dim);
    return permute_dims(resize_last(moved, length), inverse_perm(perm));
}

std::pair<Tensor, Tensor> split_complex(const Tensor& c) {
    Tensor pairs = ops::view_as_real(c);
    Tensor re = ops::squeeze(ops::narrow(pairs, -1, 0, 1), -1);
    Tensor im = ops::squeeze(ops::narrow(pairs, -1, 1, 1), -1);
    return {re, im};
}

Tensor join_complex(const Tensor& re, const Tensor& im) {
    Tensor pairs = ops::cat({ops::unsqueeze(re, -1), ops::unsqueeze(im, -1)}, -1);
    return ops::view_as_complex(pairs.contiguous());
}

// Expand a half spectrum of a real signal to the full length ``N`` along
// ``dim`` by the conjugate symmetry: X[k] = conj(X[N - k]).
std::pair<Tensor, Tensor> complete_1d(const Tensor& re, const Tensor& im, int64_t dim,
                                      int64_t N) {
    const int64_t half = re.size(dim);
    const int64_t mirror = N - half;
    if (mirror <= 0) return {re, im};
    Tensor src_re = flip_dim(ops::narrow(re, dim, 1, mirror), dim).contiguous();
    Tensor src_im = flip_dim(ops::narrow(im, dim, 1, mirror), dim).contiguous();
    Tensor full_re = ops::cat({re, src_re}, dim);
    Tensor full_im = ops::cat({im, ops::neg(src_im)}, dim);
    return {full_re, full_im};
}

Tensor roll_dim(const Tensor& t, int64_t shift, int64_t dim) {
    const int64_t n = t.size(dim);
    if (n == 0) return t;
    const int64_t s = ((shift % n) + n) % n;
    if (s == 0) return t;
    Tensor tail = ops::narrow(t, dim, n - s, s);
    Tensor head = ops::narrow(t, dim, 0, n - s);
    return ops::cat({tail, head}, dim);
}

// Full spectrum of a real plane along ``dim``.  ``plane`` must already have
// ``N`` elements on that axis.
std::pair<Tensor, Tensor> real_full_spectrum(const Tensor& plane, int64_t dim, int64_t N) {
    Tensor half = ops::fft_rfft(plane.contiguous(), -1, dim, std::string("backward"));
    auto parts = split_complex(half);
    return complete_1d(parts.first, parts.second, dim, N);
}

// One complex transform along ``dim``: the two plane transforms, folded by the
// cross terms of (re + i im)(cos + i sin).  The inverse is the conjugate of the
// forward transform of the conjugate input.
std::pair<Tensor, Tensor> c2c_dim(const Tensor& re, const Tensor& im, int64_t dim,
                                  int64_t N, bool inverse) {
    auto A = real_full_spectrum(re, dim, N);
    auto B = real_full_spectrum(im, dim, N);
    if (!inverse) {
        return {ops::sub(A.first, B.second, Scalar(static_cast<int64_t>(1))),
                ops::add(A.second, B.first, Scalar(static_cast<int64_t>(1)))};
    }
    Tensor cr = ops::add(A.first, B.second, Scalar(static_cast<int64_t>(1)));
    Tensor ci = ops::sub(A.second, B.first, Scalar(static_cast<int64_t>(1)));
    return {cr, ops::neg(ci)};
}

void apply_scale(Tensor& re, Tensor& im, double scale) {
    if (scale == 1.0) return;
    re = ops::mul(re, Scalar(scale));
    im = ops::mul(im, Scalar(scale));
}

constexpr int64_t kFftMaxLength = 1 << 20;

bool complex_input(const Tensor& t) {
    return t.device().is_privateuse1() && t.dtype() == DType::ComplexFloat &&
           t.is_contiguous() && rfft_api().valid();
}

bool real_input(const Tensor& t) {
    return t.device().is_privateuse1() && t.dtype() == DType::Float32 &&
           t.is_contiguous() && rfft_api().valid();
}

// -- 1-D transform ----------------------------------------------------------

Tensor fft_c2c_1d(const Tensor& self, int64_t n, int64_t dim, const std::string& norm,
                  bool inverse) {
    const int64_t ndim = self.dim();
    const int64_t d = norm_dim(dim, ndim);
    const int64_t length = n > 0 ? n : self.size(d);
    if (d < 0 || d >= ndim || length < 1 || length > kFftMaxLength) return Tensor();
    auto parts = split_complex(self);
    Tensor re = resize_dim(parts.first, d, length);
    Tensor im = resize_dim(parts.second, d, length);
    auto out = c2c_dim(re, im, d, length, inverse);
    apply_scale(out.first, out.second, norm_scale(norm, length, inverse));
    return join_complex(out.first, out.second);
}

Tensor fft_fft_kernel(const Tensor& self, int64_t n, int64_t dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_fft", sig::fft_fft>::call(self, n, dim, norm);
    };
    if (!complex_input(self) || !valid_norm(norm)) return host();
    Tensor out = fft_c2c_1d(self, n, dim, norm, false);
    if (!out.defined()) return host();
    return out;
}

Tensor fft_ifft_kernel(const Tensor& self, int64_t n, int64_t dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_ifft", sig::fft_ifft>::call(self, n, dim, norm);
    };
    if (!complex_input(self) || !valid_norm(norm)) return host();
    Tensor out = fft_c2c_1d(self, n, dim, norm, true);
    if (!out.defined()) return host();
    return out;
}

Tensor fft_irfft_kernel(const Tensor& self, int64_t n, int64_t dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_irfft", sig::fft_irfft>::call(self, n, dim, norm);
    };
    if (!complex_input(self) || !valid_norm(norm)) return host();
    const int64_t ndim = self.dim();
    const int64_t d = norm_dim(dim, ndim);
    if (d < 0 || d >= ndim) return host();
    const int64_t half = self.size(d);
    const int64_t length = n > 0 ? n : 2 * (half - 1);
    if (length < 1 || length > kFftMaxLength || half != length / 2 + 1) return host();
    auto parts = split_complex(self);
    auto full = complete_1d(parts.first, parts.second, d, length);
    auto out = c2c_dim(full.first, full.second, d, length, true);
    apply_scale(out.first, out.second, norm_scale(norm, length, true));
    return out.first;
}

// -- 2-D transform ----------------------------------------------------------

struct Fft2Sizes {
    int64_t n0;
    int64_t n1;
};

bool resolve_fft2(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                  const std::vector<int64_t>& dim, int64_t& d0, int64_t& d1, Fft2Sizes& sz) {
    const int64_t ndim = self.dim();
    if (dim.size() != 2) return false;
    d0 = norm_dim(dim[0], ndim);
    d1 = norm_dim(dim[1], ndim);
    if (d0 < 0 || d0 >= ndim || d1 < 0 || d1 >= ndim || d0 == d1) return false;
    sz.n0 = self.size(d0);
    sz.n1 = self.size(d1);
    if (s.has_value()) {
        if (s->size() != 2) return false;
        sz.n0 = (*s)[0];
        sz.n1 = (*s)[1];
    }
    if (sz.n0 < 1 || sz.n1 < 1 || sz.n0 > kFftMaxLength || sz.n1 > kFftMaxLength) {
        return false;
    }
    return true;
}

Tensor fft_c2c_2d(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                  const std::vector<int64_t>& dim, const std::string& norm, bool inverse) {
    int64_t d0 = 0, d1 = 0;
    Fft2Sizes sz{0, 0};
    if (!resolve_fft2(self, s, dim, d0, d1, sz)) return Tensor();
    auto parts = split_complex(self);
    Tensor re = resize_dim(parts.first, d0, sz.n0);
    Tensor im = resize_dim(parts.second, d0, sz.n0);
    auto step0 = c2c_dim(re, im, d0, sz.n0, inverse);
    re = resize_dim(step0.first, d1, sz.n1);
    im = resize_dim(step0.second, d1, sz.n1);
    auto out = c2c_dim(re, im, d1, sz.n1, inverse);
    apply_scale(out.first, out.second, norm_scale(norm, sz.n0 * sz.n1, inverse));
    return join_complex(out.first, out.second);
}

Tensor fft_fft2_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                       const std::vector<int64_t>& dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_fft2", sig::fft_fft2>::call(self, s, dim, norm);
    };
    if (!complex_input(self) || !valid_norm(norm)) return host();
    Tensor out = fft_c2c_2d(self, s, dim, norm, false);
    if (!out.defined()) return host();
    return out;
}

Tensor fft_ifft2_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                        const std::vector<int64_t>& dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_ifft2", sig::fft_ifft2>::call(self, s, dim, norm);
    };
    if (!complex_input(self) || !valid_norm(norm)) return host();
    Tensor out = fft_c2c_2d(self, s, dim, norm, true);
    if (!out.defined()) return host();
    return out;
}

// A real 2-D input: the full complex transform, then the trailing axis cut to
// its half spectrum.
Tensor fft_rfft2_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                        const std::vector<int64_t>& dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_rfft2", sig::fft_rfft2>::call(self, s, dim, norm);
    };
    if (!real_input(self) || !valid_norm(norm)) return host();
    int64_t d0 = 0, d1 = 0;
    Fft2Sizes sz{0, 0};
    if (!resolve_fft2(self, s, dim, d0, d1, sz)) return host();
    Tensor re = resize_dim(self, d0, sz.n0);
    Tensor im = resize_dim(ops::mul(self, Scalar(0)), d0, sz.n0);
    auto step0 = c2c_dim(re, im, d0, sz.n0, false);
    re = resize_dim(step0.first, d1, sz.n1);
    im = resize_dim(step0.second, d1, sz.n1);
    auto out = c2c_dim(re, im, d1, sz.n1, false);
    const int64_t half = sz.n1 / 2 + 1;
    if (out.first.size(d1) != half) {
        out.first = ops::narrow(out.first, d1, 0, half);
        out.second = ops::narrow(out.second, d1, 0, half);
    }
    apply_scale(out.first, out.second, norm_scale(norm, sz.n0 * sz.n1, false));
    return join_complex(out.first, out.second);
}

// Complete the last axis through the 2-D conjugate symmetry, which reflects the
// other transformed axis as well: X[k0, k1] = conj(X[(N0 - k0) % N0, N1 - k1]).
std::pair<Tensor, Tensor> complete_2d(const Tensor& re, const Tensor& im, int64_t d0,
                                      int64_t d1, int64_t N0, int64_t N1) {
    const int64_t half = re.size(d1);
    const int64_t mirror = N1 - half;
    if (mirror <= 0) return {re, im};
    Tensor gre = roll_dim(flip_dim(re, d0).contiguous(), 1, d0);
    Tensor gim = roll_dim(flip_dim(im, d0).contiguous(), 1, d0);
    Tensor src_re = flip_dim(ops::narrow(gre, d1, 1, mirror), d1).contiguous();
    Tensor src_im = flip_dim(ops::narrow(gim, d1, 1, mirror), d1).contiguous();
    Tensor full_re = ops::cat({re, src_re}, d1);
    Tensor full_im = ops::cat({im, ops::neg(src_im)}, d1);
    return {full_re, full_im};
}

Tensor fft_irfft2_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                         const std::vector<int64_t>& dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_irfft2", sig::fft_irfft2>::call(self, s, dim, norm);
    };
    if (!complex_input(self) || !valid_norm(norm)) return host();
    int64_t d0 = 0, d1 = 0;
    Fft2Sizes sz{0, 0};
    const std::vector<int64_t> full_dim = dim;
    if (!resolve_fft2(self, std::nullopt, full_dim, d0, d1, sz)) return host();
    int64_t n0 = self.size(d0);
    int64_t n1 = 2 * (self.size(d1) - 1);
    if (s.has_value()) {
        if (s->size() != 2) return host();
        n0 = (*s)[0];
        n1 = (*s)[1];
    }
    if (self.size(d1) != n1 / 2 + 1 || n0 < 1 || n1 < 1) return host();
    if (n0 > kFftMaxLength || n1 > kFftMaxLength) return host();
    auto parts = split_complex(self);
    Tensor re = resize_dim(parts.first, d0, n0);
    Tensor im = resize_dim(parts.second, d0, n0);
    auto full = complete_2d(re, im, d0, d1, n0, n1);
    auto step0 = c2c_dim(full.first, full.second, d0, n0, true);
    auto out = c2c_dim(step0.first, step0.second, d1, n1, true);
    apply_scale(out.first, out.second, norm_scale(norm, n0 * n1, true));
    return out.first;
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUSpectralKernels) {
    m.impl("fft_rfft", static_cast<sig::fft_rfft*>(&fft_rfft_kernel));
    m.impl("fft_fft", static_cast<sig::fft_fft*>(&fft_fft_kernel));
    m.impl("fft_ifft", static_cast<sig::fft_ifft*>(&fft_ifft_kernel));
    m.impl("fft_irfft", static_cast<sig::fft_irfft*>(&fft_irfft_kernel));
    m.impl("fft_fft2", static_cast<sig::fft_fft2*>(&fft_fft2_kernel));
    m.impl("fft_ifft2", static_cast<sig::fft_ifft2*>(&fft_ifft2_kernel));
    m.impl("fft_rfft2", static_cast<sig::fft_rfft2*>(&fft_rfft2_kernel));
    m.impl("fft_irfft2", static_cast<sig::fft_irfft2*>(&fft_irfft2_kernel));
    m.impl("stft", static_cast<sig::stft*>(&stft_kernel));
}

}  // namespace npu
}  // namespace tensorplay