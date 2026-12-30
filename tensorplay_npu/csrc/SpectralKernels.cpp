// Spectral transforms: the real-input FFT through the Ascend operator library
// and the short-time transform as a device composition over that FFT.

#include <algorithm>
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

// The adjoint of a forward transform carries the forward convention, and the
// adjoint of an inverse transform carries the inverse convention.  Pairing the
// opposite name with the inverse direction produces those same factors.
std::string adjoint_norm(const std::string& norm) {
    if (norm == "backward") return "forward";
    if (norm == "forward") return "backward";
    return norm;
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

Tensor real_part(const Tensor& c) { return split_complex(c.contiguous()).first; }

// Pad or trim a complex tensor along ``dim`` through its two real planes, so
// the layout helpers only ever see real storage.
Tensor resize_complex(const Tensor& c, int64_t dim, int64_t length) {
    if (c.size(dim) == length) return c;
    auto parts = split_complex(c);
    return join_complex(resize_dim(parts.first, dim, length),
                        resize_dim(parts.second, dim, length));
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

Tensor fft_r2c_1d(const Tensor& self, int64_t n, int64_t dim, const std::string& norm,
                  bool inverse) {
    const int64_t ndim = self.dim();
    const int64_t d = norm_dim(dim, ndim);
    const int64_t length = n > 0 ? n : self.size(d);
    if (d < 0 || d >= ndim || length < 1 || length > kFftMaxLength) return Tensor();
    Tensor re = resize_dim(self, d, length);
    auto out = real_full_spectrum(re, d, length);
    if (inverse) out.second = ops::neg(out.second);
    apply_scale(out.first, out.second, norm_scale(norm, length, inverse));
    return join_complex(out.first, out.second);
}

Tensor fft_fft_kernel(const Tensor& self, int64_t n, int64_t dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_fft", sig::fft_fft>::call(self, n, dim, norm);
    };
    if (!valid_norm(norm)) return host();
    Tensor out;
    if (complex_input(self)) {
        out = fft_c2c_1d(self, n, dim, norm, false);
    } else if (real_input(self)) {
        out = fft_r2c_1d(self, n, dim, norm, false);
    } else {
        return host();
    }
    if (!out.defined()) return host();
    return out;
}

Tensor fft_ifft_kernel(const Tensor& self, int64_t n, int64_t dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_ifft", sig::fft_ifft>::call(self, n, dim, norm);
    };
    if (!valid_norm(norm)) return host();
    Tensor out;
    if (complex_input(self)) {
        out = fft_c2c_1d(self, n, dim, norm, true);
    } else if (real_input(self)) {
        out = fft_r2c_1d(self, n, dim, norm, true);
    } else {
        return host();
    }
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

Tensor fft_r2c_2d(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                  const std::vector<int64_t>& dim, const std::string& norm, bool inverse) {
    int64_t d0 = 0, d1 = 0;
    Fft2Sizes sz{0, 0};
    if (!resolve_fft2(self, s, dim, d0, d1, sz)) return Tensor();
    Tensor re0 = resize_dim(self, d0, sz.n0);
    auto step0 = real_full_spectrum(re0, d0, sz.n0);
    if (inverse) step0.second = ops::neg(step0.second);
    Tensor re = resize_dim(step0.first, d1, sz.n1);
    Tensor im = resize_dim(step0.second, d1, sz.n1);
    auto out = c2c_dim(re, im, d1, sz.n1, inverse);
    apply_scale(out.first, out.second, norm_scale(norm, sz.n0 * sz.n1, inverse));
    return join_complex(out.first, out.second);
}

Tensor fft_fft2_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                       const std::vector<int64_t>& dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_fft2", sig::fft_fft2>::call(self, s, dim, norm);
    };
    if (!valid_norm(norm)) return host();
    Tensor out;
    if (complex_input(self)) {
        out = fft_c2c_2d(self, s, dim, norm, false);
    } else if (real_input(self)) {
        out = fft_r2c_2d(self, s, dim, norm, false);
    } else {
        return host();
    }
    if (!out.defined()) return host();
    return out;
}

Tensor fft_ifft2_kernel(const Tensor& self, const std::optional<std::vector<int64_t>>& s,
                        const std::vector<int64_t>& dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_ifft2", sig::fft_ifft2>::call(self, s, dim, norm);
    };
    if (!valid_norm(norm)) return host();
    Tensor out;
    if (complex_input(self)) {
        out = fft_c2c_2d(self, s, dim, norm, true);
    } else if (real_input(self)) {
        out = fft_r2c_2d(self, s, dim, norm, true);
    } else {
        return host();
    }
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

// -- adjoints ---------------------------------------------------------------
//
// A transform's adjoint runs the opposite direction with the convention of the
// direction it came from.  The one-sided inverse additionally weighs the bins
// whose conjugate partner fell outside the retained half, so those are doubled
// before or after the opposite transform.

Tensor double_band(const Tensor& t, int64_t dim, int64_t interior_end) {
    const int64_t bins = t.size(dim);
    if (interior_end <= 1 || interior_end > bins) return t;
    Tensor head = ops::narrow(t, dim, 0, 1);
    Tensor mid = ops::mul(ops::narrow(t, dim, 1, interior_end - 1), Scalar(2.0));
    if (interior_end == bins) return ops::cat({head, mid}, dim);
    Tensor rest = ops::narrow(t, dim, interior_end, bins - interior_end);
    return ops::cat({head, mid, rest}, dim);
}

Tensor fft_c2c_backward_1d(const Tensor& grad, int64_t input_len, int64_t dim,
                           const std::string& norm, bool inverse) {
    const int64_t d = norm_dim(dim, grad.dim());
    if (d < 0 || d >= grad.dim()) return Tensor();
    Tensor t = fft_c2c_1d(grad, grad.size(d), d, adjoint_norm(norm), inverse);
    if (!t.defined()) return Tensor();
    return resize_complex(t, d, input_len);
}

Tensor fft_fft_backward_kernel(const Tensor& grad_output, const Tensor& self, int64_t dim,
                               const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_fft_backward", sig::fft_fft_backward>::call(
            grad_output, self, dim, norm);
    };
    if (!complex_input(grad_output) || !valid_norm(norm)) return host();
    const int64_t d = norm_dim(dim, self.dim());
    if (d < 0 || d >= self.dim()) return host();
    Tensor t = fft_c2c_backward_1d(grad_output, self.size(d), d, norm, /*inverse=*/true);
    if (!t.defined()) return host();
    return self.dtype() == DType::ComplexFloat ? t : real_part(t);
}

Tensor fft_ifft_backward_kernel(const Tensor& grad_output, const Tensor& self, int64_t dim,
                                const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_ifft_backward", sig::fft_ifft_backward>::call(
            grad_output, self, dim, norm);
    };
    if (!complex_input(grad_output) || !valid_norm(norm)) return host();
    const int64_t d = norm_dim(dim, self.dim());
    if (d < 0 || d >= self.dim()) return host();
    Tensor t = fft_c2c_backward_1d(grad_output, self.size(d), d, norm, /*inverse=*/false);
    if (!t.defined()) return host();
    return self.dtype() == DType::ComplexFloat ? t : real_part(t);
}

Tensor fft_rfft_backward_kernel(const Tensor& grad_output, const Tensor& self, int64_t dim,
                                const std::string& norm, int64_t n) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_rfft_backward", sig::fft_rfft_backward>::call(
            grad_output, self, dim, norm, n);
    };
    if (!complex_input(grad_output) || !valid_norm(norm)) return host();
    const int64_t d = norm_dim(dim, self.dim());
    if (d < 0 || d >= self.dim()) return host();
    const int64_t input_len = self.size(d);
    const int64_t signal_len = n > 0 ? n : input_len;
    if (signal_len < 1 || signal_len > kFftMaxLength) return host();
    if (grad_output.size(d) != signal_len / 2 + 1) return host();
    // The forward kept only the first half of the spectrum; the upper half is
    // restored as zeros before the opposite transform, matching the discarded
    // bins the forward never produced.
    auto parts = split_complex(grad_output);
    Tensor re = resize_dim(parts.first.contiguous(), d, signal_len);
    Tensor im = resize_dim(parts.second.contiguous(), d, signal_len);
    auto out = c2c_dim(re, im, d, signal_len, /*inverse=*/true);
    apply_scale(out.first, out.second, norm_scale(adjoint_norm(norm), signal_len, true));
    return resize_dim(out.first, d, input_len);
}

Tensor fft_irfft_backward_kernel(const Tensor& grad_output, const Tensor& self, int64_t dim,
                                 const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_irfft_backward", sig::fft_irfft_backward>::call(
            grad_output, self, dim, norm);
    };
    if (!real_input(grad_output) || !valid_norm(norm)) return host();
    const int64_t d = norm_dim(dim, self.dim());
    if (d < 0 || d >= self.dim()) return host();
    const int64_t freq_bins = self.size(d);
    if (freq_bins < 1 || grad_output.size(d) != 2 * (freq_bins - 1)) return host();
    // The forward folded the real signal to its one-sided spectrum; redo that
    // transform on the gradient, then restore the doubled interior bins.
    Tensor t = ops::fft_rfft(grad_output.contiguous(), -1, d, adjoint_norm(norm));
    const int64_t double_length = grad_output.size(d) - t.size(d);
    if (double_length > 0) t = double_band(t, d, 1 + double_length);
    return resize_dim(t, d, freq_bins);
}

// Forward transform of two planes that converts a real 2-D signal to its right
// one-sided spectrum, leaving the scale for the caller.
std::pair<Tensor, Tensor> rfft2_planes(const Tensor& x, int64_t d0, int64_t d1,
                                       int64_t n0) {
    Tensor half = ops::fft_rfft(x.contiguous(), -1, d1, std::string("backward"));
    auto parts = split_complex(half);
    return c2c_dim(parts.first.contiguous(), parts.second.contiguous(), d0, n0, false);
}

Tensor fft_c2c_2d_backward(const Tensor& grad, const Tensor& self,
                           const std::vector<int64_t>& dim, const std::string& norm,
                           bool inverse) {
    const int64_t ndim = self.dim();
    if (dim.size() != 2) return Tensor();
    const int64_t d0 = norm_dim(dim[0], ndim);
    const int64_t d1 = norm_dim(dim[1], ndim);
    if (d0 < 0 || d0 >= ndim || d1 < 0 || d1 >= ndim || d0 == d1) return Tensor();
    const int64_t g0 = grad.size(d0);
    const int64_t g1 = grad.size(d1);
    if (g0 < 1 || g1 < 1 || g0 > kFftMaxLength || g1 > kFftMaxLength) return Tensor();
    auto parts = split_complex(grad);
    auto step0 = c2c_dim(parts.first.contiguous(), parts.second.contiguous(), d0, g0, inverse);
    auto out = c2c_dim(step0.first, step0.second, d1, g1, inverse);
    apply_scale(out.first, out.second, norm_scale(adjoint_norm(norm), g0 * g1, inverse));
    out.first = resize_dim(out.first, d0, self.size(d0));
    out.first = resize_dim(out.first, d1, self.size(d1));
    out.second = resize_dim(out.second, d0, self.size(d0));
    out.second = resize_dim(out.second, d1, self.size(d1));
    return join_complex(out.first, out.second);
}

Tensor fft_fft2_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                const std::optional<std::vector<int64_t>>& s,
                                const std::vector<int64_t>& dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_fft2_backward", sig::fft_fft2_backward>::call(
            grad_output, self, s, dim, norm);
    };
    if (!complex_input(grad_output) || !valid_norm(norm)) return host();
    Tensor out = fft_c2c_2d_backward(grad_output, self, dim, norm, /*inverse=*/true);
    if (!out.defined()) return host();
    return self.dtype() == DType::ComplexFloat ? out : real_part(out);
}

Tensor fft_ifft2_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                 const std::optional<std::vector<int64_t>>& s,
                                 const std::vector<int64_t>& dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_ifft2_backward", sig::fft_ifft2_backward>::call(
            grad_output, self, s, dim, norm);
    };
    if (!complex_input(grad_output) || !valid_norm(norm)) return host();
    Tensor out = fft_c2c_2d_backward(grad_output, self, dim, norm, /*inverse=*/false);
    if (!out.defined()) return host();
    return self.dtype() == DType::ComplexFloat ? out : real_part(out);
}

Tensor fft_rfft2_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                 const std::optional<std::vector<int64_t>>& s,
                                 const std::vector<int64_t>& dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_rfft2_backward", sig::fft_rfft2_backward>::call(
            grad_output, self, s, dim, norm);
    };
    if (!complex_input(grad_output) || !valid_norm(norm)) return host();
    int64_t d0 = 0, d1 = 0;
    Fft2Sizes sz{0, 0};
    if (!resolve_fft2(self, s, dim, d0, d1, sz)) return host();
    // The forward retained one half along the last axis; the opposite transform
    // sees the zeros the onesided map dropped, then the real part.
    auto parts = split_complex(grad_output);
    Tensor re = resize_dim(parts.first.contiguous(), d0, sz.n0);
    re = resize_dim(re, d1, sz.n1);
    Tensor im = resize_dim(parts.second.contiguous(), d0, sz.n0);
    im = resize_dim(im, d1, sz.n1);
    auto step0 = c2c_dim(re, im, d0, sz.n0, /*inverse=*/true);
    auto out = c2c_dim(step0.first, step0.second, d1, sz.n1, /*inverse=*/true);
    apply_scale(out.first, out.second, norm_scale(norm, sz.n0 * sz.n1, false));
    Tensor t = resize_dim(out.first, d0, self.size(d0));
    t = resize_dim(t, d1, self.size(d1));
    return t;
}

Tensor fft_irfft2_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                  const std::optional<std::vector<int64_t>>& s,
                                  const std::vector<int64_t>& dim, const std::string& norm) {
    auto host = [&] {
        return cpu_fallback::Kernel<"fft_irfft2_backward", sig::fft_irfft2_backward>::call(
            grad_output, self, s, dim, norm);
    };
    if (!real_input(grad_output) || !valid_norm(norm)) return host();
    const int64_t ndim = self.dim();
    if (dim.size() != 2) return host();
    const int64_t d0 = norm_dim(dim[0], ndim);
    const int64_t d1 = norm_dim(dim[1], ndim);
    if (d0 < 0 || d0 >= ndim || d1 < 0 || d1 >= ndim || d0 == d1) return host();
    int64_t n0 = self.size(d0);
    int64_t n1 = 2 * (self.size(d1) - 1);
    if (s.has_value()) {
        if (s->size() != 2) return host();
        n0 = (*s)[0];
        n1 = (*s)[1];
    }
    if (n0 < 1 || n1 < 1 || n0 > kFftMaxLength || n1 > kFftMaxLength) return host();
    if (self.size(d1) != n1 / 2 + 1) return host();
    Tensor g = resize_dim(grad_output, d0, n0);
    g = resize_dim(g, d1, n1);
    auto spec = rfft2_planes(g, d0, d1, n0);
    apply_scale(spec.first, spec.second, norm_scale(adjoint_norm(norm), n0 * n1, false));
    Tensor re = resize_dim(spec.first, d0, self.size(d0));
    re = resize_dim(re, d1, self.size(d1));
    Tensor im = resize_dim(spec.second, d0, self.size(d0));
    im = resize_dim(im, d1, self.size(d1));
    const int64_t interior_end = (n1 + 1) / 2;
    re = double_band(re, d1, interior_end);
    im = double_band(im, d1, interior_end);
    return join_complex(re, im);
}

// -- short-time reconstruction ----------------------------------------------
//
// The forward frames the (optionally padded) signal into overlapping windows
// and transforms each one.  Its adjoint transforms the gradient back into a
// time frame per window, weighs each frame by the window, and folds the frames
// over the signal positions -- the inverse of the same framing, available on
// the device as the fold behind the sliding-window extraction.

// The window over the whole transform length, centred; a rectangle of the
// given length stands in for an absent window.
Tensor window_full(const Tensor& input, const std::optional<Tensor>& window, int64_t win,
                   int64_t n_fft) {
    const int64_t left = (n_fft - win) / 2;
    const int64_t right = n_fft - win - left;
    Tensor base = (window.has_value() && window->defined())
                      ? window->contiguous()
                      : Tensor::ones({win}, DType::Float32, input.device(), false);
    if (left == 0 && right == 0) return base;
    return ops::constant_pad_nd(base, {left, right}, Scalar(0));
}

// Fold windowed frames of size ``n_fft`` advancing by ``hop`` back onto a
// signal of ``length`` samples per batch row.
Tensor fold_frames(const Tensor& frames, int64_t batch, int64_t length, int64_t n_fft,
                   int64_t hop) {
    return ops::unfold_backward(frames, {batch, length}, 1, n_fft, hop);
}

Tensor istft_kernel(const Tensor& input, int64_t n_fft, std::optional<int64_t> hop_length,
                    std::optional<int64_t> win_length, const std::optional<Tensor>& window,
                    bool center, bool normalized, bool onesided, std::optional<int64_t> length,
                    bool return_complex) {
    auto host = [&] {
        return cpu_fallback::Kernel<"istft", sig::istft>::call(
            input, n_fft, hop_length, win_length, window, center, normalized, onesided,
            length, return_complex);
    };
    if (!complex_input(input) || return_complex || !onesided) return host();
    const int64_t ndim = input.dim();
    if (ndim != 2 && ndim != 3) return host();
    const int64_t hop = hop_length.value_or(n_fft >> 2);
    const int64_t win = win_length.value_or(n_fft);
    if (hop <= 0 || hop > win || win <= 0 || win > n_fft || n_fft < 2) return host();
    if (n_fft % 2 != 0) return host();
    const int64_t freq = input.size(ndim - 2);
    const int64_t frames = input.size(ndim - 1);
    if (freq != n_fft / 2 + 1 || frames < 1) return host();
    if (window.has_value() && window->defined() &&
        (window->dim() != 1 || window->size(0) != win || window->dtype() != DType::Float32)) {
        return host();
    }
    const bool was_2d = ndim == 2;
    const int64_t batch = was_2d ? 1 : input.size(0);
    const int64_t full_len = n_fft + hop * (frames - 1);
    if (full_len > kFftMaxLength) return host();

    // Each column is one window's spectrum; reshape so the transform runs over
    // the packed (frame, frequency) rows.
    Tensor permuted =
        was_2d ? ops::transpose(input, 0, 1) : ops::transpose(input, 1, 2);
    Tensor cols = ops::reshape(permuted, {batch * frames, freq}).contiguous();
    const std::string norm = normalized ? "ortho" : "backward";
    Tensor time = ops::fft_irfft(cols, n_fft, -1, norm);
    Tensor frame3 = ops::reshape(time, {batch, frames, n_fft});

    Tensor wf = window_full(input, window, win, n_fft);
    Tensor windowed = ops::mul(frame3, wf);
    Tensor folded = fold_frames(windowed, batch, full_len, n_fft, hop);

    // The overlap envelope is the same fold over the squared window.
    Tensor win2 = ops::mul(wf, wf);
    Tensor env_frames = ops::mul(
        Tensor::ones({frames, n_fft}, DType::Float32, input.device(), false), win2);
    env_frames = ops::unsqueeze(env_frames, 0);
    Tensor env = fold_frames(env_frames, 1, full_len, n_fft, hop);
    env = ops::reshape(env, {full_len});

    const int64_t start = center ? n_fft / 2 : 0;
    int64_t end;
    if (length.has_value()) end = start + *length;
    else if (center) end = full_len - n_fft / 2;
    else end = full_len;
    end = std::min(end, full_len);
    if (end <= start) return host();

    Tensor yc = ops::narrow(folded, 1, start, end - start);
    Tensor ec = ops::reshape(ops::narrow(env, 0, start, end - start), {1, end - start});
    ec = ops::clamp_min(ec, Scalar(1e-11));
    Tensor out = ops::div(yc, ec);
    if (was_2d) out = ops::squeeze(out, 0);
    return out;
}

Tensor stft_backward_kernel(const Tensor& grad_output, const Tensor& self, int64_t n_fft,
                            std::optional<int64_t> hop_length,
                            std::optional<int64_t> win_length,
                            const std::optional<Tensor>& window, bool center,
                            const std::string& pad_mode, bool normalized, bool onesided) {
    auto host = [&] {
        return cpu_fallback::Kernel<"stft_backward", sig::stft_backward>::call(
            grad_output, self, n_fft, hop_length, win_length, window, center, pad_mode,
            normalized, onesided);
    };
    if (!real_input(self) || grad_output.dtype() != DType::ComplexFloat) return host();
    if (!grad_output.device().is_privateuse1() || !grad_output.is_contiguous() ||
        !onesided) {
        return host();
    }
    if (center && pad_mode != "constant" && pad_mode != "reflect") return host();
    const int64_t ndim = self.dim();
    if (ndim != 1 && ndim != 2) return host();
    const int64_t hop = hop_length.value_or(n_fft >> 2);
    const int64_t win = win_length.value_or(n_fft);
    if (hop <= 0 || hop > win || win <= 0 || win > n_fft || n_fft < 2) return host();
    if (n_fft % 2 != 0) return host();
    const int64_t n_freq = n_fft / 2 + 1;
    const int64_t gdim = grad_output.dim();
    if (gdim != 2 && gdim != 3) return host();
    const bool was_1d = gdim == 2;
    const int64_t frames = grad_output.size(gdim - 1);
    if (grad_output.size(gdim - 2) != n_freq || frames < 1) return host();
    const int64_t batch = was_1d ? 1 : grad_output.size(0);
    if (!was_1d && batch != self.size(0)) return host();
    const int64_t orig_len = self.size(ndim - 1);
    const int64_t pad = center ? n_fft / 2 : 0;
    const int64_t padded_len = orig_len + 2 * pad;
    const int64_t full_len = n_fft + hop * (frames - 1);
    if (full_len != padded_len || padded_len > kFftMaxLength) return host();
    if (pad_mode == "reflect" && (orig_len < 2 || pad >= orig_len)) return host();
    if (window.has_value() && window->defined() &&
        (window->dim() != 1 || window->size(0) != win || window->dtype() != DType::Float32)) {
        return host();
    }
    Tensor selfc = self.contiguous();

    Tensor permuted =
        was_1d ? ops::transpose(grad_output, 0, 1) : ops::transpose(grad_output, 1, 2);
    Tensor cols = ops::reshape(permuted, {batch * frames, n_freq}).contiguous();
    auto parts = split_complex(cols);
    Tensor re = resize_dim(parts.first.contiguous(), 1, n_fft);
    Tensor im = resize_dim(parts.second.contiguous(), 1, n_fft);
    auto spectrum = c2c_dim(re, im, 1, n_fft, /*inverse=*/true);
    const double forward_scale =
        normalized ? 1.0 / std::sqrt(static_cast<double>(n_fft)) : 1.0;
    apply_scale(spectrum.first, spectrum.second, forward_scale);
    Tensor frame3 = ops::reshape(spectrum.first, {batch, frames, n_fft});

    Tensor wf = window_full(selfc, window, win, n_fft);
    Tensor windowed = ops::mul(frame3, wf);
    Tensor folded = fold_frames(windowed, batch, padded_len, n_fft, hop);

    if (!center) {
        return was_1d ? ops::squeeze(folded, 0) : folded;
    }
    if (pad_mode == "constant") {
        Tensor grad = was_1d ? ops::squeeze(folded, 0) : folded;
        return ops::constant_pad_nd_backward(grad, {pad, pad});
    }
    Tensor grad = was_1d ? ops::squeeze(folded, 0) : folded;
    return ops::reflection_pad1d_backward(grad, selfc, {pad, pad});
}

// -- complex component views & conjugation ----------------------------------

Tensor real_kernel(const Tensor& self) {
    if (!isComplexType(self.dtype())) {
        return self.as_strided(self.sizes().vec(), self.strides(), self.storage_offset());
    }
    return split_complex(self).first;
}

Tensor imag_kernel(const Tensor& self) {
    TP_CHECK(isComplexType(self.dtype()), "imag is only supported for complex tensors");
    return split_complex(self).second;
}

Tensor complex_kernel(const Tensor& real, const Tensor& imag) {
    TP_CHECK(!isComplexType(real.dtype()) && !isComplexType(imag.dtype()),
             "complex expects real float tensors");
    TP_CHECK(real.dtype() == imag.dtype(),
             "complex expects real and imag tensors to have the same dtype");
    return join_complex(real, imag);
}

Tensor conj_physical_kernel(const Tensor& self) {
    if (!isComplexType(self.dtype())) return self.clone();
    auto parts = split_complex(self);
    return join_complex(parts.first, ops::neg(parts.second));
}

Tensor& conj_physical__kernel(Tensor& self) {
    if (isComplexType(self.dtype())) {
        Tensor pairs = ops::view_as_real(self);
        Tensor im = ops::squeeze(ops::narrow(pairs, -1, 1, 1), -1);
        im.neg_();
    }
    return self;
}

Tensor conj_kernel(const Tensor& self) {
    if (!isComplexType(self.dtype())) {
        return self.as_strided(self.sizes().vec(), self.strides(), self.storage_offset());
    }
    return conj_physical_kernel(self);
}

Tensor adjoint_kernel(const Tensor& self) {
    Tensor t = self.dim() <= 1 ? self : self.transpose(-2, -1);
    return conj_kernel(t);
}

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUSpectralKernels) {
    m.impl("real", static_cast<sig::real*>(&real_kernel));
    m.impl("imag", static_cast<sig::imag*>(&imag_kernel));
    m.impl("complex", static_cast<sig::complex*>(&complex_kernel));
    m.impl("conj", static_cast<sig::conj*>(&conj_kernel));
    m.impl("conj_physical", static_cast<sig::conj_physical*>(&conj_physical_kernel));
    m.impl("conj_physical_", static_cast<sig::conj_physical_*>(&conj_physical__kernel));
    m.impl("adjoint", static_cast<sig::adjoint*>(&adjoint_kernel));
    m.impl("fft_rfft", static_cast<sig::fft_rfft*>(&fft_rfft_kernel));
    m.impl("fft_fft", static_cast<sig::fft_fft*>(&fft_fft_kernel));
    m.impl("fft_ifft", static_cast<sig::fft_ifft*>(&fft_ifft_kernel));
    m.impl("fft_irfft", static_cast<sig::fft_irfft*>(&fft_irfft_kernel));
    m.impl("fft_fft2", static_cast<sig::fft_fft2*>(&fft_fft2_kernel));
    m.impl("fft_ifft2", static_cast<sig::fft_ifft2*>(&fft_ifft2_kernel));
    m.impl("fft_rfft2", static_cast<sig::fft_rfft2*>(&fft_rfft2_kernel));
    m.impl("fft_irfft2", static_cast<sig::fft_irfft2*>(&fft_irfft2_kernel));
    m.impl("fft_fft_backward", static_cast<sig::fft_fft_backward*>(&fft_fft_backward_kernel));
    m.impl("fft_ifft_backward", static_cast<sig::fft_ifft_backward*>(&fft_ifft_backward_kernel));
    m.impl("fft_rfft_backward", static_cast<sig::fft_rfft_backward*>(&fft_rfft_backward_kernel));
    m.impl("fft_irfft_backward", static_cast<sig::fft_irfft_backward*>(&fft_irfft_backward_kernel));
    m.impl("fft_fft2_backward", static_cast<sig::fft_fft2_backward*>(&fft_fft2_backward_kernel));
    m.impl("fft_ifft2_backward", static_cast<sig::fft_ifft2_backward*>(&fft_ifft2_backward_kernel));
    m.impl("fft_rfft2_backward", static_cast<sig::fft_rfft2_backward*>(&fft_rfft2_backward_kernel));
    m.impl("fft_irfft2_backward", static_cast<sig::fft_irfft2_backward*>(&fft_irfft2_backward_kernel));
    m.impl("stft", static_cast<sig::stft*>(&stft_kernel));
    m.impl("istft", static_cast<sig::istft*>(&istft_kernel));
    m.impl("stft_backward", static_cast<sig::stft_backward*>(&stft_backward_kernel));
}

}  // namespace npu
}  // namespace tensorplay