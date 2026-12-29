// Random operators through the Ascend operator library:
// rand, randn, randint, randint_like, randperm, multinomial, bernoulli,
// bernoulli.p, bernoulli_, normal_, uniform_, random_, exponential_, cauchy_,
// geometric_, log_normal_, the dropout family and its backward passes.

#include <cmath>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "AscendOpApi.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "Utils.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;

// The position one launch reads in the random stream.  The seed comes from the
// active generator and the offset is drawn from the same state, so successive
// launches see different positions of a seeded stream and a reseed re-anchors
// every later draw.
struct StreamPosition {
    uint64_t seed;
    uint64_t offset;
};

StreamPosition stream_position(const ::std::optional<Generator>& generator) {
    Generator gen = generator.value_or(default_generator());
    return {static_cast<uint64_t>(gen.current_seed()), gen.random64()};
}

// -- rand (uniform [0, 1)) ---------------------------------------------------

const OpApi& rand_api() {
    static const OpApi api("aclnnInplaceUniform");
    return api;
}

Tensor rand_kernel(const std::vector<int64_t>& size, ::std::optional<DType> dtype,
                   ::std::optional<Device> device) {
    if (!device.has_value() || !device->is_privateuse1() ||
        !is_native_float(dtype.value_or(DType::Float32)) || !rand_api().valid()) {
        return cpu_fallback::Kernel<"rand", sig::rand>::call(size, dtype, device);
    }
    const int index = index_of(*device);
    const DType dt = dtype.value_or(DType::Float32);
    Tensor out = empty_on(size, dt, index);
    if (out.numel() == 0) return out;
    Tensor flat = out.dim() > kMaxAclDims
                      ? Tensor(out.impl()->storage(), {out.numel()}, {1}, dt,
                               out.impl()->storage_offset())
                      : out;
    AclArgs args;
    const AclTensorRef outr = args.tensor(flat);
    // aclnnInplaceUniform: (selfRef, from, to, seed, offset) — in-place, no separate output.
    const StreamPosition rng = stream_position(::std::nullopt);
    rand_api().run(index, outr, 0.0, 1.0, rng.seed, rng.offset);
    return out;
}

// -- randn (normal(0, 1)) ----------------------------------------------------

const OpApi& randn_api() {
    static const OpApi api("aclnnInplaceNormal");
    return api;
}

Tensor randn_kernel(const std::vector<int64_t>& size, ::std::optional<DType> dtype,
                    ::std::optional<Device> device) {
    if (!device.has_value() || !device->is_privateuse1() ||
        !is_native_float(dtype.value_or(DType::Float32)) || !randn_api().valid()) {
        return cpu_fallback::Kernel<"randn", sig::randn>::call(size, dtype, device);
    }
    const int index = index_of(*device);
    const DType dt = dtype.value_or(DType::Float32);
    Tensor out = empty_on(size, dt, index);
    if (out.numel() == 0) return out;
    Tensor flat = out.dim() > kMaxAclDims
                      ? Tensor(out.impl()->storage(), {out.numel()}, {1}, dt,
                               out.impl()->storage_offset())
                      : out;
    AclArgs args;
    const AclTensorRef outr = args.tensor(flat);
    // aclnnInplaceNormal: (selfRef, mean, std, seed, offset) — in-place.
    const StreamPosition rng = stream_position(::std::nullopt);
    randn_api().run(index, outr, 0.0f, 1.0f, rng.seed, rng.offset);
    return out;
}

// -- rand_like / randn_like --------------------------------------------------

// A fresh draw with the shape of ``self`` and the requested element type and
// device; the draw itself is the plain uniform or normal kernel.
Tensor rand_like_kernel(const Tensor& self, DType dtype, ::std::optional<Device> device) {
    const DType dt = dtype == DType::Undefined ? self.dtype() : dtype;
    const ::std::optional<Device> dev =
        device.has_value() ? device : ::std::optional<Device>(self.device());
    return rand_kernel(self.sizes().vec(), dt, dev);
}

Tensor randn_like_kernel(const Tensor& self, DType dtype, ::std::optional<Device> device) {
    const DType dt = dtype == DType::Undefined ? self.dtype() : dtype;
    const ::std::optional<Device> dev =
        device.has_value() ? device : ::std::optional<Device>(self.device());
    return randn_kernel(self.sizes().vec(), dt, dev);
}

// -- randint (uniform int [low, high)) ---------------------------------------

const OpApi& randint_api() {
    static const OpApi api("aclnnInplaceRandom");
    return api;
}

Tensor randint_kernel(int64_t low, int64_t high, const std::vector<int64_t>& size,
                      DType dtype, ::std::optional<Device> device) {
    const DType dt = dtype == DType::Undefined ? DType::Int64 : dtype;
    aclDataType acl_dt = ACL_DT_UNDEFINED;
    const bool supported =
        acl_dtype_of(dt, &acl_dt) && dt != DType::Float8_e5m2 && dt != DType::Float8_e4m3fn;
    if (!device.has_value() || !device->is_privateuse1() || !supported || low >= high ||
        !randint_api().valid()) {
        return cpu_fallback::Kernel<"randint", sig::randint>::call(low, high, size, dtype, device);
    }
    const int index = index_of(*device);
    Tensor out = empty_on(size, dt, index);
    if (out.numel() == 0) return out;
    Tensor flat = out.dim() > kMaxAclDims
                      ? Tensor(out.impl()->storage(), {out.numel()}, {1}, dt,
                               out.impl()->storage_offset())
                      : out;
    AclArgs args;
    const AclTensorRef outr = args.tensor(flat);
    // aclnnInplaceRandom: (selfRef, from, to, seed, offset) — in-place.
    const StreamPosition rng = stream_position(::std::nullopt);
    randint_api().run(index, outr, low, high, rng.seed, rng.offset);
    return out;
}

// The like-form draws over the reference tensor's geometry and takes its
// dtype and device unless the caller overrides them.
Tensor randint_like_kernel(const Tensor& self, int64_t low, int64_t high, DType dtype,
                           ::std::optional<Device> device) {
    const DType dt = dtype == DType::Undefined ? self.dtype() : dtype;
    const ::std::optional<Device> dev =
        device.has_value() ? device : ::std::optional<Device>(self.device());
    return randint_kernel(low, high, self.sizes().vec(), dt, dev);
}

// -- randperm ----------------------------------------------------------------

const OpApi& randperm_api() {
    static const OpApi api("aclnnRandperm");
    return api;
}

// A permutation of the indices below ``n``.  The random stream is seeded by
// the fixed pair the other random operators use, so a run is reproducible.
Tensor randperm_kernel(int64_t n, DType dtype, ::std::optional<Device> device) {
    if (!device.has_value() || !device->is_privateuse1() || dtype != DType::Int64 || n < 0 ||
        !randperm_api().valid()) {
        return cpu_fallback::Kernel<"randperm", sig::randperm>::call(n, dtype, device);
    }
    const int index = index_of(*device);
    Tensor out = empty_on({n}, DType::Int64, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef outr = args.tensor(out);
    // aclnnRandperm: (n, seed, offset, out).
    const StreamPosition rng = stream_position(::std::nullopt);
    randperm_api().run(index, n, rng.seed, rng.offset, outr);
    return out;
}

// -- multinomial -------------------------------------------------------------

const OpApi& multinomial_api() {
    static const OpApi api("aclnnMultinomial");
    return api;
}

// One sample per row of weights: a one-dimensional operand is one row, and
// the result carries the indices the draw landed on, so it is integral.
Tensor multinomial_kernel(const Tensor& self, int64_t num_samples, bool replacement,
                          ::std::optional<Generator> generator) {
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        (self.dim() != 1 && self.dim() != 2) || has_negative_stride(self) ||
        num_samples < 0 || !multinomial_api().valid()) {
        return cpu_fallback::Kernel<"multinomial", sig::multinomial>::call(
            self, num_samples, replacement, generator);
    }
    const int index = index_of(self.device());
    std::vector<int64_t> shape;
    if (self.dim() == 2) shape.push_back(self.sizes()[0]);
    shape.push_back(num_samples);
    Tensor out = empty_on(shape, DType::Int64, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef selfr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    // aclnnMultinomial: (self, numsamples, replacement, seed, offset, out).
    const StreamPosition rng = stream_position(generator);
    multinomial_api().run(index, selfr, num_samples, replacement, rng.seed, rng.offset, outr);
    return out;
}

// -- bernoulli ---------------------------------------------------------------

const OpApi& bernoulli_api() {
    static const OpApi api("aclnnBernoulli");
    return api;
}

const OpApi& bernoulli_tensor_api() {
    static const OpApi api("aclnnBernoulliTensor");
    return api;
}

const OpApi& bernoulli_inplace_api() {
    static const OpApi api("aclnnInplaceBernoulli");
    return api;
}

const OpApi& bernoulli_tensor_inplace_api() {
    static const OpApi api("aclnnInplaceBernoulliTensor");
    return api;
}

// The plain form draws each element with the probability that element holds,
// so the operand fills both the shape and the probability role.
Tensor bernoulli_kernel(const Tensor& self, ::std::optional<Generator> generator) {
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        !bernoulli_tensor_api().valid()) {
        return cpu_fallback::Kernel<"bernoulli", sig::bernoulli>::call(self, generator);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    Tensor out = empty_on(self.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef probs = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    // aclnnBernoulliTensor: (self, prob, seed, offset, out).
    const StreamPosition rng = stream_position(generator);
    bernoulli_tensor_api().run(index, sr, probs, rng.seed, rng.offset, outr);
    return out;
}

// -- bernoulli(p) -----------------------------------------------------------

Tensor bernoulli_p_kernel(const Tensor& self, double p, ::std::optional<Generator> generator) {
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        !bernoulli_api().valid()) {
        return cpu_fallback::Kernel<"bernoulli__p", sig::bernoulli__p>::call(self, p, generator);
    }
    const int index = index_of(self.device());
    const DType dtype = self.dtype();
    Tensor out = empty_on(self.sizes().vec(), dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef outr = args.tensor(out);
    const StreamPosition rng = stream_position(generator);
    bernoulli_api().run(index, sr, args.scalar(p, dtype), rng.seed, rng.offset, outr);
    return out;
}

// -- bernoulli_ --------------------------------------------------------------

// In-place drawing from one probability for every element.
Tensor& bernoulli_float_kernel(Tensor& self, double p, ::std::optional<Generator> generator) {
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        !bernoulli_inplace_api().valid()) {
        return cpu_fallback::Kernel<"bernoulli_.float", sig::bernoulli___float>::call(self, p,
                                                                                        generator);
    }
    const int index = index_of(self.device());
    if (self.numel() == 0) return self;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    // aclnnInplaceBernoulli: (selfRef, prob, seed, offset).
    const StreamPosition rng = stream_position(generator);
    bernoulli_inplace_api().run(index, sr, args.scalar(p, self.dtype()), rng.seed, rng.offset);
    return self;
}

// In-place drawing from a probability per element, which the second operand
// supplies; the destination itself only carries the shape.
Tensor& bernoulli_tensor_inplace_kernel(Tensor& self, const Tensor& p,
                                        ::std::optional<Generator> generator) {
    if (!self.device().is_privateuse1() || !p.device().is_privateuse1() ||
        !is_native_float(self.dtype()) || !bernoulli_tensor_inplace_api().valid()) {
        return cpu_fallback::Kernel<"bernoulli_.Tensor", sig::bernoulli___Tensor>::call(
            self, p, generator);
    }
    const int index = index_of(self.device());
    if (self.numel() == 0) return self;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const AclTensorRef pr = args.tensor(p);
    // aclnnInplaceBernoulliTensor: (selfRef, prob, seed, offset).
    const StreamPosition rng = stream_position(generator);
    bernoulli_tensor_inplace_api().run(index, sr, pr, rng.seed, rng.offset);
    return self;
}

// -- normal_ (in-place) -----------------------------------------------------

Tensor& normal___kernel(Tensor& self, double mean, double std,
                        ::std::optional<Generator> generator) {
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        !randn_api().valid()) {
        return cpu_fallback::Kernel<"normal_", sig::normal_>::call(self, mean, std, generator);
    }
    const int index = index_of(self.device());
    if (self.numel() == 0) return self;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    // aclnnInplaceNormal: (selfRef, mean, std, seed, offset) — in-place.
    const StreamPosition rng = stream_position(generator);
    randn_api().run(index, sr, static_cast<float>(mean), static_cast<float>(std), rng.seed,
                    rng.offset);
    return self;
}

// -- uniform_ (in-place) -----------------------------------------------------

Tensor& uniform___kernel(Tensor& self, double from, double to,
                         ::std::optional<Generator> generator) {
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        !rand_api().valid()) {
        return cpu_fallback::Kernel<"uniform_", sig::uniform_>::call(self, from, to, generator);
    }
    const int index = index_of(self.device());
    if (self.numel() == 0) return self;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    // aclnnInplaceUniform: (selfRef, from, to, seed, offset) — in-place.
    const StreamPosition rng = stream_position(generator);
    rand_api().run(index, sr, from, to, rng.seed, rng.offset);
    return self;
}

// -- random_ (in-place, uniform [0,1)) --------------------------------------

Tensor& random___kernel(Tensor& self, ::std::optional<Generator> generator) {
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        !rand_api().valid()) {
        return cpu_fallback::Kernel<"random_", sig::random_>::call(self, generator);
    }
    const int index = index_of(self.device());
    if (self.numel() == 0) return self;
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const StreamPosition rng = stream_position(generator);
    rand_api().run(index, sr, 0.0, 1.0, rng.seed, rng.offset);
    return self;
}

// -- exponential_ ------------------------------------------------------------

// A uniform draw mapped through the inverse distribution function: the
// logarithm of one minus the draw, scaled by the rate.  The narrow types can
// round a draw to exactly one, which would make the complement zero and the
// logarithm unbounded; such lanes are held at the value just below one, which
// is what half an element of precision buys in each width.
Tensor& exponential_kernel(Tensor& self, double lambd, ::std::optional<Generator> generator) {
    if (!(lambd > 0.0)) {
        TP_THROW(RuntimeError, "exponential_ expects lambda > 0.0, but found lambda=", lambd);
    }
    if (self.numel() == 0) return self;
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) || !rand_api().valid()) {
        return cpu_fallback::Kernel<"exponential_", sig::exponential_>::call(self, lambd, generator);
    }
    if (std::isinf(lambd)) {
        self.zero_();
        return self;
    }
    uniform___kernel(self, 0.0, 1.0, generator);
    self.neg_();
    self.add_(Scalar(1.0));
    // The step is half the spacing at one, so the held value is the largest
    // the type can hold below one.
    const double below_one = self.dtype() == DType::Float16   ? 1.0 - 0x1p-11
                             : self.dtype() == DType::BFloat16 ? 1.0 - 0x1p-8
                                                               : 1.0 - 0x1p-24;
    self.clamp_max_(Scalar(below_one));
    self.log_();
    self.mul_(Scalar(-1.0 / lambd));
    return self;
}

// -- cauchy_ ----------------------------------------------------------------

// A uniform draw mapped through the inverse distribution function.  The
// tangent is unbounded as the draw reaches either end of the unit interval, so
// the draw is held one step inside it, at the spacing the element type has
// just below one.
Tensor& cauchy_kernel(Tensor& self, double median, double sigma,
                      ::std::optional<Generator> generator) {
    if (!(sigma > 0.0)) {
        TP_THROW(RuntimeError, "cauchy_ expects sigma > 0.0, but found sigma=", sigma);
    }
    if (self.numel() == 0) return self;
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        !rand_api().valid()) {
        return cpu_fallback::Kernel<"cauchy_", sig::cauchy_>::call(self, median, sigma, generator);
    }
    const double inside = self.dtype() == DType::Float16   ? 0x1p-11
                          : self.dtype() == DType::BFloat16 ? 0x1p-8
                                                            : 0x1p-24;
    uniform___kernel(self, 0.0, 1.0, generator);
    self.clamp_min_(Scalar(inside));
    self.clamp_max_(Scalar(1.0 - inside));
    self.sub_(Scalar(0.5));
    self.mul_(Scalar(3.14159265358979323846));
    self.tan_();
    self.mul_(Scalar(sigma));
    self.add_(Scalar(median));
    return self;
}

// -- geometric_ -------------------------------------------------------------

// The trial count up to the first success, from the inverse distribution
// function: the ceiling of the log draw over the log of the failure
// probability.  A draw of zero would make the logarithm unbounded, so it is
// held at the smallest positive value this width can hold.
Tensor& geometric_kernel(Tensor& self, double p, ::std::optional<Generator> generator) {
    if (!(0.0 < p && p < 1.0)) {
        TP_THROW(RuntimeError, "geometric_ expects p to be in (0, 1), but got p=", p);
    }
    if (self.numel() == 0) return self;
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        !rand_api().valid()) {
        return cpu_fallback::Kernel<"geometric_", sig::geometric_>::call(self, p, generator);
    }
    const double smallest = self.dtype() == DType::Float16 ? 0x1p-24 : 0x1p-126;
    uniform___kernel(self, 0.0, 1.0, generator);
    self.clamp_min_(Scalar(smallest));
    self.log_();
    self.mul_(Scalar(1.0 / std::log1p(-p)));
    self.ceil_();
    return self;
}

// -- log_normal_ ------------------------------------------------------------

// The exponential of a normal draw, so the parameters describe the underlying
// normal and the element type only carries the result.
Tensor& log_normal_kernel(Tensor& self, double mean, double std,
                          ::std::optional<Generator> generator) {
    if (!(std > 0.0)) {
        TP_THROW(RuntimeError, "log_normal_ expects std > 0.0, but found std=", std);
    }
    if (self.numel() == 0) return self;
    if (!self.device().is_privateuse1() || !is_native_float(self.dtype()) ||
        !randn_api().valid()) {
        return cpu_fallback::Kernel<"log_normal_", sig::log_normal_>::call(self, mean, std,
                                                                          generator);
    }
    const int index = index_of(self.device());
    AclArgs args;
    const AclTensorRef sr = args.tensor(self);
    const StreamPosition rng = stream_position(generator);
    randn_api().run(index, sr, static_cast<float>(mean), static_cast<float>(std), rng.seed,
                    rng.offset);
    self.exp_();
    return self;
}

// -- dropout -----------------------------------------------------------------

// The mask keeps the lanes whose draw reaches the drop probability and the
// kept lanes are rescaled so the expectation is unchanged.  A byte mask is
// read through the element type of the gradient in the adjoint.
std::tuple<Tensor, Tensor> native_dropout_kernel(const Tensor& input, double p,
                                                 ::std::optional<bool> train) {
    if (input.numel() == 0) {
        return {input, Tensor::empty_like(input)};
    }
    if (p < 0.0 || p > 1.0) {
        TP_THROW(ValueError, "native_dropout: p must be in [0, 1]");
    }
    auto host = [&] {
        return cpu_fallback::Kernel<"native_dropout", sig::native_dropout>::call(input, p, train);
    };
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) ||
        !rand_api().valid()) {
        return host();
    }
    const int index = index_of(input.device());
    // Not training keeps every lane, and a drop probability of one drops all
    // of them; neither branch needs a draw, only the mask value.
    if (train.has_value() && !train.value()) {
        return {input.clone(), Tensor::ones_like(input, DType::Bool)};
    }
    if (p == 1.0) {
        return {Tensor::zeros_like(input), Tensor::zeros_like(input, DType::Bool)};
    }
    Tensor draw = empty_on(input.sizes().vec(), input.dtype(), index);
    uniform___kernel(draw, 0.0, 1.0, std::nullopt);
    const Tensor mask = draw.ge(Scalar(p));
    const Tensor out = Tensor::where(mask, input.mul(Scalar(1.0 / (1.0 - p))), Scalar(0.0));
    if (!mask.device().is_privateuse1() || !out.device().is_privateuse1()) return host();
    return {out, mask};
}

// -- feature dropout --------------------------------------------------------

// One draw per sample and channel: the probability tensor carries a single
// spatial entry per map, so the drawn mask broadcasts over the whole map and
// an entire feature map is either kept or dropped together.
std::tuple<Tensor, Tensor> native_feature_dropout_kernel(const Tensor& input, double p) {
    auto host = [&] {
        return cpu_fallback::Kernel<"native_feature_dropout",
                                    sig::native_feature_dropout>::call(input, p);
    };
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) ||
        input.dim() < 2 || p < 0.0 || p >= 1.0 || !bernoulli_tensor_api().valid()) {
        return host();
    }
    const int index = index_of(input.device());
    const DType dtype = input.dtype();
    std::vector<int64_t> mask_shape = input.sizes().vec();
    for (size_t dim = 2; dim < mask_shape.size(); ++dim) mask_shape[dim] = 1;
    const Tensor probs = Tensor::full(mask_shape, 1.0 - p, DType::Float32,
                                      Device(DeviceType::PrivateUse1, index));
    const Tensor mask = bernoulli_kernel(probs, std::nullopt);
    if (!mask.device().is_privateuse1()) return host();
    const Tensor out = input.mul(mask.to(dtype)).div(1.0 - p);
    if (!out.device().is_privateuse1()) return host();
    return {out, mask};
}

// Multiplying by the kept mask and the same rescale is what the backward pass
// of a drop layer does; that product is linear in the incoming gradient.
Tensor native_dropout_backward_kernel(const Tensor& grad_output, const Tensor& mask,
                                      double scale) {
    auto host = [&] {
        return cpu_fallback::Kernel<"native_dropout_backward", sig::native_dropout_backward>::call(
            grad_output, mask, scale);
    };
    if (!grad_output.device().is_privateuse1() || !is_native_float(grad_output.dtype()) ||
        !mask.device().is_privateuse1()) {
        return host();
    }
    const Tensor scaled = grad_output.mul(Scalar(scale));
    const Tensor out = mask.dtype() == DType::Bool
                           ? Tensor::where(mask, scaled, Scalar(0.0))
                           : scaled.mul(cast_on_device(mask, grad_output.dtype()));
    return out.device().is_privateuse1() ? out : host();
}

// The second derivative of the dropout scaling: the map is linear in its
// incoming gradient, so the same mask-and-scale factor applies and the
// intermediate gradient contributes no term of its own.
Tensor native_dropout_double_backward_kernel(const Tensor& ggI, const Tensor& grad,
                                             const Tensor& mask, double scale) {
    (void)grad;
    auto host = [&] {
        return cpu_fallback::Kernel<"native_dropout_double_backward",
                                    sig::native_dropout_double_backward>::call(ggI, grad, mask,
                                                                               scale);
    };
    if (!ggI.device().is_privateuse1() || !is_native_float(ggI.dtype()) ||
        !mask.device().is_privateuse1()) {
        return host();
    }
    const Tensor out = native_dropout_backward_kernel(ggI, mask, scale);
    return out.device().is_privateuse1() ? out : host();
}

// -- alpha dropout ----------------------------------------------------------
//
// The kept lanes are pulled towards the negative saturation value, so the
// value and its gradient are both affine maps of the same drawn mask.

constexpr double kAlphaDropoutAlpha = 1.7580993408473766;

double alpha_dropout_scale(double p) {
    return 1.0 /
           std::sqrt((kAlphaDropoutAlpha * kAlphaDropoutAlpha * p + 1.0) * (1.0 - p));
}

std::tuple<Tensor, Tensor> native_alpha_dropout_kernel(const Tensor& input, double p) {
    auto host = [&] {
        return cpu_fallback::Kernel<"native_alpha_dropout",
                                    sig::native_alpha_dropout>::call(input, p);
    };
    if (!input.device().is_privateuse1() || !is_native_float(input.dtype()) ||
        p < 0.0 || p >= 1.0 || !bernoulli_tensor_api().valid()) {
        return host();
    }
    const int index = index_of(input.device());
    const Tensor probs = Tensor::full(input.sizes().vec(), 1.0 - p, DType::Float32,
                                      Device(DeviceType::PrivateUse1, index));
    const Tensor mask = bernoulli_kernel(probs, std::nullopt);
    if (!mask.device().is_privateuse1()) return host();
    const double a = alpha_dropout_scale(p);
    const Tensor out = mask.mul(input.mul(a).add(kAlphaDropoutAlpha * a))
                           .add(kAlphaDropoutAlpha * a * (p - 1.0));
    if (!out.device().is_privateuse1()) return host();
    return {out, mask};
}

Tensor alpha_dropout_backward_kernel(const Tensor& grad, const Tensor& mask, double p) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_alpha_dropout_backward",
                                    sig::_alpha_dropout_backward>::call(grad, mask, p);
    };
    if (!grad.device().is_privateuse1() || !is_native_float(grad.dtype()) ||
        !mask.device().is_privateuse1()) {
        return host();
    }
    const Tensor out =
        grad.mul(cast_on_device(mask, grad.dtype())).mul(Scalar(alpha_dropout_scale(p)));
    return out.device().is_privateuse1() ? out : host();
}

Tensor feature_dropout_backward_kernel(const Tensor& grad, const Tensor& mask, double p) {
    auto host = [&] {
        return cpu_fallback::Kernel<"_feature_dropout_backward",
                                    sig::_feature_dropout_backward>::call(grad, mask, p);
    };
    if (!grad.device().is_privateuse1() || !is_native_float(grad.dtype()) ||
        !mask.device().is_privateuse1()) {
        return host();
    }
    const Tensor out = grad.mul(cast_on_device(mask, grad.dtype())).div(1.0 - p);
    return out.device().is_privateuse1() ? out : host();
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPURandomKernels) {
    m.impl("rand", static_cast<sig::rand*>(&rand_kernel));
    m.impl("randn", static_cast<sig::randn*>(&randn_kernel));
    m.impl("rand_like", static_cast<sig::rand_like*>(&rand_like_kernel));
    m.impl("randn_like", static_cast<sig::randn_like*>(&randn_like_kernel));
    m.impl("randint", static_cast<sig::randint*>(&randint_kernel));
    m.impl("randperm", static_cast<sig::randperm*>(&randperm_kernel));
    m.impl("multinomial", static_cast<sig::multinomial*>(&multinomial_kernel));
    m.impl("bernoulli", static_cast<sig::bernoulli*>(&bernoulli_kernel));
    m.impl("bernoulli.p", static_cast<sig::bernoulli__p*>(&bernoulli_p_kernel));
    m.impl("bernoulli_.float", static_cast<sig::bernoulli___float*>(&bernoulli_float_kernel));
    m.impl("bernoulli_.Tensor",
           static_cast<sig::bernoulli___Tensor*>(&bernoulli_tensor_inplace_kernel));
    m.impl("normal_", static_cast<sig::normal_*>(&normal___kernel));
    m.impl("uniform_", static_cast<sig::uniform_*>(&uniform___kernel));
    m.impl("random_", static_cast<sig::random_*>(&random___kernel));
    m.impl("exponential_", static_cast<sig::exponential_*>(&exponential_kernel));
    m.impl("cauchy_", static_cast<sig::cauchy_*>(&cauchy_kernel));
    m.impl("geometric_", static_cast<sig::geometric_*>(&geometric_kernel));
    m.impl("log_normal_", static_cast<sig::log_normal_*>(&log_normal_kernel));
    m.impl("native_dropout", static_cast<sig::native_dropout*>(&native_dropout_kernel));
    m.impl("native_feature_dropout",
           static_cast<sig::native_feature_dropout*>(&native_feature_dropout_kernel));
    m.impl("native_dropout_backward",
           static_cast<sig::native_dropout_backward*>(&native_dropout_backward_kernel));
    m.impl("native_dropout_double_backward",
           static_cast<sig::native_dropout_double_backward*>(
               &native_dropout_double_backward_kernel));
    m.impl("randint_like", static_cast<sig::randint_like*>(&randint_like_kernel));
    m.impl("native_alpha_dropout",
           static_cast<sig::native_alpha_dropout*>(&native_alpha_dropout_kernel));
    m.impl("_alpha_dropout_backward",
           static_cast<sig::_alpha_dropout_backward*>(&alpha_dropout_backward_kernel));
    m.impl("_feature_dropout_backward",
           static_cast<sig::_feature_dropout_backward*>(&feature_dropout_backward_kernel));
}

} // namespace npu
} // namespace tensorplay
