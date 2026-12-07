// Random operators through the Ascend operator library:
// rand, randn, randint, randperm, multinomial, bernoulli, bernoulli.p,
// bernoulli_, normal_, uniform_, random_.

#include <optional>
#include <string>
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

// Default seed for NPU random operators.
constexpr int64_t kDefaultSeed = 67280421310721ULL;
constexpr int64_t kDefaultOffset = 0;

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
    AclArgs args;
    const AclTensorRef outr = args.tensor(out);
    // aclnnInplaceUniform: (selfRef, from, to, seed, offset) — in-place, no separate output.
    rand_api().run(index, outr, 0.0, 1.0, kDefaultSeed, kDefaultOffset);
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
    AclArgs args;
    const AclTensorRef outr = args.tensor(out);
    // aclnnInplaceNormal: (selfRef, mean, std, seed, offset) — in-place.
    randn_api().run(index, outr, 0.0f, 1.0f, kDefaultSeed, kDefaultOffset);
    return out;
}

// -- randint (uniform int [low, high)) ---------------------------------------

const OpApi& randint_api() {
    static const OpApi api("aclnnInplaceRandom");
    return api;
}

Tensor randint_kernel(int64_t low, int64_t high, const std::vector<int64_t>& size,
                      DType dtype, ::std::optional<Device> device) {
    if (!device.has_value() || !device->is_privateuse1() ||
        !is_native_float(dtype) || !randint_api().valid()) {
        return cpu_fallback::Kernel<"randint", sig::randint>::call(low, high, size, dtype, device);
    }
    const int index = index_of(*device);
    Tensor out = empty_on(size, dtype, index);
    if (out.numel() == 0) return out;
    AclArgs args;
    const AclTensorRef outr = args.tensor(out);
    // aclnnInplaceRandom: (selfRef, from, to, seed, offset) — in-place.
    randint_api().run(index, outr, low, high, kDefaultSeed, kDefaultOffset);
    return out;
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
    randperm_api().run(index, n, kDefaultSeed, kDefaultOffset, outr);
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
    multinomial_api().run(index, selfr, num_samples, replacement, kDefaultSeed, kDefaultOffset,
                          outr);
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
    bernoulli_tensor_api().run(index, sr, probs, kDefaultSeed, kDefaultOffset, outr);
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
    bernoulli_api().run(index, sr, args.scalar(p, dtype), kDefaultSeed, kDefaultOffset, outr);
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
    bernoulli_inplace_api().run(index, sr, args.scalar(p, self.dtype()), kDefaultSeed,
                                kDefaultOffset);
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
    bernoulli_tensor_inplace_api().run(index, sr, pr, kDefaultSeed, kDefaultOffset);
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
    randn_api().run(index, sr, static_cast<float>(mean), static_cast<float>(std),
                    kDefaultSeed, kDefaultOffset);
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
    rand_api().run(index, sr, from, to, kDefaultSeed, kDefaultOffset);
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
    rand_api().run(index, sr, 0.0, 1.0, kDefaultSeed, kDefaultOffset);
    return self;
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPURandomKernels) {
    m.impl("rand", static_cast<sig::rand*>(&rand_kernel));
    m.impl("randn", static_cast<sig::randn*>(&randn_kernel));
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
}

} // namespace npu
} // namespace tensorplay
