// The foreach operators: one call applies the same elementwise step to
// every tensor of a list.  Each entry is dispatched like the plain operator,
// so the device body of the step runs per tensor without a host round trip.

#include <string>
#include <vector>

#include "Dispatcher.h"
#include "Tensor.h"
#include "tensorplay/ops/KernelSignatures.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;

using TensorList = std::vector<Tensor>;

void check_pair(const TensorList& self, const TensorList& other) {
    TP_CHECK(self.size() == other.size(), "foreach: the lists hold ", self.size(), " and ",
             other.size(), " tensors, which must match");
}

template <typename Fn>
TensorList map_list(const TensorList& self, Fn fn) {
    TensorList out;
    out.reserve(self.size());
    for (const Tensor& t : self) out.push_back(fn(t));
    return out;
}

template <typename Item, typename Fn>
TensorList map_item(const TensorList& self, const Item& item, Fn fn) {
    TensorList out;
    out.reserve(self.size());
    for (const Tensor& t : self) out.push_back(fn(t, item));
    return out;
}

template <typename Fn>
TensorList zip_list(const TensorList& self, const TensorList& other, Fn fn) {
    check_pair(self, other);
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(fn(self[i], other[i]));
    return out;
}

template <typename Fn>
void each_inplace(TensorList self, Fn fn) {
    for (Tensor& t : self) fn(t);
}

template <typename Item, typename Fn>
void each_item_inplace(TensorList self, const Item& item, Fn fn) {
    for (Tensor& t : self) fn(t, item);
}

template <typename Fn>
void zip_inplace(TensorList self, const TensorList& other, Fn fn) {
    check_pair(self, other);
    for (size_t i = 0; i < self.size(); ++i) fn(self[i], other[i]);
}

// -- add ---------------------------------------------------------------------

TensorList foreach_add_scalar(const TensorList& self, const Scalar& scalar) {
    return map_list(self, [&](const Tensor& t) { return t.add(scalar); });
}

void foreach_add_scalar_(TensorList self, const Scalar& scalar) {
    each_inplace(self, [&](Tensor& t) { t.add_(scalar); });
}

TensorList foreach_add_list(const TensorList& self, const TensorList& other,
                            const Scalar& alpha) {
    return zip_list(self, other,
                    [&](const Tensor& a, const Tensor& b) { return a.add(b, alpha); });
}

void foreach_add_list_(TensorList self, const TensorList& other, const Scalar& alpha) {
    zip_inplace(self, other, [&](Tensor& a, const Tensor& b) { a.add_(b, alpha); });
}

TensorList foreach_add_scalar_list(const TensorList& self, const std::vector<Scalar>& scalars) {
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].add(scalars[i]));
    return out;
}

void foreach_add_scalar_list_(TensorList self, const std::vector<Scalar>& scalars) {
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    for (size_t i = 0; i < self.size(); ++i) self[i].add_(scalars[i]);
}

TensorList foreach_add_tensor(const TensorList& self, const Tensor& other,
                              const Scalar& alpha) {
    return map_item(self, other, [&](const Tensor& t, const Tensor& o) { return t.add(o, alpha); });
}

void foreach_add_tensor_(TensorList self, const Tensor& other, const Scalar& alpha) {
    each_item_inplace(self, other, [&](Tensor& t, const Tensor& o) { t.add_(o, alpha); });
}

// -- sub ---------------------------------------------------------------------

TensorList foreach_sub_scalar(const TensorList& self, const Scalar& scalar) {
    return map_list(self, [&](const Tensor& t) { return t.sub(scalar); });
}

void foreach_sub_scalar_(TensorList self, const Scalar& scalar) {
    each_inplace(self, [&](Tensor& t) { t.sub_(scalar); });
}

TensorList foreach_sub_list(const TensorList& self, const TensorList& other,
                            const Scalar& alpha) {
    return zip_list(self, other,
                    [&](const Tensor& a, const Tensor& b) { return a.sub(b, alpha); });
}

void foreach_sub_list_(TensorList self, const TensorList& other, const Scalar& alpha) {
    zip_inplace(self, other, [&](Tensor& a, const Tensor& b) { a.sub_(b, alpha); });
}

TensorList foreach_sub_scalar_list(const TensorList& self, const std::vector<Scalar>& scalars) {
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].sub(scalars[i]));
    return out;
}

void foreach_sub_scalar_list_(TensorList self, const std::vector<Scalar>& scalars) {
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    for (size_t i = 0; i < self.size(); ++i) self[i].sub_(scalars[i]);
}

TensorList foreach_sub_tensor(const TensorList& self, const Tensor& other,
                              const Scalar& alpha) {
    return map_item(self, other, [&](const Tensor& t, const Tensor& o) { return t.sub(o, alpha); });
}

void foreach_sub_tensor_(TensorList self, const Tensor& other, const Scalar& alpha) {
    each_item_inplace(self, other, [&](Tensor& t, const Tensor& o) { t.sub_(o, alpha); });
}

// -- mul ---------------------------------------------------------------------

TensorList foreach_mul_scalar(const TensorList& self, const Scalar& scalar) {
    return map_list(self, [&](const Tensor& t) { return t.mul(scalar); });
}

void foreach_mul_scalar_(TensorList self, const Scalar& scalar) {
    each_inplace(self, [&](Tensor& t) { t.mul_(scalar); });
}

TensorList foreach_mul_list(const TensorList& self, const TensorList& other) {
    return zip_list(self, other, [](const Tensor& a, const Tensor& b) { return a.mul(b); });
}

void foreach_mul_list_(TensorList self, const TensorList& other) {
    zip_inplace(self, other, [](Tensor& a, const Tensor& b) { a.mul_(b); });
}

TensorList foreach_mul_scalar_list(const TensorList& self, const std::vector<Scalar>& scalars) {
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].mul(scalars[i]));
    return out;
}

void foreach_mul_scalar_list_(TensorList self, const std::vector<Scalar>& scalars) {
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    for (size_t i = 0; i < self.size(); ++i) self[i].mul_(scalars[i]);
}

TensorList foreach_mul_tensor(const TensorList& self, const Tensor& other) {
    return map_item(self, other, [](const Tensor& t, const Tensor& o) { return t.mul(o); });
}

void foreach_mul_tensor_(TensorList self, const Tensor& other) {
    each_item_inplace(self, other, [](Tensor& t, const Tensor& o) { t.mul_(o); });
}

// -- div ---------------------------------------------------------------------

TensorList foreach_div_scalar(const TensorList& self, const Scalar& scalar) {
    return map_list(self, [&](const Tensor& t) { return t.div(scalar); });
}

void foreach_div_scalar_(TensorList self, const Scalar& scalar) {
    each_inplace(self, [&](Tensor& t) { t.div_(scalar); });
}

TensorList foreach_div_list(const TensorList& self, const TensorList& other) {
    return zip_list(self, other, [](const Tensor& a, const Tensor& b) { return a.div(b); });
}

void foreach_div_list_(TensorList self, const TensorList& other) {
    zip_inplace(self, other, [](Tensor& a, const Tensor& b) { a.div_(b); });
}

TensorList foreach_div_scalar_list(const TensorList& self, const std::vector<Scalar>& scalars) {
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].div(scalars[i]));
    return out;
}

void foreach_div_scalar_list_(TensorList self, const std::vector<Scalar>& scalars) {
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    for (size_t i = 0; i < self.size(); ++i) self[i].div_(scalars[i]);
}

TensorList foreach_div_tensor(const TensorList& self, const Tensor& other) {
    return map_item(self, other, [](const Tensor& t, const Tensor& o) { return t.div(o); });
}

void foreach_div_tensor_(TensorList self, const Tensor& other) {
    each_item_inplace(self, other, [](Tensor& t, const Tensor& o) { t.div_(o); });
}

// -- addcmul / addcdiv -------------------------------------------------------

TensorList foreach_addcmul_scalar(const TensorList& self, const TensorList& tensor1,
                                  const TensorList& tensor2, const Scalar& value) {
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i)
        out.push_back(self[i].addcmul(tensor1[i], tensor2[i], value));
    return out;
}

void foreach_addcmul_scalar_(TensorList self, const TensorList& tensor1,
                             const TensorList& tensor2, const Scalar& value) {
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    for (size_t i = 0; i < self.size(); ++i) self[i].addcmul_(tensor1[i], tensor2[i], value);
}

TensorList foreach_addcmul_scalar_list(const TensorList& self, const TensorList& tensor1,
                                       const TensorList& tensor2,
                                       const std::vector<Scalar>& scalars) {
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i)
        out.push_back(self[i].addcmul(tensor1[i], tensor2[i], scalars[i]));
    return out;
}

void foreach_addcmul_scalar_list_(TensorList self, const TensorList& tensor1,
                                  const TensorList& tensor2, const std::vector<Scalar>& scalars) {
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    for (size_t i = 0; i < self.size(); ++i)
        self[i].addcmul_(tensor1[i], tensor2[i], scalars[i]);
}

TensorList foreach_addcdiv_scalar(const TensorList& self, const TensorList& tensor1,
                                  const TensorList& tensor2, const Scalar& value) {
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i)
        out.push_back(self[i].addcdiv(tensor1[i], tensor2[i], value));
    return out;
}

void foreach_addcdiv_scalar_(TensorList self, const TensorList& tensor1,
                             const TensorList& tensor2, const Scalar& value) {
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    for (size_t i = 0; i < self.size(); ++i) self[i].addcdiv_(tensor1[i], tensor2[i], value);
}

TensorList foreach_addcdiv_scalar_list(const TensorList& self, const TensorList& tensor1,
                                       const TensorList& tensor2,
                                       const std::vector<Scalar>& scalars) {
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i)
        out.push_back(self[i].addcdiv(tensor1[i], tensor2[i], scalars[i]));
    return out;
}

void foreach_addcdiv_scalar_list_(TensorList self, const TensorList& tensor1,
                                  const TensorList& tensor2, const std::vector<Scalar>& scalars) {
    check_pair(self, tensor1);
    check_pair(self, tensor2);
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    for (size_t i = 0; i < self.size(); ++i)
        self[i].addcdiv_(tensor1[i], tensor2[i], scalars[i]);
}

// -- unary -------------------------------------------------------------------

TensorList foreach_sqrt(const TensorList& self) {
    return map_list(self, [](const Tensor& t) { return t.sqrt(); });
}

void foreach_sqrt_(TensorList self) {
    each_inplace(self, [](Tensor& t) { t.sqrt_(); });
}

TensorList foreach_neg(const TensorList& self) {
    return map_list(self, [](const Tensor& t) { return t.neg(); });
}

void foreach_neg_(TensorList self) {
    each_inplace(self, [](Tensor& t) { t.neg_(); });
}

void foreach_zero_(TensorList self) {
    each_inplace(self, [](Tensor& t) { t.zero_(); });
}

// -- maximum / minimum -------------------------------------------------------

TensorList foreach_maximum_scalar(const TensorList& self, const Scalar& scalar) {
    return map_list(self, [&](const Tensor& t) { return t.clamp_min(scalar); });
}

void foreach_maximum_scalar_(TensorList self, const Scalar& scalar) {
    each_inplace(self, [&](Tensor& t) { t.clamp_min_(scalar); });
}

TensorList foreach_minimum_scalar(const TensorList& self, const Scalar& scalar) {
    return map_list(self, [&](const Tensor& t) { return t.clamp_max(scalar); });
}

void foreach_minimum_scalar_(TensorList self, const Scalar& scalar) {
    each_inplace(self, [&](Tensor& t) { t.clamp_max_(scalar); });
}

TensorList foreach_maximum_list(const TensorList& self, const TensorList& other) {
    return zip_list(self, other, [](const Tensor& a, const Tensor& b) { return a.maximum(b); });
}

void foreach_maximum_list_(TensorList self, const TensorList& other) {
    zip_inplace(self, other, [](Tensor& a, const Tensor& b) { a.copy_(a.maximum(b)); });
}

TensorList foreach_minimum_list(const TensorList& self, const TensorList& other) {
    return zip_list(self, other, [](const Tensor& a, const Tensor& b) { return a.minimum(b); });
}

void foreach_minimum_list_(TensorList self, const TensorList& other) {
    zip_inplace(self, other, [](Tensor& a, const Tensor& b) { a.copy_(a.minimum(b)); });
}

TensorList foreach_maximum_scalar_list(const TensorList& self,
                                       const std::vector<Scalar>& scalars) {
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].clamp_min(scalars[i]));
    return out;
}

void foreach_maximum_scalar_list_(TensorList self, const std::vector<Scalar>& scalars) {
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    for (size_t i = 0; i < self.size(); ++i) self[i].clamp_min_(scalars[i]);
}

TensorList foreach_minimum_scalar_list(const TensorList& self,
                                       const std::vector<Scalar>& scalars) {
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].clamp_max(scalars[i]));
    return out;
}

void foreach_minimum_scalar_list_(TensorList self, const std::vector<Scalar>& scalars) {
    TP_CHECK(self.size() == scalars.size(), "foreach: the list and the constants must match");
    for (size_t i = 0; i < self.size(); ++i) self[i].clamp_max_(scalars[i]);
}

// -- pow ---------------------------------------------------------------------

TensorList foreach_pow_scalar(const TensorList& self, const Scalar& exponent) {
    return map_list(self, [&](const Tensor& t) { return t.pow(exponent); });
}

void foreach_pow_scalar_(TensorList self, const Scalar& exponent) {
    each_inplace(self, [&](Tensor& t) { t.pow_(exponent); });
}

TensorList foreach_pow_list(const TensorList& self, const TensorList& exponent) {
    return zip_list(self, exponent,
                    [](const Tensor& a, const Tensor& b) { return a.pow(b); });
}

void foreach_pow_list_(TensorList self, const TensorList& exponent) {
    zip_inplace(self, exponent, [](Tensor& a, const Tensor& b) { a.pow_(b); });
}

TensorList foreach_pow_scalar_list(const TensorList& self, const std::vector<Scalar>& exponents) {
    TP_CHECK(self.size() == exponents.size(), "foreach: the list and the constants must match");
    TensorList out;
    out.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) out.push_back(self[i].pow(exponents[i]));
    return out;
}

void foreach_pow_scalar_list_(TensorList self, const std::vector<Scalar>& exponents) {
    TP_CHECK(self.size() == exponents.size(), "foreach: the list and the constants must match");
    for (size_t i = 0; i < self.size(); ++i) self[i].pow_(exponents[i]);
}

} // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUForeachKernels) {
    m.impl("_foreach_add.Scalar", static_cast<sig::_foreach_add__Scalar*>(&foreach_add_scalar));
    m.impl("_foreach_add_.Scalar",
           static_cast<sig::_foreach_add___Scalar*>(&foreach_add_scalar_));
    m.impl("_foreach_add.List", static_cast<sig::_foreach_add__List*>(&foreach_add_list));
    m.impl("_foreach_add_.List", static_cast<sig::_foreach_add___List*>(&foreach_add_list_));
    m.impl("_foreach_add.ScalarList",
           static_cast<sig::_foreach_add__ScalarList*>(&foreach_add_scalar_list));
    m.impl("_foreach_add_.ScalarList",
           static_cast<sig::_foreach_add___ScalarList*>(&foreach_add_scalar_list_));
    m.impl("_foreach_add.Tensor", static_cast<sig::_foreach_add__Tensor*>(&foreach_add_tensor));
    m.impl("_foreach_add_.Tensor",
           static_cast<sig::_foreach_add___Tensor*>(&foreach_add_tensor_));

    m.impl("_foreach_sub.Scalar", static_cast<sig::_foreach_sub__Scalar*>(&foreach_sub_scalar));
    m.impl("_foreach_sub_.Scalar",
           static_cast<sig::_foreach_sub___Scalar*>(&foreach_sub_scalar_));
    m.impl("_foreach_sub.List", static_cast<sig::_foreach_sub__List*>(&foreach_sub_list));
    m.impl("_foreach_sub_.List", static_cast<sig::_foreach_sub___List*>(&foreach_sub_list_));
    m.impl("_foreach_sub.ScalarList",
           static_cast<sig::_foreach_sub__ScalarList*>(&foreach_sub_scalar_list));
    m.impl("_foreach_sub_.ScalarList",
           static_cast<sig::_foreach_sub___ScalarList*>(&foreach_sub_scalar_list_));
    m.impl("_foreach_sub.Tensor", static_cast<sig::_foreach_sub__Tensor*>(&foreach_sub_tensor));
    m.impl("_foreach_sub_.Tensor",
           static_cast<sig::_foreach_sub___Tensor*>(&foreach_sub_tensor_));

    m.impl("_foreach_mul.Scalar", static_cast<sig::_foreach_mul__Scalar*>(&foreach_mul_scalar));
    m.impl("_foreach_mul_.Scalar",
           static_cast<sig::_foreach_mul___Scalar*>(&foreach_mul_scalar_));
    m.impl("_foreach_mul.List", static_cast<sig::_foreach_mul__List*>(&foreach_mul_list));
    m.impl("_foreach_mul_.List", static_cast<sig::_foreach_mul___List*>(&foreach_mul_list_));
    m.impl("_foreach_mul.ScalarList",
           static_cast<sig::_foreach_mul__ScalarList*>(&foreach_mul_scalar_list));
    m.impl("_foreach_mul_.ScalarList",
           static_cast<sig::_foreach_mul___ScalarList*>(&foreach_mul_scalar_list_));
    m.impl("_foreach_mul.Tensor", static_cast<sig::_foreach_mul__Tensor*>(&foreach_mul_tensor));
    m.impl("_foreach_mul_.Tensor",
           static_cast<sig::_foreach_mul___Tensor*>(&foreach_mul_tensor_));

    m.impl("_foreach_div.Scalar", static_cast<sig::_foreach_div__Scalar*>(&foreach_div_scalar));
    m.impl("_foreach_div_.Scalar",
           static_cast<sig::_foreach_div___Scalar*>(&foreach_div_scalar_));
    m.impl("_foreach_div.List", static_cast<sig::_foreach_div__List*>(&foreach_div_list));
    m.impl("_foreach_div_.List", static_cast<sig::_foreach_div___List*>(&foreach_div_list_));
    m.impl("_foreach_div.ScalarList",
           static_cast<sig::_foreach_div__ScalarList*>(&foreach_div_scalar_list));
    m.impl("_foreach_div_.ScalarList",
           static_cast<sig::_foreach_div___ScalarList*>(&foreach_div_scalar_list_));
    m.impl("_foreach_div.Tensor", static_cast<sig::_foreach_div__Tensor*>(&foreach_div_tensor));
    m.impl("_foreach_div_.Tensor",
           static_cast<sig::_foreach_div___Tensor*>(&foreach_div_tensor_));

    m.impl("_foreach_addcmul.Scalar",
           static_cast<sig::_foreach_addcmul__Scalar*>(&foreach_addcmul_scalar));
    m.impl("_foreach_addcmul_.Scalar",
           static_cast<sig::_foreach_addcmul___Scalar*>(&foreach_addcmul_scalar_));
    m.impl("_foreach_addcmul.ScalarList",
           static_cast<sig::_foreach_addcmul__ScalarList*>(&foreach_addcmul_scalar_list));
    m.impl("_foreach_addcmul_.ScalarList",
           static_cast<sig::_foreach_addcmul___ScalarList*>(&foreach_addcmul_scalar_list_));

    m.impl("_foreach_addcdiv.Scalar",
           static_cast<sig::_foreach_addcdiv__Scalar*>(&foreach_addcdiv_scalar));
    m.impl("_foreach_addcdiv_.Scalar",
           static_cast<sig::_foreach_addcdiv___Scalar*>(&foreach_addcdiv_scalar_));
    m.impl("_foreach_addcdiv.ScalarList",
           static_cast<sig::_foreach_addcdiv__ScalarList*>(&foreach_addcdiv_scalar_list));
    m.impl("_foreach_addcdiv_.ScalarList",
           static_cast<sig::_foreach_addcdiv___ScalarList*>(&foreach_addcdiv_scalar_list_));

    m.impl("_foreach_sqrt", static_cast<sig::_foreach_sqrt*>(&foreach_sqrt));
    m.impl("_foreach_sqrt_", static_cast<sig::_foreach_sqrt_*>(&foreach_sqrt_));
    m.impl("_foreach_neg", static_cast<sig::_foreach_neg*>(&foreach_neg));
    m.impl("_foreach_neg_", static_cast<sig::_foreach_neg_*>(&foreach_neg_));
    m.impl("_foreach_zero_", static_cast<sig::_foreach_zero_*>(&foreach_zero_));

    m.impl("_foreach_maximum.Scalar",
           static_cast<sig::_foreach_maximum__Scalar*>(&foreach_maximum_scalar));
    m.impl("_foreach_maximum_.Scalar",
           static_cast<sig::_foreach_maximum___Scalar*>(&foreach_maximum_scalar_));
    m.impl("_foreach_maximum.List",
           static_cast<sig::_foreach_maximum__List*>(&foreach_maximum_list));
    m.impl("_foreach_maximum_.List",
           static_cast<sig::_foreach_maximum___List*>(&foreach_maximum_list_));
    m.impl("_foreach_maximum.ScalarList",
           static_cast<sig::_foreach_maximum__ScalarList*>(&foreach_maximum_scalar_list));
    m.impl("_foreach_maximum_.ScalarList",
           static_cast<sig::_foreach_maximum___ScalarList*>(&foreach_maximum_scalar_list_));

    m.impl("_foreach_minimum.Scalar",
           static_cast<sig::_foreach_minimum__Scalar*>(&foreach_minimum_scalar));
    m.impl("_foreach_minimum_.Scalar",
           static_cast<sig::_foreach_minimum___Scalar*>(&foreach_minimum_scalar_));
    m.impl("_foreach_minimum.List",
           static_cast<sig::_foreach_minimum__List*>(&foreach_minimum_list));
    m.impl("_foreach_minimum_.List",
           static_cast<sig::_foreach_minimum___List*>(&foreach_minimum_list_));
    m.impl("_foreach_minimum.ScalarList",
           static_cast<sig::_foreach_minimum__ScalarList*>(&foreach_minimum_scalar_list));
    m.impl("_foreach_minimum_.ScalarList",
           static_cast<sig::_foreach_minimum___ScalarList*>(&foreach_minimum_scalar_list_));

    m.impl("_foreach_pow.Scalar", static_cast<sig::_foreach_pow__Scalar*>(&foreach_pow_scalar));
    m.impl("_foreach_pow_.Scalar",
           static_cast<sig::_foreach_pow___Scalar*>(&foreach_pow_scalar_));
    m.impl("_foreach_pow.List", static_cast<sig::_foreach_pow__List*>(&foreach_pow_list));
    m.impl("_foreach_pow_.List", static_cast<sig::_foreach_pow___List*>(&foreach_pow_list_));
    m.impl("_foreach_pow.ScalarList",
           static_cast<sig::_foreach_pow__ScalarList*>(&foreach_pow_scalar_list));
    m.impl("_foreach_pow_.ScalarList",
           static_cast<sig::_foreach_pow___ScalarList*>(&foreach_pow_scalar_list_));
}

} // namespace npu
} // namespace tensorplay