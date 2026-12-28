#include "AscendTensor.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "AscendOpApi.h"
#include "Dispatcher.h"
#include "LocalDispatchKeySet.h"

namespace tensorplay {
namespace npu {

namespace {

struct Box {
    int64_t lo = 0;    // element offset of the box's first element from data_ptr()
    int64_t width = 1; // elements the box spans
};

// The smallest range of elements that holds every element of ``t``.  The
// offset of an element is the sum of one reach per dimension, so the range
// adds up the negative reaches below the first element and the positive ones
// above it; strides may be negative (a reversed view).
Box box_of(const Tensor& t) {
    Box box;
    int64_t hi = 0;
    const auto sizes = t.sizes().vec();
    const auto strides = t.strides();
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] <= 1) continue;
        const int64_t reach = (sizes[i] - 1) * strides[i];
        box.lo += std::min<int64_t>(0, reach);
        hi += std::max<int64_t>(0, reach);
    }
    box.width = hi - box.lo + 1;
    return box;
}

// A host tensor reading ``t``: the same sizes, strides and first element,
// over a host buffer holding the bytes of ``t``'s span.  Bytes between the
// elements (the gaps of a strided view) are carried along untouched.
Tensor mirror_on_host(const Tensor& t, int index) {
    const Box box = box_of(t);
    const size_t esz = elementSize(t.dtype());
    Tensor mirror(Storage(static_cast<size_t>(box.width) * esz), t.sizes().vec(), t.strides(),
                  t.dtype(), static_cast<size_t>(-box.lo));
    if (t.numel() > 0) {
        copy_to_host(static_cast<char*>(bytes_of(mirror)) + box.lo * static_cast<int64_t>(esz),
                     static_cast<const char*>(bytes_of(t)) +
                         box.lo * static_cast<int64_t>(esz),
                     static_cast<size_t>(box.width) * esz, index);
    }
    return mirror;
}

// Strip size-1 dims and coalesce adjacent dims that are mutually contiguous in
// both ``dst`` and ``src``.  Returns lightweight zero-copy views sharing storage.
std::pair<Tensor, Tensor> coalesce_pair(const Tensor& dst, const Tensor& src) {
    const auto sizes = dst.sizes();
    const auto dstrides = dst.stride();
    const auto sstrides = src.stride();
    std::vector<int64_t> ns;
    std::vector<int64_t> nds;
    std::vector<int64_t> nss;
    ns.reserve(sizes.size());
    nds.reserve(sizes.size());
    nss.reserve(sizes.size());
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] == 1) continue;
        ns.push_back(sizes[i]);
        nds.push_back(dstrides[i]);
        nss.push_back(sstrides[i]);
    }
    if (ns.empty()) {
        ns.push_back(1);
        nds.push_back(1);
        nss.push_back(1);
    } else {
        // Merge right-to-left: if dim i and i+1 are contiguous in both views.
        std::vector<int64_t> ms;
        std::vector<int64_t> mds;
        std::vector<int64_t> mss;
        ms.reserve(ns.size());
        mds.reserve(ns.size());
        mss.reserve(ns.size());
        ms.push_back(ns[0]);
        mds.push_back(nds[0]);
        mss.push_back(nss[0]);
        for (size_t i = 1; i < ns.size(); ++i) {
            if (mds.back() == nds[i] * ns[i] && mss.back() == nss[i] * ns[i]) {
                ms.back() *= ns[i];
                mds.back() = nds[i];
                mss.back() = nss[i];
            } else {
                ms.push_back(ns[i]);
                mds.push_back(nds[i]);
                mss.push_back(nss[i]);
            }
        }
        ns.swap(ms);
        nds.swap(mds);
        nss.swap(mss);
    }
    if (ns.size() == sizes.size()) {
        return {dst, src};
    }
    Tensor dst_v(dst.impl()->storage(), ns, nds, dst.dtype(), dst.impl()->storage_offset());
    Tensor src_v(src.impl()->storage(), ns, nss, src.dtype(), src.impl()->storage_offset());
    return {std::move(dst_v), std::move(src_v)};
}

// Raw integer type with identical byte width for bit-exact layout copies when
// CANN refuses a specific dtype (e.g. bfloat16 on high-rank strided views).
std::optional<DType> bitcast_int_dtype(DType dtype) {
    switch (elementSize(dtype)) {
        case 1: return DType::Int8;
        case 2: return DType::Int16;
        case 4: return DType::Int32;
        case 8: return DType::Int64;
        default: return std::nullopt;
    }
}

Tensor bitcast_view(const Tensor& t, DType raw_dtype) {
    return Tensor(t.impl()->storage(), t.sizes().vec(), t.strides(), raw_dtype,
                  t.impl()->storage_offset());
}

// If ``src`` is a pure permutation of a contiguous tensor and ``dst`` is
// contiguous, run hardware ``aclnnPermute`` directly into ``dst``.
bool try_device_permute(const Tensor& dst, const Tensor& src, int index) {
    if (!dst.is_contiguous() || src.dim() < 2 || src.dim() > kMaxAclDims) return false;
    static const OpApi permute_api("aclnnPermute");
    if (!permute_api.valid()) return false;
    const auto sizes = src.sizes();
    const auto strides = src.stride();
    const size_t r = sizes.size();
    std::vector<size_t> order(r);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        if (strides[a] != strides[b]) return strides[a] > strides[b];
        return sizes[a] > sizes[b];
    });
    int64_t expected = 1;
    std::vector<int64_t> base_sizes(r);
    std::vector<int64_t> base_strides(r);
    std::vector<int64_t> perm(r);
    for (size_t k = r; k-- > 0;) {
        const size_t dim = order[k];
        if (strides[dim] != expected) return false;
        base_sizes[k] = sizes[dim];
        base_strides[k] = expected;
        perm[dim] = static_cast<int64_t>(k);
        expected *= sizes[dim];
    }
    Tensor base(src.impl()->storage(), base_sizes, base_strides, src.dtype(),
                src.impl()->storage_offset());
    auto run_perm = [&](const Tensor& b, const Tensor& d) -> bool {
        try {
            AclArgs args;
            permute_api.run(index, args.tensor(b), args.ints(perm), args.tensor(d));
            return true;
        } catch (...) {
            return false;
        }
    };
    if (run_perm(base, dst)) return true;
    if (auto raw = bitcast_int_dtype(dst.dtype()); raw.has_value() && *raw != dst.dtype()) {
        if (run_perm(bitcast_view(base, *raw), bitcast_view(dst, *raw))) return true;
    }
    return false;
}

bool try_device_inplace_copy(const Tensor& dst, const Tensor& src, int index) {
    if (dst.dim() > kMaxAclDims || src.dim() > kMaxAclDims) return false;
    static const OpApi copy_api("aclnnInplaceCopy");
    if (!copy_api.valid()) return false;
    auto run_copy = [&](const Tensor& d, const Tensor& s) -> bool {
        try {
            AclArgs args;
            const AclTensorRef dst_ref = args.tensor(d);
            const AclTensorRef src_ref = args.tensor(s);
            copy_api.run(index, dst_ref, src_ref);
            return true;
        } catch (...) {
            return false;
        }
    };
    if (run_copy(dst, src)) return true;
    if (auto raw = bitcast_int_dtype(dst.dtype()); raw.has_value() && *raw != dst.dtype()) {
        if (run_copy(bitcast_view(dst, *raw), bitcast_view(src, *raw))) return true;
    }
    return false;
}

// Materialise a broadcasted/expanded device source (``has_zero_stride(src)``)
// completely on device via ``aclnnExpand`` without ever syncing to host.
bool try_device_expand_copy(const Tensor& dst, const Tensor& src, int index) {
    if (src.dim() > kMaxAclDims) return false;
    static const OpApi expand_api("aclnnExpand");
    if (!expand_api.valid()) return false;
    const auto sizes = src.sizes();
    const auto strides = src.stride();
    std::vector<int64_t> base_sizes(sizes.size());
    std::vector<int64_t> base_strides(strides.size());
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (strides[i] == 0 && sizes[i] > 1) {
            base_sizes[i] = 1;
            base_strides[i] = 1;
        } else {
            base_sizes[i] = sizes[i];
            base_strides[i] = strides[i];
        }
    }
    Tensor base(src.impl()->storage(), base_sizes, base_strides, src.dtype(),
                src.impl()->storage_offset());
    Tensor base_dense = base.is_contiguous() ? base : contiguous_on_device(base);
    const std::vector<int64_t> target_sizes = sizes.vec();
    auto run_expand = [&](const Tensor& b, const Tensor& out) -> bool {
        try {
            AclArgs args;
            expand_api.run(index, args.tensor(b), args.ints(target_sizes), args.tensor(out));
            return true;
        } catch (...) {
            return false;
        }
    };
    Tensor target = dst.is_contiguous() ? dst : empty_on(target_sizes, dst.dtype(), index);
    bool ok = run_expand(base_dense, target);
    if (!ok) {
        if (auto raw = bitcast_int_dtype(dst.dtype()); raw.has_value() && *raw != dst.dtype()) {
            ok = run_expand(bitcast_view(base_dense, *raw), bitcast_view(target, *raw));
        }
    }
    if (!ok) return false;
    if (!dst.is_contiguous()) strided_copy(dst, target);
    return true;
}

} // namespace

Tensor empty_on(const std::vector<int64_t>& sizes, DType dtype, int index) {
    int64_t numel = 1;
    for (int64_t d : sizes) numel *= d;
    const Device placed(DeviceType::PrivateUse1, index);
    Storage storage(static_cast<size_t>(numel) * elementSize(dtype), allocator(), placed);
    return Tensor(std::move(storage), sizes, dtype);
}

void host_copy_into(Tensor& dst, const Tensor& src) {
    impl::ExcludeDispatchKeyGuard below(DispatchKeySet::autograd_keys());
    DispatchStub<Tensor&, Tensor&, const Tensor&, bool>::call("copy_", DispatchKey::CPU, dst, src,
                                                              false);
}

void strided_copy(const Tensor& dst, const Tensor& src) {
    TP_CHECK(dst.dtype() == src.dtype(), "NPU strided_copy: dtype mismatch");
    TP_CHECK(dst.sizes().vec() == src.sizes().vec(), "NPU strided_copy: shape mismatch");
    if (dst.numel() == 0) return;
    const int index = index_of(dst.device());
    const size_t esz = elementSize(dst.dtype());
    if (dst.is_contiguous() && src.is_contiguous()) {
        copy_on_device(bytes_of(dst), bytes_of(src),
                       static_cast<size_t>(dst.numel()) * esz, index);
        return;
    }

    // Stay on device for all non-negative-stride device-to-device copies,
    // including zero-stride expanded views and high-rank permutations, so
    // ACLGraph capture never sees a hidden host sync.
    if (dst.device().is_privateuse1() && src.device().is_privateuse1() &&
        !has_negative_stride(dst) && !has_negative_stride(src) &&
        !has_zero_stride(dst)) {
        auto [dst_v, src_v] = coalesce_pair(dst, src);
        if (dst_v.is_contiguous() && src_v.is_contiguous()) {
            copy_on_device(bytes_of(dst_v), bytes_of(src_v),
                           static_cast<size_t>(dst_v.numel()) * esz, index);
            return;
        }
        if (has_zero_stride(src_v)) {
            if (try_device_expand_copy(dst_v, src_v, index)) return;
        } else {
            if (try_device_permute(dst_v, src_v, index)) return;
            if (try_device_inplace_copy(dst_v, src_v, index)) return;
        }
        // Peel the outermost dimension when rank is high (e.g. >= 8D) so each
        // lower-rank slice stays 100% on device without host staging.
        if (dst_v.dim() >= 2 && dst_v.size(0) <= 64) {
            for (int64_t i = 0; i < dst_v.size(0); ++i) {
                strided_copy(dst_v.select(0, i), src_v.select(0, i));
            }
            return;
        }
    }
    if (std::getenv("TP_NPU_DEBUG_STRIDED_COPY") != nullptr) {
        std::fprintf(stderr,
                     "[strided_copy->host] dtype=%d dim=%lld dst_contig=%d src_contig=%d "
                     "neg=(%d,%d) zero=(%d,%d)\n",
                     static_cast<int>(dst.dtype()), static_cast<long long>(dst.dim()),
                     dst.is_contiguous() ? 1 : 0, src.is_contiguous() ? 1 : 0,
                     has_negative_stride(dst) ? 1 : 0, has_negative_stride(src) ? 1 : 0,
                     has_zero_stride(dst) ? 1 : 0, has_zero_stride(src) ? 1 : 0);
    }
    // The layout work happens on the host: both sides move as the byte box
    // their view can name, so a strided write keeps the bytes between the
    // elements it does not touch.
    const Box dst_box = box_of(dst);
    Tensor host_src = mirror_on_host(src, index);
    Tensor host_dst =
        dst.is_contiguous()
            ? Tensor(Storage(static_cast<size_t>(dst.numel()) * esz), dst.sizes().vec(),
                     dst.dtype())
            : mirror_on_host(dst, index);
    host_copy_into(host_dst, host_src);
    if (dst.is_contiguous()) {
        copy_to_device(bytes_of(dst), bytes_of(host_dst),
                       static_cast<size_t>(dst.numel()) * esz, index);
    } else {
        copy_to_device(static_cast<char*>(bytes_of(dst)) +
                           dst_box.lo * static_cast<int64_t>(esz),
                       static_cast<char*>(bytes_of(host_dst)) +
                           dst_box.lo * static_cast<int64_t>(esz),
                       static_cast<size_t>(dst_box.width) * esz, index);
    }
}

Tensor contiguous_on_device(const Tensor& t) {
    if (t.is_contiguous()) return t;
    Tensor out = empty_on(t.sizes().vec(), t.dtype(), index_of(t.device()));
    strided_copy(out, t);
    return out;
}

} // namespace npu
} // namespace tensorplay
