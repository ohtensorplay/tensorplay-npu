// Sparse tensors keep their nonzero entries as a coordinate table and a
// value block, and the device holds those pieces directly.  Folding,
// expanding and combining them has a single implementation that reads the
// pieces from host memory, so each operator here stages the pieces, runs
// that implementation and returns the answer to the originating device.
// ``coalesce`` is the exception: the duplicate folding it performs is a
// device operator (``aclnnCoalesceSparse``) and runs in place whenever the
// library provides it.

#include <climits>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "AscendOpApi.h"
#include "AscendRuntime.h"
#include "AscendTensor.h"
#include "CpuFallback.h"
#include "Dispatcher.h"
#include "tensorplay/ops/KernelSignatures.h"
#include "tensorplay/ops/TensorRedispatchGenerated.h"

namespace tensorplay {
namespace npu {

namespace {

namespace sig = kernel_signatures;

// Run ``fn`` over host copies of the arguments and copy the answer back to
// the device the operands came from.  ``fn`` is an entry point that picks
// its kernel from the operands themselves, so a staged sparse operand still
// reaches the sparse implementation rather than the dense one.
template <typename Fn, typename... Args>
auto run_on_host(Fn fn, Args... args) {
    namespace fb = cpu_fallback::detail;
    fb::Home home;
    auto staged = std::make_tuple(fb::Staged<Args>::stage(args, home)...);
    auto run = [&]() {
        impl::ExcludeDispatchKeyGuard below(DispatchKeySet::autograd_keys() |
                                            DispatchKeySet::autocast_keys() |
                                            DispatchKeySet::vmap_keys());
        return std::apply([&](auto&... values) { return fn(values...); }, staged);
    };
    auto result = run();
    fb::Written written;
    return fb::result_to_home(std::move(result), home, written);
}

bool is_compressed_layout(const Tensor& self, int64_t layout) {
    return self.is_sparse() && self.unsafeGetTensorImpl()->sparse_layout() == layout;
}

// -- COO expansion and conversion ------------------------------------------

Tensor coalesce_kernel(const Tensor& self);

Tensor to_dense_kernel(const Tensor& self) {
    return run_on_host(&tensorplay::detail::redispatch_to_dense_function, self);
}

Tensor to_sparse_kernel(const Tensor& self) {
    // A coordinate list that is already canonical only needs the duplicate
    // folding the sparse backend performs.
    if (self.is_sparse() && !self.is_sparse_compressed()) {
        return coalesce_kernel(self);
    }
    return run_on_host(&tensorplay::detail::redispatch_to_sparse_function, self);
}

Tensor to_sparse_csr_kernel(const Tensor& self) {
    if (is_compressed_layout(self, TensorImpl::kSparseCSRLayout)) return self;
    return run_on_host(&tensorplay::detail::redispatch_to_sparse_csr_function, self);
}

// -- metadata --------------------------------------------------------------

int64_t nnz_kernel(const Tensor& self) {
    TP_CHECK(self.is_sparse(), "_nnz(): expected a sparse tensor");
    return self._values().size(0);
}

// -- coalesce --------------------------------------------------------------

std::vector<int64_t> sparse_strides(const std::vector<int64_t>& sizes,
                                    int64_t sparse_dim) {
    std::vector<int64_t> strides(static_cast<size_t>(sparse_dim), 1);
    for (int64_t d = sparse_dim - 2; d >= 0; --d) {
        strides[static_cast<size_t>(d)] =
            strides[static_cast<size_t>(d + 1)] * sizes[static_cast<size_t>(d + 1)];
    }
    return strides;
}

// Duplicate folding through the device operator.  Nothing is returned when
// the operands fall outside what the operator accepts, in which case the
// caller runs the shared implementation instead.
std::optional<Tensor> coalesce_on_device(const Tensor& self) {
    static const OpApi api("aclnnCoalesceSparse");
    const auto impl = self.unsafeGetTensorImpl();
    if (!api.valid() || !impl->is_sparse() || impl->is_sparse_compressed()) {
        return std::nullopt;
    }

    const int64_t sparse_dim = self.sparse_dim();
    const std::vector<int64_t> sizes = static_cast<std::vector<int64_t>>(self.shape());
    const Tensor values = self._values();
    if (sparse_dim <= 0 || sparse_dim > kMaxAclDims || values.dim() < 1 ||
        values.dim() > kMaxAclDims) {
        return std::nullopt;
    }

    // The operator accumulates in float32 for the half formats and takes
    // float32/int32 directly.
    DType compute = values.dtype();
    if (compute == DType::Float16 || compute == DType::BFloat16) {
        compute = DType::Float32;
        static const OpApi cast_api("aclnnCast");
        if (!cast_api.valid()) return std::nullopt;
    }
    if (compute != DType::Float32 && compute != DType::Int32) return std::nullopt;

    // Linearised coordinates have to stay inside the range the operator
    // reindexes with.
    int64_t space = 1;
    for (int64_t d = 0; d < sparse_dim; ++d) {
        space *= sizes[static_cast<size_t>(d)];
        if (space > INT32_MAX) return std::nullopt;
    }

    const Tensor host_indices = self._indices().to(Device(DeviceType::CPU)).contiguous();
    const int64_t nnz = host_indices.size(1);
    if (nnz < 2 || host_indices.size(0) != sparse_dim) return std::nullopt;

    // A coordinate row and the linear position it names.  The operator takes
    // both as int32, and folding two entries never grows a position.
    const std::vector<int64_t> strides = sparse_strides(sizes, sparse_dim);
    std::vector<int64_t> flat(static_cast<size_t>(nnz));
    std::vector<int32_t> plain(static_cast<size_t>(nnz * sparse_dim));
    const int64_t* source = host_indices.data_ptr<int64_t>();
    for (int64_t n = 0; n < nnz; ++n) {
        int64_t position = 0;
        for (int64_t d = 0; d < sparse_dim; ++d) {
            const int64_t coordinate = source[d * nnz + n];
            if (coordinate < 0 || coordinate >= sizes[static_cast<size_t>(d)]) {
                return std::nullopt;
            }
            plain[static_cast<size_t>(n * sparse_dim + d)] =
                static_cast<int32_t>(coordinate);
            position += coordinate * strides[static_cast<size_t>(d)];
        }
        if (position < 0 || position > INT32_MAX) return std::nullopt;
        flat[static_cast<size_t>(n)] = position;
    }

    const int index = index_of(self.device());
    const Tensor flat_on_device =
        Tensor::tensor<int64_t>(flat, DType::Int64).to(self.device());

    // Distinct linear positions, and for every entry the position it folds
    // into.
    const std::tuple<Tensor, Tensor, Tensor> unique =
        tensorplay::detail::redispatch__unique2_function(flat_on_device, true, true, false);
    const Tensor distinct = std::get<0>(unique);
    const int64_t new_nnz = distinct.numel();
    const Tensor inverse = cast_on_device(std::get<1>(unique), DType::Int32);
    const Tensor unique_len = cast_on_device(distinct, DType::Int32);

    Tensor coordinates = Tensor::empty({nnz, sparse_dim}, DType::Int32);
    std::memcpy(coordinates.data_ptr<int32_t>(), plain.data(),
                plain.size() * sizeof(int32_t));
    coordinates = coordinates.to(self.device());

    const Tensor values_on_device = self._values().contiguous();
    const Tensor values_compute = cast_on_device(values_on_device, compute);
    std::vector<int64_t> new_value_shape = values_on_device.sizes().vec();
    new_value_shape[0] = new_nnz;
    Tensor new_values = Tensor::zeros(new_value_shape, compute, self.device());
    Tensor new_coordinates =
        Tensor::zeros({new_nnz, sparse_dim}, DType::Int32, self.device());

    AclArgs args;
    const AclTensorRef unique_len_r = args.tensor(unique_len);
    const AclTensorRef inverse_r = args.tensor(inverse);
    const AclTensorRef coordinates_r = args.tensor(coordinates);
    const AclTensorRef values_r = args.tensor(values_compute);
    const AclTensorRef new_coordinates_r = args.tensor(new_coordinates);
    const AclTensorRef new_values_r = args.tensor(new_values);
    api.run(index, unique_len_r, inverse_r, coordinates_r, values_r,
            new_coordinates_r, new_values_r);

    const Tensor folded_values =
        compute == values.dtype() ? new_values : cast_on_device(new_values, values.dtype());
    return Tensor::make_sparse_coo_tensor(
        new_coordinates.transpose(0, 1).contiguous().to(DType::Int64),
        folded_values, sizes, /*is_coalesced=*/true);
}

Tensor coalesce_kernel(const Tensor& self) {
    TP_CHECK(self.defined() && self.is_sparse() && !self.is_sparse_compressed(),
             "coalesce() is only defined for sparse COO tensors");
    if (self.is_coalesced()) return self;
    if (auto folded = coalesce_on_device(self)) return *folded;
    return run_on_host(&tensorplay::detail::redispatch_coalesce_method, self);
}

Tensor _coalesce_kernel(const Tensor& self) { return coalesce_kernel(self); }

// -- compressed conversions ------------------------------------------------

Tensor to_sparse_sparse_dim_kernel(const Tensor& self, int64_t sparse_dim) {
    return run_on_host(&tensorplay::detail::redispatch_to_sparse_sparse_dim_method,
                       self, sparse_dim);
}

Tensor _to_sparse_sparse_dim_kernel(const Tensor& self, int64_t sparse_dim) {
    return to_sparse_sparse_dim_kernel(self, sparse_dim);
}

Tensor to_sparse_csc_kernel(const Tensor& self, std::optional<int64_t> dense_dim) {
    if (is_compressed_layout(self, TensorImpl::kSparseCSCLayout)) return self;
    return run_on_host(&tensorplay::detail::redispatch_to_sparse_csc_method, self,
                       dense_dim);
}

Tensor _to_sparse_csc_kernel(const Tensor& self, std::optional<int64_t> dense_dim) {
    return to_sparse_csc_kernel(self, dense_dim);
}

Tensor to_sparse_bsr_kernel(const Tensor& self, const std::vector<int64_t>& blocksize,
                            std::optional<int64_t> dense_dim) {
    if (is_compressed_layout(self, TensorImpl::kSparseBSRLayout)) return self;
    return run_on_host(&tensorplay::detail::redispatch_to_sparse_bsr_method, self,
                       blocksize, dense_dim);
}

Tensor _to_sparse_bsr_kernel(const Tensor& self, const std::vector<int64_t>& blocksize,
                             std::optional<int64_t> dense_dim) {
    return to_sparse_bsr_kernel(self, blocksize, dense_dim);
}

Tensor to_sparse_bsc_kernel(const Tensor& self, const std::vector<int64_t>& blocksize,
                            std::optional<int64_t> dense_dim) {
    if (is_compressed_layout(self, TensorImpl::kSparseBSCLayout)) return self;
    return run_on_host(&tensorplay::detail::redispatch_to_sparse_bsc_method, self,
                       blocksize, dense_dim);
}

Tensor _to_sparse_bsc_kernel(const Tensor& self, const std::vector<int64_t>& blocksize,
                             std::optional<int64_t> dense_dim) {
    return to_sparse_bsc_kernel(self, blocksize, dense_dim);
}

// -- products --------------------------------------------------------------

Tensor sparse_mm_kernel(const Tensor& self, const Tensor& dense) {
    return run_on_host(&tensorplay::detail::redispatch_sparse_mm_function, self, dense);
}

Tensor _sparse_mm_kernel(const Tensor& sparse, const Tensor& dense) {
    return run_on_host(&tensorplay::detail::redispatch__sparse_mm_function, sparse, dense);
}

Tensor _sparse_mm_reduce_kernel(const Tensor& sparse, const Tensor& dense,
                                const std::string& reduce) {
    TP_CHECK(reduce == "sum", "_sparse_mm.reduce: only the sum reduction is supported");
    return _sparse_mm_kernel(sparse, dense);
}

Tensor smm_kernel(const Tensor& self, const Tensor& mat2) {
    return run_on_host(&tensorplay::detail::redispatch_smm_function, self, mat2);
}

Tensor sparse_sampled_addmm_kernel(const Tensor& self, const Tensor& mat1,
                                   const Tensor& mat2, const Scalar& beta,
                                   const Scalar& alpha) {
    return run_on_host(&tensorplay::detail::redispatch_sparse_sampled_addmm_function,
                       self, mat1, mat2, beta, alpha);
}

// The written destination takes over the folded result's compressed pieces,
// which already live on the device.
Tensor& sparse_sampled_addmm_out_kernel(const Tensor& self, const Tensor& mat1,
                                        const Tensor& mat2, const Scalar& beta,
                                        const Scalar& alpha, Tensor& out) {
    const Tensor value =
        sparse_sampled_addmm_kernel(self, mat1, mat2, beta, alpha);
    out.unsafeGetTensorImpl()->set_sparse_compressed_state(
        value._crow_indices().unsafeGetTensorImpl(),
        value._col_indices().unsafeGetTensorImpl(),
        value._values().unsafeGetTensorImpl(),
        static_cast<std::vector<int64_t>>(value.shape()),
        value.unsafeGetTensorImpl()->sparse_layout(), value.sparse_blocksize());
    out.unsafeGetTensorImpl()->set_sizes_contiguous(
        static_cast<std::vector<int64_t>>(value.shape()));
    return out;
}

Tensor _sparse_addmm_kernel(const Tensor& self, const Tensor& mat1,
                            const Tensor& mat2, const Scalar& beta,
                            const Scalar& alpha) {
    return run_on_host(&tensorplay::detail::redispatch__sparse_addmm_function, self,
                       mat1, mat2, beta, alpha);
}

// -- elementwise combinations ----------------------------------------------

Tensor sparse_add_kernel(const Tensor& self, const Tensor& other) {
    return run_on_host(&tensorplay::detail::redispatch_sparse_add_function, self, other);
}

Tensor sparse_mul_kernel(const Tensor& self, const Tensor& other) {
    return run_on_host(&tensorplay::detail::redispatch_sparse_mul_function, self, other);
}

Tensor sparse_mul_scalar_kernel(const Tensor& self, const Scalar& other) {
    return run_on_host(&tensorplay::detail::redispatch_mul_Scalar_method, self, other);
}

// -- reductions ------------------------------------------------------------

Tensor sparse_sum_kernel(const Tensor& self,
                         const std::optional<std::vector<int64_t>>& dim,
                         std::optional<DType> dtype) {
    return run_on_host(&tensorplay::detail::redispatch_sparse_sum_function, self, dim,
                       dtype);
}

Tensor _sparse_sum_kernel(const Tensor& self) {
    return run_on_host(&tensorplay::detail::redispatch__sparse_sum_function, self);
}

Tensor _sparse_sum_dtype_kernel(const Tensor& self, DType dtype) {
    return run_on_host(&tensorplay::detail::redispatch__sparse_sum_dtype_function, self,
                       dtype);
}

Tensor _sparse_sum_dim_kernel(const Tensor& self, const std::vector<int64_t>& dim) {
    return run_on_host(&tensorplay::detail::redispatch__sparse_sum_dim_function, self, dim);
}

Tensor _sparse_sum_dim_dtype_kernel(const Tensor& self, const std::vector<int64_t>& dim,
                                    DType dtype) {
    return run_on_host(&tensorplay::detail::redispatch__sparse_sum_dim_dtype_function,
                       self, dim, dtype);
}

Tensor _sparse_sum_backward_kernel(const Tensor& grad_output, const Tensor& self,
                                   const std::vector<int64_t>& dim) {
    return run_on_host(&tensorplay::detail::redispatch__sparse_sum_backward_function,
                       grad_output, self, dim);
}

// -- masking and construction ----------------------------------------------

Tensor sparse_mask_kernel(const Tensor& self, const Tensor& mask) {
    return run_on_host(&tensorplay::detail::redispatch_sparse_mask_method, self, mask);
}

Tensor sparse_coo_tensor_kernel(const Tensor& indices, const Tensor& values,
                                const std::optional<std::vector<int64_t>>& size,
                                bool is_coalesced) {
    return run_on_host(&tensorplay::detail::redispatch_sparse_coo_tensor_function,
                       indices, values, size, is_coalesced);
}

Tensor spdiags_kernel(const Tensor& diagonals, const Tensor& offsets,
                      const std::vector<int64_t>& shape,
                      std::optional<int64_t> layout) {
    return run_on_host(&tensorplay::detail::redispatch_spdiags_function, diagonals,
                       offsets, shape, layout);
}

Tensor _spdiags_kernel(const Tensor& diagonals, const Tensor& offsets,
                       const std::vector<int64_t>& shape,
                       std::optional<int64_t> layout) {
    return run_on_host(&tensorplay::detail::redispatch__spdiags_function, diagonals,
                       offsets, shape, layout);
}

} // namespace

// Operators whose every tensor operand is symmetric under the sparse
// layout: the sparse backend answers them directly.
TENSORPLAY_LIBRARY_IMPL(Sparse, NPUSparseKernels) {
    m.impl("to_dense", static_cast<sig::to_dense*>(&to_dense_kernel));
    m.impl("to_sparse", static_cast<sig::to_sparse*>(&to_sparse_kernel));
    m.impl("to_sparse_csr", static_cast<sig::to_sparse_csr*>(&to_sparse_csr_kernel));
    m.impl("_nnz", static_cast<sig::_nnz*>(&nnz_kernel));
    m.impl("coalesce", static_cast<sig::coalesce*>(&coalesce_kernel));
    m.impl("_coalesce", static_cast<sig::_coalesce*>(&_coalesce_kernel));
    m.impl("to_sparse.sparse_dim",
           static_cast<sig::to_sparse__sparse_dim*>(&to_sparse_sparse_dim_kernel));
    m.impl("_to_sparse.sparse_dim",
           static_cast<sig::_to_sparse__sparse_dim*>(&_to_sparse_sparse_dim_kernel));
    m.impl("to_sparse_csc", static_cast<sig::to_sparse_csc*>(&to_sparse_csc_kernel));
    m.impl("_to_sparse_csc", static_cast<sig::_to_sparse_csc*>(&_to_sparse_csc_kernel));
    m.impl("to_sparse_bsr", static_cast<sig::to_sparse_bsr*>(&to_sparse_bsr_kernel));
    m.impl("_to_sparse_bsr", static_cast<sig::_to_sparse_bsr*>(&_to_sparse_bsr_kernel));
    m.impl("to_sparse_bsc", static_cast<sig::to_sparse_bsc*>(&to_sparse_bsc_kernel));
    m.impl("_to_sparse_bsc", static_cast<sig::_to_sparse_bsc*>(&_to_sparse_bsc_kernel));
    m.impl("sparse_sum", static_cast<sig::sparse_sum*>(&sparse_sum_kernel));
    m.impl("_sparse_sum", static_cast<sig::_sparse_sum*>(&_sparse_sum_kernel));
    m.impl("_sparse_sum.dtype",
           static_cast<sig::_sparse_sum__dtype*>(&_sparse_sum_dtype_kernel));
    m.impl("_sparse_sum.dim", static_cast<sig::_sparse_sum__dim*>(&_sparse_sum_dim_kernel));
    m.impl("_sparse_sum.dim_dtype",
           static_cast<sig::_sparse_sum__dim_dtype*>(&_sparse_sum_dim_dtype_kernel));
    m.impl("sparse_add", static_cast<sig::sparse_add*>(&sparse_add_kernel));
    m.impl("sparse_mul", static_cast<sig::sparse_mul*>(&sparse_mul_kernel));
    m.impl("mul.Scalar", static_cast<sig::mul__Scalar*>(&sparse_mul_scalar_kernel));
}

// Operators that pair a sparse operand with a dense one, or that build a
// sparse answer from dense inputs, select the device backend; they share the
// same bodies because staging makes the operand layout irrelevant.
TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPUSparseDeviceKernels) {
    m.impl("sparse_coo_tensor",
           static_cast<sig::sparse_coo_tensor*>(&sparse_coo_tensor_kernel));
    m.impl("spdiags", static_cast<sig::spdiags*>(&spdiags_kernel));
    m.impl("_spdiags", static_cast<sig::_spdiags*>(&_spdiags_kernel));
    m.impl("sparse_mask", static_cast<sig::sparse_mask*>(&sparse_mask_kernel));
    m.impl("sparse_mm", static_cast<sig::sparse_mm*>(&sparse_mm_kernel));
    m.impl("_sparse_mm", static_cast<sig::_sparse_mm*>(&_sparse_mm_kernel));
    m.impl("_sparse_mm.reduce",
           static_cast<sig::_sparse_mm__reduce*>(&_sparse_mm_reduce_kernel));
    m.impl("smm", static_cast<sig::smm*>(&smm_kernel));
    m.impl("sparse_sampled_addmm",
           static_cast<sig::sparse_sampled_addmm*>(&sparse_sampled_addmm_kernel));
    m.impl("sparse_sampled_addmm.out",
           static_cast<sig::sparse_sampled_addmm__out*>(&sparse_sampled_addmm_out_kernel));
    m.impl("_sparse_addmm", static_cast<sig::_sparse_addmm*>(&_sparse_addmm_kernel));
    m.impl("sparse_mul", static_cast<sig::sparse_mul*>(&sparse_mul_kernel));
    m.impl("_sparse_sum_backward",
           static_cast<sig::_sparse_sum_backward*>(&_sparse_sum_backward_kernel));
    m.impl("to_sparse.sparse_dim",
           static_cast<sig::to_sparse__sparse_dim*>(&to_sparse_sparse_dim_kernel));
    m.impl("_to_sparse.sparse_dim",
           static_cast<sig::_to_sparse__sparse_dim*>(&_to_sparse_sparse_dim_kernel));
    m.impl("to_sparse_csc", static_cast<sig::to_sparse_csc*>(&to_sparse_csc_kernel));
    m.impl("_to_sparse_csc", static_cast<sig::_to_sparse_csc*>(&_to_sparse_csc_kernel));
    m.impl("to_sparse_bsr", static_cast<sig::to_sparse_bsr*>(&to_sparse_bsr_kernel));
    m.impl("_to_sparse_bsr", static_cast<sig::_to_sparse_bsr*>(&to_sparse_bsr_kernel));
    m.impl("to_sparse_bsc", static_cast<sig::to_sparse_bsc*>(&to_sparse_bsc_kernel));
    m.impl("_to_sparse_bsc", static_cast<sig::_to_sparse_bsc*>(&_to_sparse_bsc_kernel));
}

} // namespace npu
} // namespace tensorplay
