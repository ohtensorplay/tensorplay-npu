// Multi-layer recurrent networks as a device composition: the input-side
// gate projection is one matrix product over the whole sequence, the hidden
// side is one product per step, and each step folds the gates with the
// elementwise formulas.  Every primitive dispatches on its own operands, so
// the same body runs on the device.

#include <dlfcn.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include <acl/acl.h>
#include <aclnn/aclnn_base.h>

#include "AscendOpApi.h"
#include "AscendRuntime.h"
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

// 0 = LSTM (input, forget, cell, output gates), 1 = GRU (reset, update, new).
bool is_rnn_float(DType dtype) {
    return dtype == DType::Float32 || dtype == DType::Float64 || dtype == DType::Float16 ||
           dtype == DType::BFloat16;
}

Tensor gate_slice(const Tensor& gates, int64_t offset, int64_t width) {
    return ops::narrow(gates, 1, offset, width);
}

Tensor add_gate(const Tensor& a, const Tensor& b) {
    return ops::add(a, b, Scalar(1));
}

std::tuple<Tensor, Tensor, Tensor> rnn_compose(
        int kind, const Tensor& input, const std::vector<Tensor>& hx,
        const std::vector<Tensor>& params, bool has_biases, int64_t num_layers,
        double dropout_p, bool training, bool bidirectional, bool batch_first) {
    const int64_t L = num_layers;
    const int64_t dirs = bidirectional ? 2 : 1;
    const int64_t H = hx[0].size(-1);

    Tensor x = batch_first ? ops::transpose(input, 0, 1) : input;
    x = x.contiguous();
    const int64_t T = x.size(0);
    const int64_t N = x.size(1);

    std::vector<Tensor> hn_states(static_cast<size_t>(L * dirs));
    std::vector<Tensor> cn_states;
    if (kind == 0) cn_states.resize(static_cast<size_t>(L * dirs));

    size_t ppi = 0;
    auto param_at = [&]() -> const Tensor& { return params[ppi++]; };

    for (int64_t layer = 0; layer < L; ++layer) {
        std::vector<Tensor> dir_outs;
        dir_outs.reserve(static_cast<size_t>(dirs));
        for (int64_t dir = 0; dir < dirs; ++dir) {
            const int64_t state_idx = layer * dirs + dir;
            Tensor h = hx[0].select(0, state_idx).contiguous();
            Tensor c = kind == 0 ? hx[1].select(0, state_idx).contiguous() : Tensor();

            const Tensor& w_ih = param_at();
            const Tensor& w_hh = param_at();
            Tensor b_ih, b_hh;
            if (has_biases) {
                b_ih = param_at();
                b_hh = param_at();
                if (b_ih.numel() == 0) b_ih = Tensor();
                if (b_hh.numel() == 0) b_hh = Tensor();
            }

            // Input-side gates for the whole sequence in one product.
            Tensor x2d = ops::reshape(x, {T * N, x.size(2)});
            Tensor in_gates = ops::mm(x2d, ops::transpose(w_ih, 0, 1));
            if (b_ih.defined()) in_gates = add_gate(in_gates, b_ih);
            const Tensor w_hh_t = ops::transpose(w_hh, 0, 1);

            std::vector<Tensor> steps(static_cast<size_t>(T));
            for (int64_t step = 0; step < T; ++step) {
                const int64_t t = dir == 0 ? step : T - 1 - step;
                const Tensor ig = ops::narrow(in_gates, 0, t * N, N);
                Tensor hg = ops::mm(h, w_hh_t);

                if (kind == 0) {
                    // The renderer folds the hidden bias into every gate.
                    if (b_hh.defined()) hg = add_gate(hg, b_hh);
                    Tensor i_ = ops::sigmoid(add_gate(gate_slice(ig, 0, H), gate_slice(hg, 0, H)));
                    Tensor f_ = ops::sigmoid(add_gate(gate_slice(ig, H, H), gate_slice(hg, H, H)));
                    Tensor g_ = ops::tanh(add_gate(gate_slice(ig, 2 * H, H), gate_slice(hg, 2 * H, H)));
                    Tensor o_ = ops::sigmoid(add_gate(gate_slice(ig, 3 * H, H), gate_slice(hg, 3 * H, H)));
                    c = add_gate(ops::mul(f_, c), ops::mul(i_, g_));
                    h = ops::mul(o_, ops::tanh(c));
                } else if (kind == 1) {
                    Tensor b_r, b_z, b_n;
                    if (b_hh.defined()) {
                        b_r = ops::narrow(b_hh, 0, 0, H);
                        b_z = ops::narrow(b_hh, 0, H, H);
                        b_n = ops::narrow(b_hh, 0, 2 * H, H);
                    }
                    Tensor hg_r = gate_slice(hg, 0, H);
                    Tensor hg_z = gate_slice(hg, H, H);
                    Tensor hg_n = gate_slice(hg, 2 * H, H);
                    Tensor r_ = ops::sigmoid(
                        add_gate(gate_slice(ig, 0, H), b_r.defined() ? add_gate(b_r, hg_r) : hg_r));
                    Tensor z_ = ops::sigmoid(
                        add_gate(gate_slice(ig, H, H), b_z.defined() ? add_gate(b_z, hg_z) : hg_z));
                    Tensor hn_lin = b_n.defined() ? add_gate(hg_n, b_n) : hg_n;
                    Tensor n_ = ops::tanh(
                        add_gate(gate_slice(ig, 2 * H, H), ops::mul(r_, hn_lin)));
                    Tensor one_minus_z = ops::add(ops::neg(z_), Scalar(1), Scalar(1));
                    h = add_gate(ops::mul(one_minus_z, n_), ops::mul(z_, h));
                } else {
                    // Vanilla recurrent layer: one affine map per step,
                    // followed by the layer's activation.  The hidden bias
                    // joins the pre-activation.
                    Tensor pre = add_gate(ig, hg);
                    if (b_hh.defined()) pre = add_gate(pre, b_hh);
                    h = (kind == 2) ? ops::tanh(pre) : ops::relu(pre);
                }
                steps[static_cast<size_t>(t)] = h;
            }

            dir_outs.push_back(ops::stack(steps, 0));
            hn_states[static_cast<size_t>(state_idx)] = h;
            if (kind == 0) cn_states[static_cast<size_t>(state_idx)] = c;
        }
        x = dirs == 1 ? dir_outs[0] : ops::cat(dir_outs, 2);
        // Dropout separates every layer but the last.
        if (dropout_p != 0 && training && layer < L - 1) x = ops::dropout(x, dropout_p, true);
    }

    Tensor y = batch_first ? ops::transpose(x, 0, 1).contiguous() : x;
    Tensor hn = ops::stack(hn_states, 0);
    Tensor cn = kind == 0 ? ops::stack(cn_states, 0) : Tensor();
    return {y, hn, cn};
}

bool composable(int kind, const Tensor& input, const std::vector<Tensor>& hx,
                const std::vector<Tensor>& params, int64_t num_layers) {
    if (!input.device().is_privateuse1() || input.dim() != 3 || input.numel() == 0 ||
        num_layers < 1 || hx.empty() || params.empty()) {
        return false;
    }
    if (hx.size() != (kind == 0 ? 2u : 1u)) return false;
    if (!is_rnn_float(input.dtype())) return false;
    for (const Tensor& t : hx) {
        if (!t.device().is_privateuse1() || !is_rnn_float(t.dtype()) ||
            t.dtype() != input.dtype() || t.dim() != 3) {
            return false;
        }
    }
    for (const Tensor& t : params) {
        if (!t.device().is_privateuse1() || !is_rnn_float(t.dtype()) ||
            t.dtype() != input.dtype()) {
            return false;
        }
    }
    return true;
}

std::tuple<Tensor, Tensor> gru_kernel(const Tensor& input, const std::vector<Tensor>& hx,
                                      const std::vector<Tensor>& params, bool has_biases,
                                      int64_t num_layers, double dropout_p, bool training,
                                      bool bidirectional, bool batch_first) {
    auto host = [&] {
        return cpu_fallback::Kernel<"gru", sig::gru>::call(
            input, hx, params, has_biases, num_layers, dropout_p, training, bidirectional,
            batch_first);
    };
    if (!composable(1, input, hx, params, num_layers)) return host();
    auto r = rnn_compose(1, input, hx, params, has_biases, num_layers, dropout_p, training,
                         bidirectional, batch_first);
    return {std::get<0>(r), std::get<1>(r)};
}

std::tuple<Tensor, Tensor, Tensor> lstm_kernel(const Tensor& input,
                                               const std::vector<Tensor>& hx,
                                               const std::vector<Tensor>& params,
                                               bool has_biases, int64_t num_layers,
                                               double dropout_p, bool training,
                                               bool bidirectional, bool batch_first) {
    auto host = [&] {
        return cpu_fallback::Kernel<"lstm", sig::lstm>::call(
            input, hx, params, has_biases, num_layers, dropout_p, training, bidirectional,
            batch_first);
    };
    if (!composable(0, input, hx, params, num_layers)) return host();
    return rnn_compose(0, input, hx, params, has_biases, num_layers, dropout_p, training,
                       bidirectional, batch_first);
}

// A vanilla recurrent layer reuses the same composition with the plain
// activation folded into the sequence loop.
std::tuple<Tensor, Tensor> rnn_tanh_kernel(const Tensor& input, const std::vector<Tensor>& hx,
                                           const std::vector<Tensor>& params, bool has_biases,
                                           int64_t num_layers, double dropout_p, bool training,
                                           bool bidirectional, bool batch_first) {
    auto host = [&] {
        return cpu_fallback::Kernel<"rnn_tanh", sig::rnn_tanh>::call(
            input, hx, params, has_biases, num_layers, dropout_p, training, bidirectional,
            batch_first);
    };
    if (!composable(2, input, hx, params, num_layers)) return host();
    auto r = rnn_compose(2, input, hx, params, has_biases, num_layers, dropout_p, training,
                         bidirectional, batch_first);
    return {std::get<0>(r), std::get<1>(r)};
}

std::tuple<Tensor, Tensor> rnn_relu_kernel(const Tensor& input, const std::vector<Tensor>& hx,
                                           const std::vector<Tensor>& params, bool has_biases,
                                           int64_t num_layers, double dropout_p, bool training,
                                           bool bidirectional, bool batch_first) {
    auto host = [&] {
        return cpu_fallback::Kernel<"rnn_relu", sig::rnn_relu>::call(
            input, hx, params, has_biases, num_layers, dropout_p, training, bidirectional,
            batch_first);
    };
    if (!composable(3, input, hx, params, num_layers)) return host();
    auto r = rnn_compose(3, input, hx, params, has_biases, num_layers, dropout_p, training,
                         bidirectional, batch_first);
    return {std::get<0>(r), std::get<1>(r)};
}

// -- fused LSTM cell (aclnnThnnFusedLstmCell + Backward) ---------------------

std::tuple<Tensor, Tensor, Tensor> thnn_fused_lstm_cell_kernel(
    const Tensor& input_gates, const Tensor& hidden_gates, const Tensor& cx,
    const std::optional<Tensor>& input_bias, const std::optional<Tensor>& hidden_bias) {
    static const OpApi api("aclnnThnnFusedLstmCell");
    if (!input_gates.device().is_privateuse1() || !cx.device().is_privateuse1() ||
        !is_native_float(input_gates.dtype()) || cx.dtype() != input_gates.dtype() ||
        input_gates.dim() != 2 || cx.dim() != 2 || input_gates.size(1) != 4 * cx.size(1) ||
        !api.valid()) {
        return cpu_fallback::Kernel<"_thnn_fused_lstm_cell", sig::_thnn_fused_lstm_cell>::call(
            input_gates, hidden_gates, cx, input_bias, hidden_bias);
    }
    const int dev = index_of(input_gates.device());
    const DType dtype = input_gates.dtype();
    const Tensor ig = input_gates.is_contiguous() ? input_gates : contiguous_on_device(input_gates);
    Tensor hg;
    if (hidden_gates.defined() && hidden_gates.numel() > 0) {
        hg = hidden_gates.is_contiguous() ? hidden_gates : contiguous_on_device(hidden_gates);
    } else {
        hg = Tensor::zeros(ig.sizes().vec(), dtype, ig.device());
    }
    const Tensor cx_c = cx.is_contiguous() ? cx : contiguous_on_device(cx);
    Tensor hy = empty_on(cx_c.sizes().vec(), dtype, dev);
    Tensor cy = empty_on(cx_c.sizes().vec(), dtype, dev);
    Tensor ws = empty_on(ig.sizes().vec(), dtype, dev);
    AclArgs args;
    const AclTensorRef igr = args.tensor(ig);
    const AclTensorRef hgr = args.tensor(hg);
    const AclTensorRef cxr = args.tensor(cx_c);
    const AclMaybeTensorRef ibr = args.maybe_tensor(input_bias);
    const AclMaybeTensorRef hbr = args.maybe_tensor(hidden_bias);
    const AclTensorRef hyr = args.tensor(hy);
    const AclTensorRef cyr = args.tensor(cy);
    const AclTensorRef wsr = args.tensor(ws);
    api.run(dev, igr, hgr, cxr, ibr, hbr, hyr, cyr, wsr);
    return {hy, cy, ws};
}

std::tuple<Tensor, Tensor, Tensor> thnn_fused_lstm_cell_backward_kernel(
    const std::optional<Tensor>& grad_hy, const std::optional<Tensor>& grad_cy,
    const Tensor& cx, const Tensor& cy, const Tensor& workspace, bool has_bias) {
    static const OpApi api("aclnnThnnFusedLstmCellBackward");
    if (!cx.device().is_privateuse1() || !cy.device().is_privateuse1() ||
        !workspace.device().is_privateuse1() || !is_native_float(cx.dtype()) ||
        !api.valid()) {
        return cpu_fallback::Kernel<"_thnn_fused_lstm_cell_backward_impl",
                                    sig::_thnn_fused_lstm_cell_backward_impl>::call(
            grad_hy, grad_cy, cx, cy, workspace, has_bias);
    }
    const int dev = index_of(cx.device());
    const DType dtype = cx.dtype();
    const Tensor cx_c = cx.is_contiguous() ? cx : contiguous_on_device(cx);
    const Tensor cy_c = cy.is_contiguous() ? cy : contiguous_on_device(cy);
    const Tensor ws_c = workspace.is_contiguous() ? workspace : contiguous_on_device(workspace);
    std::optional<Tensor> ghy_c;
    if (grad_hy.has_value() && grad_hy->defined()) {
        ghy_c = grad_hy->is_contiguous() ? *grad_hy : contiguous_on_device(*grad_hy);
    }
    std::optional<Tensor> gcy_c;
    if (grad_cy.has_value() && grad_cy->defined()) {
        gcy_c = grad_cy->is_contiguous() ? *grad_cy : contiguous_on_device(*grad_cy);
    }
    Tensor d_gates = empty_on(ws_c.sizes().vec(), dtype, dev);
    Tensor d_cx = empty_on(cx_c.sizes().vec(), dtype, dev);
    Tensor d_bias = has_bias ? empty_on({ws_c.size(1)}, dtype, dev) : Tensor();
    AclArgs args;
    const AclMaybeTensorRef ghyr = args.maybe_tensor(ghy_c);
    const AclMaybeTensorRef gcyr = args.maybe_tensor(gcy_c);
    const AclTensorRef cxr = args.tensor(cx_c);
    const AclTensorRef cyr = args.tensor(cy_c);
    const AclTensorRef wsr = args.tensor(ws_c);
    const AclTensorRef dgr = args.tensor(d_gates);
    const AclTensorRef dcxr = args.tensor(d_cx);
    const AclTensorRef dbr = has_bias ? args.tensor(d_bias) : AclTensorRef{};
    api.run(dev, ghyr, gcyr, cxr, cyr, wsr, has_bias, dgr, dcxr, dbr);
    return {d_gates, d_cx, has_bias ? d_bias : Tensor()};
}

// -- single-layer unidirectional aclnnLSTM + aclnnLstmBackward ---------------

aclDataType acl_dtype_from_code(int dtype_code) {
    switch (dtype_code) {
        case 0: return ACL_FLOAT;
        case 1: return ACL_FLOAT16;
        case 2: return ACL_BF16;
        default: return ACL_DT_UNDEFINED;
    }
}

aclTensor* make_contig_acl_tensor(void* ptr, const int64_t* shape, int64_t ndim,
                                  aclDataType dt, std::vector<aclTensor*>* owned) {
    if (ptr == nullptr) return nullptr;
    std::vector<int64_t> strides(static_cast<size_t>(ndim), 1);
    int64_t total = 1;
    for (int64_t i = ndim - 1; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = total;
        total *= shape[i];
    }
    const aclFormat fmt = (ndim == 3) ? ACL_FORMAT_NCL : ACL_FORMAT_ND;
    aclTensor* t = aclCreateTensor(shape, static_cast<uint64_t>(ndim), dt, strides.data(), 0,
                                   fmt, shape, static_cast<uint64_t>(ndim), ptr);
    TP_CHECK(t != nullptr, "aclCreateTensor returned null");
    if (owned != nullptr) owned->push_back(t);
    return t;
}

aclTensorList* make_acl_tensor_list(const std::vector<aclTensor*>& items,
                                    std::vector<aclTensorList*>& owned_lists) {
    aclTensorList* list = aclCreateTensorList(items.data(), static_cast<uint64_t>(items.size()));
    TP_CHECK(list != nullptr, "aclCreateTensorList returned null");
    owned_lists.push_back(list);
    return list;
}

struct AclRawCleanup {
    std::vector<aclTensor*> tensors;
    std::vector<aclTensorList*> lists;
    aclBoolArray* bool_arr = nullptr;
    ~AclRawCleanup() {
        if (bool_arr) aclDestroyBoolArray(bool_arr);
        // aclDestroyTensorList destroys the list and its element aclTensors.
        for (aclTensorList* l : lists) aclDestroyTensorList(l);
        for (aclTensor* t : tensors) aclDestroyTensor(t);
    }
};

}  // namespace

extern "C" {

int tp_npu_aclnn_lstm_available() {
    static const int avail = []() -> int {
        void* f1 = dlsym(RTLD_DEFAULT, "aclnnLSTMGetWorkspaceSize");
        void* f2 = dlsym(RTLD_DEFAULT, "aclnnLSTM");
        void* f3 = dlsym(RTLD_DEFAULT, "aclnnLstmBackwardGetWorkspaceSize");
        void* f4 = dlsym(RTLD_DEFAULT, "aclnnLstmBackward");
        return (f1 && f2 && f3 && f4) ? 1 : 0;
    }();
    return avail;
}

// Single-layer unidirectional aclnnLSTM forward (batchFirst=false, [T, B, D] -> [T, B, H]).
int tp_npu_aclnn_lstm_layer_fwd(
    int dev, int dtype_code, int64_t T, int64_t B, int64_t D, int64_t H,
    int has_bias, int train,
    void* x_ptr, void* h0_ptr, void* c0_ptr,
    void* w_ih_ptr, void* w_hh_ptr, void* b_ih_ptr, void* b_hh_ptr,
    void* y_ptr, void* hy_ptr, void* cy_ptr,
    void* i_ptr, void* j_ptr, void* f_ptr, void* o_ptr,
    void* h_ptr, void* c_ptr, void* tanhc_ptr) {
    try {
        using WsFn = aclnnStatus (*)(
            const aclTensor*, const aclTensorList*, const aclTensorList*, const aclTensor*,
            bool, int64_t, double, bool, bool, bool,
            aclTensor*, aclTensor*, aclTensor*,
            aclTensorList*, aclTensorList*, aclTensorList*, aclTensorList*,
            aclTensorList*, aclTensorList*, aclTensorList*,
            uint64_t*, aclOpExecutor**);
        using RunFn = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
        static const auto ws_fn = reinterpret_cast<WsFn>(dlsym(RTLD_DEFAULT, "aclnnLSTMGetWorkspaceSize"));
        static const auto run_fn = reinterpret_cast<RunFn>(dlsym(RTLD_DEFAULT, "aclnnLSTM"));
        if (!ws_fn || !run_fn) return -1;

        const aclDataType dt = acl_dtype_from_code(dtype_code);
        if (dt == ACL_DT_UNDEFINED) return -2;

        DeviceGuard dg(dev);
        flush_launches(dev);
        AclRawCleanup guard;

        const int64_t x_shape[3] = {T, B, D};
        const int64_t y_shape[3] = {T, B, H};
        const int64_t hc_shape[3] = {1, B, H};
        const int64_t wih_shape[2] = {4 * H, D};
        const int64_t whh_shape[2] = {4 * H, H};
        const int64_t b_shape[1] = {4 * H};

        aclTensor* x_t = make_contig_acl_tensor(x_ptr, x_shape, 3, dt, &guard.tensors);
        aclTensor* h0_t = make_contig_acl_tensor(h0_ptr, hc_shape, 3, dt, nullptr);
        aclTensor* c0_t = make_contig_acl_tensor(c0_ptr, hc_shape, 3, dt, nullptr);
        std::vector<aclTensor*> params_v = {
            make_contig_acl_tensor(w_ih_ptr, wih_shape, 2, dt, nullptr),
            make_contig_acl_tensor(w_hh_ptr, whh_shape, 2, dt, nullptr),
        };
        if (has_bias) {
            params_v.push_back(make_contig_acl_tensor(b_ih_ptr, b_shape, 1, dt, nullptr));
            params_v.push_back(make_contig_acl_tensor(b_hh_ptr, b_shape, 1, dt, nullptr));
        }
        aclTensorList* params_l = make_acl_tensor_list(params_v, guard.lists);
        aclTensorList* hx_l = make_acl_tensor_list({h0_t, c0_t}, guard.lists);

        aclTensor* y_t = make_contig_acl_tensor(y_ptr, y_shape, 3, dt, &guard.tensors);
        aclTensor* hy_t = make_contig_acl_tensor(hy_ptr, hc_shape, 3, dt, &guard.tensors);
        aclTensor* cy_t = make_contig_acl_tensor(cy_ptr, hc_shape, 3, dt, &guard.tensors);

        aclTensorList* i_l = make_acl_tensor_list({make_contig_acl_tensor(i_ptr, y_shape, 3, dt, nullptr)}, guard.lists);
        aclTensorList* j_l = make_acl_tensor_list({make_contig_acl_tensor(j_ptr, y_shape, 3, dt, nullptr)}, guard.lists);
        aclTensorList* f_l = make_acl_tensor_list({make_contig_acl_tensor(f_ptr, y_shape, 3, dt, nullptr)}, guard.lists);
        aclTensorList* o_l = make_acl_tensor_list({make_contig_acl_tensor(o_ptr, y_shape, 3, dt, nullptr)}, guard.lists);
        aclTensorList* h_l = make_acl_tensor_list({make_contig_acl_tensor(h_ptr, y_shape, 3, dt, nullptr)}, guard.lists);
        aclTensorList* c_l = make_acl_tensor_list({make_contig_acl_tensor(c_ptr, y_shape, 3, dt, nullptr)}, guard.lists);
        aclTensorList* tc_l = make_acl_tensor_list({make_contig_acl_tensor(tanhc_ptr, y_shape, 3, dt, nullptr)}, guard.lists);

        uint64_t ws_size = 0;
        aclOpExecutor* exec = nullptr;
        aclnnStatus st = ws_fn(x_t, params_l, hx_l, nullptr, has_bias != 0, 1, 0.0,
                               train != 0, false, false,
                               y_t, hy_t, cy_t, i_l, j_l, f_l, o_l, h_l, c_l, tc_l,
                               &ws_size, &exec);
        if (st != ACL_SUCCESS) return static_cast<int>(st);
        Tensor ws_buf;
        void* ws_ptr = nullptr;
        if (ws_size > 0) {
            ws_buf = empty_on({static_cast<int64_t>(ws_size)}, DType::UInt8, dev);
            ws_ptr = ws_buf.data_ptr();
        }
        st = run_fn(ws_ptr, ws_size, exec, current_stream(dev));
        return static_cast<int>(st);
    } catch (...) {
        return -99;
    }
}

// Single-layer unidirectional aclnnLstmBackward (batchFirst=false).
int tp_npu_aclnn_lstm_layer_bwd(
    int dev, int dtype_code, int64_t T, int64_t B, int64_t D, int64_t H,
    int has_bias,
    void* x_ptr, void* h0_ptr, void* c0_ptr,
    void* w_ih_ptr, void* w_hh_ptr, void* b_ih_ptr, void* b_hh_ptr,
    void* dy_ptr, void* dh_ptr, void* dc_ptr,
    void* i_ptr, void* j_ptr, void* f_ptr, void* o_ptr,
    void* h_ptr, void* c_ptr, void* tanhc_ptr,
    void* dx_ptr, void* dh0_ptr, void* dc0_ptr,
    void* dw_ih_ptr, void* dw_hh_ptr, void* db_ih_ptr, void* db_hh_ptr) {
    try {
        using WsFn = aclnnStatus (*)(
            const aclTensor*, const aclTensorList*, const aclTensorList*,
            const aclTensor*, const aclTensor*, const aclTensor*,
            const aclTensorList*, const aclTensorList*, const aclTensorList*,
            const aclTensorList*, const aclTensorList*, const aclTensorList*,
            const aclTensorList*, const aclTensor*,
            bool, int64_t, double, bool, bool, bool,
            const aclBoolArray*,
            aclTensor*, aclTensor*, aclTensor*, aclTensorList*,
            uint64_t*, aclOpExecutor**);
        using RunFn = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
        static const auto ws_fn = reinterpret_cast<WsFn>(dlsym(RTLD_DEFAULT, "aclnnLstmBackwardGetWorkspaceSize"));
        static const auto run_fn = reinterpret_cast<RunFn>(dlsym(RTLD_DEFAULT, "aclnnLstmBackward"));
        if (!ws_fn || !run_fn) return -1;

        const aclDataType dt = acl_dtype_from_code(dtype_code);
        if (dt == ACL_DT_UNDEFINED) return -2;

        DeviceGuard dg(dev);
        flush_launches(dev);
        AclRawCleanup guard;

        const int64_t x_shape[3] = {T, B, D};
        const int64_t y_shape[3] = {T, B, H};
        const int64_t hc_shape[3] = {1, B, H};
        const int64_t wih_shape[2] = {4 * H, D};
        const int64_t whh_shape[2] = {4 * H, H};
        const int64_t b_shape[1] = {4 * H};

        aclTensor* x_t = make_contig_acl_tensor(x_ptr, x_shape, 3, dt, &guard.tensors);
        aclTensor* h0_t = make_contig_acl_tensor(h0_ptr, hc_shape, 3, dt, nullptr);
        aclTensor* c0_t = make_contig_acl_tensor(c0_ptr, hc_shape, 3, dt, nullptr);
        std::vector<aclTensor*> params_v = {
            make_contig_acl_tensor(w_ih_ptr, wih_shape, 2, dt, nullptr),
            make_contig_acl_tensor(w_hh_ptr, whh_shape, 2, dt, nullptr),
        };
        std::vector<aclTensor*> dparams_v = {
            make_contig_acl_tensor(dw_ih_ptr, wih_shape, 2, dt, nullptr),
            make_contig_acl_tensor(dw_hh_ptr, whh_shape, 2, dt, nullptr),
        };
        if (has_bias) {
            params_v.push_back(make_contig_acl_tensor(b_ih_ptr, b_shape, 1, dt, nullptr));
            params_v.push_back(make_contig_acl_tensor(b_hh_ptr, b_shape, 1, dt, nullptr));
            dparams_v.push_back(make_contig_acl_tensor(db_ih_ptr, b_shape, 1, dt, nullptr));
            dparams_v.push_back(make_contig_acl_tensor(db_hh_ptr, b_shape, 1, dt, nullptr));
        }
        aclTensorList* params_l = make_acl_tensor_list(params_v, guard.lists);
        aclTensorList* hx_l = make_acl_tensor_list({h0_t, c0_t}, guard.lists);

        aclTensor* dy_t = make_contig_acl_tensor(dy_ptr, y_shape, 3, dt, &guard.tensors);
        aclTensor* dh_t = make_contig_acl_tensor(dh_ptr, hc_shape, 3, dt, &guard.tensors);
        aclTensor* dc_t = make_contig_acl_tensor(dc_ptr, hc_shape, 3, dt, &guard.tensors);

        aclTensorList* i_l = make_acl_tensor_list({make_contig_acl_tensor(i_ptr, y_shape, 3, dt, nullptr)}, guard.lists);
        aclTensorList* j_l = make_acl_tensor_list({make_contig_acl_tensor(j_ptr, y_shape, 3, dt, nullptr)}, guard.lists);
        aclTensorList* f_l = make_acl_tensor_list({make_contig_acl_tensor(f_ptr, y_shape, 3, dt, nullptr)}, guard.lists);
        aclTensorList* o_l = make_acl_tensor_list({make_contig_acl_tensor(o_ptr, y_shape, 3, dt, nullptr)}, guard.lists);
        aclTensorList* h_l = make_acl_tensor_list({make_contig_acl_tensor(h_ptr, y_shape, 3, dt, nullptr)}, guard.lists);
        aclTensorList* c_l = make_acl_tensor_list({make_contig_acl_tensor(c_ptr, y_shape, 3, dt, nullptr)}, guard.lists);
        aclTensorList* tc_l = make_acl_tensor_list({make_contig_acl_tensor(tanhc_ptr, y_shape, 3, dt, nullptr)}, guard.lists);

        aclTensor* dx_t = make_contig_acl_tensor(dx_ptr, x_shape, 3, dt, &guard.tensors);
        aclTensor* dh0_t = make_contig_acl_tensor(dh0_ptr, hc_shape, 3, dt, &guard.tensors);
        aclTensor* dc0_t = make_contig_acl_tensor(dc0_ptr, hc_shape, 3, dt, &guard.tensors);
        aclTensorList* dparams_l = make_acl_tensor_list(dparams_v, guard.lists);

        const bool mask_vals[4] = {dx_ptr != nullptr, dh0_ptr != nullptr, dc0_ptr != nullptr, true};
        guard.bool_arr = aclCreateBoolArray(mask_vals, 4);

        uint64_t ws_size = 0;
        aclOpExecutor* exec = nullptr;
        aclnnStatus st = ws_fn(x_t, hx_l, params_l, dy_t, dh_t, dc_t,
                               i_l, j_l, f_l, o_l, h_l, c_l, tc_l, nullptr,
                               has_bias != 0, 1, 0.0, true, false, false,
                               guard.bool_arr, dx_t, dh0_t, dc0_t, dparams_l,
                               &ws_size, &exec);
        if (st != ACL_SUCCESS) return static_cast<int>(st);
        Tensor ws_buf;
        void* ws_ptr = nullptr;
        if (ws_size > 0) {
            ws_buf = empty_on({static_cast<int64_t>(ws_size)}, DType::UInt8, dev);
            ws_ptr = ws_buf.data_ptr();
        }
        st = run_fn(ws_ptr, ws_size, exec, current_stream(dev));
        return static_cast<int>(st);
    } catch (...) {
        return -99;
    }
}

}  // extern "C"

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPURNNKernels) {
    m.impl("gru", static_cast<sig::gru*>(&gru_kernel));
    m.impl("lstm", static_cast<sig::lstm*>(&lstm_kernel));
    m.impl("rnn_relu", static_cast<sig::rnn_relu*>(&rnn_relu_kernel));
    m.impl("rnn_tanh", static_cast<sig::rnn_tanh*>(&rnn_tanh_kernel));
    m.impl("_thnn_fused_lstm_cell",
           static_cast<sig::_thnn_fused_lstm_cell*>(&thnn_fused_lstm_cell_kernel));
    m.impl("_thnn_fused_lstm_cell_backward_impl",
           static_cast<sig::_thnn_fused_lstm_cell_backward_impl*>(
               &thnn_fused_lstm_cell_backward_kernel));
}

}  // namespace npu
}  // namespace tensorplay