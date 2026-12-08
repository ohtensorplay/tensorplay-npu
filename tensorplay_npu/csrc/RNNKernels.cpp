// Multi-layer recurrent networks as a device composition: the input-side
// gate projection is one matrix product over the whole sequence, the hidden
// side is one product per step, and each step folds the gates with the
// elementwise formulas.  Every primitive dispatches on its own operands, so
// the same body runs on the device.

#include <optional>
#include <tuple>
#include <vector>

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

}  // namespace

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, NPURNNKernels) {
    m.impl("gru", static_cast<sig::gru*>(&gru_kernel));
    m.impl("lstm", static_cast<sig::lstm*>(&lstm_kernel));
    m.impl("rnn_relu", static_cast<sig::rnn_relu*>(&rnn_relu_kernel));
    m.impl("rnn_tanh", static_cast<sig::rnn_tanh*>(&rnn_tanh_kernel));
}

}  // namespace npu
}  // namespace tensorplay