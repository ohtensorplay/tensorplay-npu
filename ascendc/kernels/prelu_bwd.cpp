// Fused PReLU backward: one pass over the operand produces both gradients.
//
// The operator contract keeps the slope's gradient in the broadcast shape of the
// three operands -- it is not reduced to the slope shape here, so the sum over
// the axes that broadcast the slope stays with the caller, so both gradients
// come out dense: this kernel is the elementwise pair, one launch for what used
// to be five passes.  The caller hands it a dense operand whose slope
// broadcasts along axis 1, which makes the channels contiguous runs of
// ``perChannel`` elements and lets one core take whole channels.
//
// Copies go through ``DataCopyPad`` so a run length need not be a multiple of
// the 32-byte block, while the local tensors keep their bases 32-byte aligned.

#include "kernel_operator.h"

constexpr int32_t kBufferNum = 2;
constexpr int32_t kTile = 256;
// Vector reads and writes address in 32-byte units, so the three working
// regions sit at aligned offsets even when the run length is odd.
constexpr uint32_t kAlign = 8;

__aicore__ inline uint32_t align_up(uint32_t value) { return (value + kAlign - 1) / kAlign * kAlign; }

class PreluBackward {
public:
    __aicore__ inline PreluBackward() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR g, GM_ADDR w, GM_ADDR dx, GM_ADDR dw,
                                uint32_t channels, uint32_t perChannel, uint32_t runs)
    {
        this->perChannel = perChannel;
        this->channels = channels;
        // A run is one (sample, channel) pair: the slope axis is contiguous only
        // inside a sample, so a flat pass over the whole operand walks runs and
        // maps each back to its slope.
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t perBlock = (runs + blockNum - 1) / blockNum;
        this->firstChannel = blockIdx * perBlock;
        this->channelCount =
            (this->firstChannel >= runs)
                ? 0
                : ((this->firstChannel + perBlock > runs) ? (runs - this->firstChannel) : perBlock);
        const uint64_t begin = static_cast<uint64_t>(this->firstChannel) * perChannel;
        const uint64_t span = static_cast<uint64_t>(this->channelCount) * perChannel;
        xGm.SetGlobalBuffer((__gm__ float*)x + begin, span);
        gGm.SetGlobalBuffer((__gm__ float*)g + begin, span);
        dxGm.SetGlobalBuffer((__gm__ float*)dx + begin, span);
        wGm.SetGlobalBuffer((__gm__ float*)w, channels);
        dwGm.SetGlobalBuffer((__gm__ float*)dw + begin, span);

        const uint32_t tile = perChannel < static_cast<uint32_t>(kTile)
                                  ? perChannel
                                  : static_cast<uint32_t>(kTile);
        this->tile = tile;
        this->stride = align_up(tile);
        if (this->channelCount > 0 && tile > 0) {
            pipe.InitBuffer(xQueue, kBufferNum, this->stride * sizeof(float));
            pipe.InitBuffer(gQueue, kBufferNum, this->stride * sizeof(float));
            pipe.InitBuffer(dxQueue, kBufferNum, this->stride * sizeof(float));
            pipe.InitBuffer(workBuf, 4 * this->stride * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        if (this->channelCount == 0 || this->tile == 0) return;
        const uint32_t stride = this->stride;
        // A branch-free form: step is 1 where the input is positive, 0 elsewhere,
        // built from clamping a scaled copy, so no element compare or select is
        // involved and both gradients come out of plain vector arithmetic.
        AscendC::LocalTensor<float> step = workBuf.Get<float>();
        AscendC::LocalTensor<float> masked = step[stride];
        AscendC::LocalTensor<float> factor = masked[stride];
        AscendC::LocalTensor<float> temp = factor[stride];

        const uint32_t rounds = (this->perChannel + this->tile - 1) / this->tile;
        for (uint32_t c = 0; c < this->channelCount; ++c) {
            const uint32_t run = this->firstChannel + c;
            const uint32_t channel = run % this->channels;
            const float slope = wGm.GetValue(channel);
            const uint64_t base = static_cast<uint64_t>(c) * this->perChannel;
            for (uint32_t i = 0; i < rounds; ++i) {
                const uint32_t len = (i == rounds - 1) ? (this->perChannel - i * this->tile)
                                                       : this->tile;
                const uint64_t at = base + static_cast<uint64_t>(i) * this->tile;

                const AscendC::DataCopyExtParams copyIn{
                    static_cast<uint16_t>(1), static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
                const AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};
                AscendC::LocalTensor<float> xLocal = xQueue.AllocTensor<float>();
                AscendC::LocalTensor<float> gLocal = gQueue.AllocTensor<float>();
                AscendC::DataCopyPad(xLocal, xGm[at], copyIn, pad);
                AscendC::DataCopyPad(gLocal, gGm[at], copyIn, pad);
                xQueue.EnQue(xLocal);
                gQueue.EnQue(gLocal);
                AscendC::LocalTensor<float> xv = xQueue.DeQue<float>();
                AscendC::LocalTensor<float> gv = gQueue.DeQue<float>();

                // step = clamp(x * big, 0, 1)
                AscendC::Muls(step, xv, 1.0e30f, len);
                AscendC::Maxs(step, step, static_cast<float>(0.0f), len);
                AscendC::Mins(step, step, static_cast<float>(1.0f), len);
                // factor = slope + step * (1 - slope), which is 1 above zero
                AscendC::Muls(factor, step, static_cast<float>(1.0f) - slope, len);
                AscendC::Adds(factor, factor, slope, len);
                // dx = factor * g
                AscendC::Mul(factor, gv, factor, len);
                // dw = x * g, kept only where the input is not positive
                AscendC::Mul(masked, xv, gv, len);
                AscendC::Muls(temp, step, static_cast<float>(-1.0f), len);
                AscendC::Adds(temp, temp, static_cast<float>(1.0f), len);
                AscendC::Mul(masked, masked, temp, len);

                const AscendC::DataCopyExtParams copyOut{
                    static_cast<uint16_t>(1), static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
                AscendC::LocalTensor<float> outLocal = dxQueue.AllocTensor<float>();
                AscendC::Adds(outLocal, factor, static_cast<float>(0.0f), len);
                dxQueue.EnQue(outLocal);
                AscendC::LocalTensor<float> res = dxQueue.DeQue<float>();
                AscendC::DataCopyPad(dxGm[at], res, copyOut);
                dxQueue.FreeTensor(res);
                AscendC::LocalTensor<float> dwLocal = dxQueue.AllocTensor<float>();
                AscendC::Adds(dwLocal, masked, static_cast<float>(0.0f), len);
                dxQueue.EnQue(dwLocal);
                AscendC::LocalTensor<float> dwRes = dxQueue.DeQue<float>();
                AscendC::DataCopyPad(dwGm[at], dwRes, copyOut);
                dxQueue.FreeTensor(dwRes);
                xQueue.FreeTensor(xv);
                gQueue.FreeTensor(gv);
            }
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> xQueue;
    AscendC::TQue<AscendC::TPosition::VECIN, kBufferNum> gQueue;
    AscendC::TQue<AscendC::TPosition::VECOUT, kBufferNum> dxQueue;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf;
    AscendC::GlobalTensor<float> xGm;
    AscendC::GlobalTensor<float> gGm;
    AscendC::GlobalTensor<float> wGm;
    AscendC::GlobalTensor<float> dxGm;
    AscendC::GlobalTensor<float> dwGm;
    uint32_t channels = 0;
    uint32_t perChannel = 0;
    uint32_t tile = 0;
    uint32_t stride = 0;
    uint32_t firstChannel = 0;
    uint32_t channelCount = 0;
};

extern "C" __global__ __aicore__ void tp_prelu_bwd(GM_ADDR x, GM_ADDR g, GM_ADDR w, GM_ADDR dx,
                                                  GM_ADDR dw, uint32_t channels,
                                                  uint32_t perChannel, uint32_t runs)
{
    PreluBackward op;
    op.Init(x, g, w, dx, dw, channels, perChannel, runs);
    op.Process();
}
