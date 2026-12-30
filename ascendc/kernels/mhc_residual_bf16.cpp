// Fused BF16 mHC (Manifold-Constrained Hyper-Connection) multi-branch residual
// update with FP32 UB accumulation for AscendC Vector cores.
//
// Streams BF16 activations directly from/to HBM (2x lower HBM traffic than FP32
// composite cast), loads branch + all N input streams ONCE into UB (for N <= 8),
// casts to FP32 for exact accumulation against FP32 H_res / H_post, and casts
// back to BF16 via RoundMode::CAST_RINT in a single fused kernel launch.

#include "kernel_operator.h"

constexpr int32_t kMhcBf16BufNum = 2;
constexpr uint32_t kMhcBf16TileD = 1024;
constexpr uint32_t kMhcBf16Align = 16;
constexpr uint32_t kMhcBf16MaxCached = 8;

__aicore__ inline uint32_t mhc_bf16_align_up(uint32_t v)
{
    return (v + kMhcBf16Align - 1) / kMhcBf16Align * kMhcBf16Align;
}

class MhcResidualBf16Fused {
public:
    __aicore__ inline MhcResidualBf16Fused() {}

    __aicore__ inline void Init(GM_ADDR streams, GM_ADDR branch_out, GM_ADDR h_res, GM_ADDR h_post,
                                GM_ADDR out, uint32_t tokens, uint32_t num_streams, uint32_t hidden)
    {
        this->numStreams = num_streams;
        this->hidden = hidden;
        const uint32_t blockNum = AscendC::GetBlockNum();
        const uint32_t blockIdx = AscendC::GetBlockIdx();
        const uint32_t perBlock = (tokens + blockNum - 1) / blockNum;
        this->firstToken = blockIdx * perBlock;
        this->tokenCount =
            (this->firstToken >= tokens)
                ? 0
                : ((this->firstToken + perBlock > tokens) ? (tokens - this->firstToken) : perBlock);

        const uint64_t streamStride = static_cast<uint64_t>(num_streams) * hidden;
        streamsGm.SetGlobalBuffer(
            (__gm__ bfloat16_t*)streams + static_cast<uint64_t>(this->firstToken) * streamStride,
            static_cast<uint64_t>(this->tokenCount) * streamStride);
        branchGm.SetGlobalBuffer(
            (__gm__ bfloat16_t*)branch_out + static_cast<uint64_t>(this->firstToken) * hidden,
            static_cast<uint64_t>(this->tokenCount) * hidden);
        outGm.SetGlobalBuffer(
            (__gm__ bfloat16_t*)out + static_cast<uint64_t>(this->firstToken) * streamStride,
            static_cast<uint64_t>(this->tokenCount) * streamStride);
        hResGm.SetGlobalBuffer((__gm__ float*)h_res, static_cast<uint64_t>(num_streams) * num_streams);
        hPostGm.SetGlobalBuffer((__gm__ float*)h_post, num_streams);

        this->tile = (hidden < kMhcBf16TileD) ? hidden : kMhcBf16TileD;
        this->stride = mhc_bf16_align_up(this->tile);
        this->cacheAll = (num_streams <= kMhcBf16MaxCached);
        const uint32_t cachedSlots = this->cacheAll ? num_streams : 1u;
        if (this->tokenCount > 0 && this->tile > 0) {
            pipe.InitBuffer(inQueue, kMhcBf16BufNum, this->stride * sizeof(bfloat16_t));
            pipe.InitBuffer(branchQueue, kMhcBf16BufNum, this->stride * sizeof(bfloat16_t));
            pipe.InitBuffer(outQueue, kMhcBf16BufNum, this->stride * sizeof(bfloat16_t));
            // workBuf (FP32): [acc, branch_f32, stream_slot_0 .. stream_slot_{cachedSlots-1}]
            pipe.InitBuffer(workBuf, (2u + cachedSlots) * this->stride * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        if (this->tokenCount == 0 || this->tile == 0) return;
        const uint32_t stride = this->stride;
        AscendC::LocalTensor<float> acc = workBuf.Get<float>();
        AscendC::LocalTensor<float> branchF32 = acc[stride];

        float hPostLocal[kMhcBf16MaxCached];
        float hResLocal[kMhcBf16MaxCached * kMhcBf16MaxCached];
        if (this->cacheAll) {
            for (uint32_t n = 0; n < this->numStreams; ++n) {
                hPostLocal[n] = hPostGm.GetValue(n);
                for (uint32_t m = 0; m < this->numStreams; ++m) {
                    hResLocal[n * kMhcBf16MaxCached + m] = hResGm.GetValue(n * this->numStreams + m);
                }
            }
        }

        const uint32_t rounds = (this->hidden + this->tile - 1) / this->tile;
        const uint64_t tokenStreamStride = static_cast<uint64_t>(this->numStreams) * this->hidden;

        for (uint32_t tk = 0; tk < this->tokenCount; ++tk) {
            const uint64_t sBase = static_cast<uint64_t>(tk) * tokenStreamStride;
            const uint64_t bBase = static_cast<uint64_t>(tk) * this->hidden;
            for (uint32_t i = 0; i < rounds; ++i) {
                const uint32_t len = (i == rounds - 1) ? (this->hidden - i * this->tile) : this->tile;
                const uint64_t dOff = static_cast<uint64_t>(i) * this->tile;
                const AscendC::DataCopyExtParams copyParams{
                    static_cast<uint16_t>(1), static_cast<uint32_t>(len * sizeof(bfloat16_t)), 0, 0, 0};
                const AscendC::DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};

                AscendC::LocalTensor<bfloat16_t> bLocal = branchQueue.AllocTensor<bfloat16_t>();
                AscendC::DataCopyPad(bLocal, branchGm[bBase + dOff], copyParams, pad);
                branchQueue.EnQue(bLocal);
                AscendC::LocalTensor<bfloat16_t> bv = branchQueue.DeQue<bfloat16_t>();
                AscendC::Cast(branchF32, bv, AscendC::RoundMode::CAST_NONE, len);
                branchQueue.FreeTensor(bv);

                if (this->cacheAll) {
                    for (uint32_t m = 0; m < this->numStreams; ++m) {
                        const uint64_t sOff = sBase + static_cast<uint64_t>(m) * this->hidden + dOff;
                        AscendC::LocalTensor<bfloat16_t> sLocal = inQueue.AllocTensor<bfloat16_t>();
                        AscendC::DataCopyPad(sLocal, streamsGm[sOff], copyParams, pad);
                        inQueue.EnQue(sLocal);
                        AscendC::LocalTensor<bfloat16_t> sv = inQueue.DeQue<bfloat16_t>();
                        AscendC::LocalTensor<float> slot = acc[(2u + m) * stride];
                        AscendC::Cast(slot, sv, AscendC::RoundMode::CAST_NONE, len);
                        inQueue.FreeTensor(sv);
                    }
                    AscendC::PipeBarrier<PIPE_V>();

                    for (uint32_t n = 0; n < this->numStreams; ++n) {
                        AscendC::Muls(acc, branchF32, hPostLocal[n], len);
                        for (uint32_t m = 0; m < this->numStreams; ++m) {
                            const float hr = hResLocal[n * kMhcBf16MaxCached + m];
                            AscendC::LocalTensor<float> slot = acc[(2u + m) * stride];
                            AscendC::Axpy(acc, slot, hr, len);
                        }
                        AscendC::LocalTensor<bfloat16_t> oLocal = outQueue.AllocTensor<bfloat16_t>();
                        AscendC::Cast(oLocal, acc, AscendC::RoundMode::CAST_RINT, len);
                        outQueue.EnQue(oLocal);
                        AscendC::LocalTensor<bfloat16_t> ov = outQueue.DeQue<bfloat16_t>();
                        const uint64_t oOff = sBase + static_cast<uint64_t>(n) * this->hidden + dOff;
                        AscendC::DataCopyPad(outGm[oOff], ov, copyParams);
                        outQueue.FreeTensor(ov);
                    }
                } else {
                    AscendC::LocalTensor<float> tmpF32 = acc[2u * stride];
                    for (uint32_t n = 0; n < this->numStreams; ++n) {
                        const float hp = hPostGm.GetValue(n);
                        AscendC::Muls(acc, branchF32, hp, len);
                        for (uint32_t m = 0; m < this->numStreams; ++m) {
                            const float hr = hResGm.GetValue(n * this->numStreams + m);
                            const uint64_t sOff = sBase + static_cast<uint64_t>(m) * this->hidden + dOff;
                            AscendC::LocalTensor<bfloat16_t> sLocal = inQueue.AllocTensor<bfloat16_t>();
                            AscendC::DataCopyPad(sLocal, streamsGm[sOff], copyParams, pad);
                            inQueue.EnQue(sLocal);
                            AscendC::LocalTensor<bfloat16_t> sv = inQueue.DeQue<bfloat16_t>();
                            AscendC::Cast(tmpF32, sv, AscendC::RoundMode::CAST_NONE, len);
                            inQueue.FreeTensor(sv);
                            AscendC::Axpy(acc, tmpF32, hr, len);
                        }
                        AscendC::LocalTensor<bfloat16_t> oLocal = outQueue.AllocTensor<bfloat16_t>();
                        AscendC::Cast(oLocal, acc, AscendC::RoundMode::CAST_RINT, len);
                        outQueue.EnQue(oLocal);
                        AscendC::LocalTensor<bfloat16_t> ov = outQueue.DeQue<bfloat16_t>();
                        const uint64_t oOff = sBase + static_cast<uint64_t>(n) * this->hidden + dOff;
                        AscendC::DataCopyPad(outGm[oOff], ov, copyParams);
                        outQueue.FreeTensor(ov);
                    }
                }
            }
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, kMhcBf16BufNum> inQueue;
    AscendC::TQue<AscendC::QuePosition::VECIN, kMhcBf16BufNum> branchQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, kMhcBf16BufNum> outQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> workBuf;
    AscendC::GlobalTensor<bfloat16_t> streamsGm;
    AscendC::GlobalTensor<bfloat16_t> branchGm;
    AscendC::GlobalTensor<bfloat16_t> outGm;
    AscendC::GlobalTensor<float> hResGm;
    AscendC::GlobalTensor<float> hPostGm;
    uint32_t numStreams = 0;
    uint32_t hidden = 0;
    uint32_t firstToken = 0;
    uint32_t tokenCount = 0;
    uint32_t tile = 0;
    uint32_t stride = 0;
    bool cacheAll = false;
};

extern "C" __global__ __aicore__ void tp_mhc_residual_bf16_fused(
    GM_ADDR streams, GM_ADDR branch_out, GM_ADDR h_res, GM_ADDR h_post, GM_ADDR out,
    uint32_t tokens, uint32_t num_streams, uint32_t hidden)
{
    MhcResidualBf16Fused op;
    op.Init(streams, branch_out, h_res, h_post, out, tokens, num_streams, hidden);
    op.Process();
}
