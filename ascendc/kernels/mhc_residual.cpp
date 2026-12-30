// Fused mHC (Manifold-Constrained Hyper-Connection) multi-branch residual update
// for AscendC Vector cores.
//
// Computes ``out[t, n, d] = sum_m H_res[n, m] * streams[t, m, d] + h_post[n] * branch[t, d]``
// in a single UB streaming pass over ``D``: loads ``branch`` and all ``N`` input
// streams ONCE into UB (for ``N <= 8``), cutting HBM reads by N× compared to
// re-reading per output stream and eliminating all intermediate tensors.

#include "kernel_operator.h"

constexpr int32_t kMhcBufferNum = 2;
constexpr uint32_t kMhcTileD = 1024;
constexpr uint32_t kMhcAlign = 8;
constexpr uint32_t kMhcMaxCachedStreams = 8;

__aicore__ inline uint32_t mhc_align_up(uint32_t v) { return (v + kMhcAlign - 1) / kMhcAlign * kMhcAlign; }

class MhcResidualFused {
public:
    __aicore__ inline MhcResidualFused() {}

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
        streamsGm.SetGlobalBuffer((__gm__ float*)streams + static_cast<uint64_t>(this->firstToken) * streamStride,
                                  static_cast<uint64_t>(this->tokenCount) * streamStride);
        branchGm.SetGlobalBuffer((__gm__ float*)branch_out + static_cast<uint64_t>(this->firstToken) * hidden,
                                 static_cast<uint64_t>(this->tokenCount) * hidden);
        outGm.SetGlobalBuffer((__gm__ float*)out + static_cast<uint64_t>(this->firstToken) * streamStride,
                              static_cast<uint64_t>(this->tokenCount) * streamStride);
        hResGm.SetGlobalBuffer((__gm__ float*)h_res, static_cast<uint64_t>(num_streams) * num_streams);
        hPostGm.SetGlobalBuffer((__gm__ float*)h_post, num_streams);

        this->tile = (hidden < kMhcTileD) ? hidden : kMhcTileD;
        this->stride = mhc_align_up(this->tile);
        this->cacheAll = (num_streams <= kMhcMaxCachedStreams);
        const uint32_t cachedSlots = this->cacheAll ? num_streams : 0u;
        if (this->tokenCount > 0 && this->tile > 0) {
            pipe.InitBuffer(inQueue, kMhcBufferNum, this->stride * sizeof(float));
            pipe.InitBuffer(branchQueue, kMhcBufferNum, this->stride * sizeof(float));
            pipe.InitBuffer(outQueue, kMhcBufferNum, this->stride * sizeof(float));
            // workBuf holds: [acc, scaled, cached_stream_0 .. cached_stream_{N-1}]
            pipe.InitBuffer(workBuf, (2u + cachedSlots) * this->stride * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        if (this->tokenCount == 0 || this->tile == 0) return;
        const uint32_t stride = this->stride;
        AscendC::LocalTensor<float> acc = workBuf.Get<float>();
        AscendC::LocalTensor<float> scaled = acc[stride];

        // Pre-load small H_res / H_post matrices into scalar registers once per core.
        float hPostLocal[kMhcMaxCachedStreams];
        float hResLocal[kMhcMaxCachedStreams * kMhcMaxCachedStreams];
        if (this->cacheAll) {
            for (uint32_t n = 0; n < this->numStreams; ++n) {
                hPostLocal[n] = hPostGm.GetValue(n);
                for (uint32_t m = 0; m < this->numStreams; ++m) {
                    hResLocal[n * kMhcMaxCachedStreams + m] = hResGm.GetValue(n * this->numStreams + m);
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
                    static_cast<uint16_t>(1), static_cast<uint32_t>(len * sizeof(float)), 0, 0, 0};
                const AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0};

                AscendC::LocalTensor<float> bLocal = branchQueue.AllocTensor<float>();
                AscendC::DataCopyPad(bLocal, branchGm[bBase + dOff], copyParams, pad);
                branchQueue.EnQue(bLocal);
                AscendC::LocalTensor<float> bv = branchQueue.DeQue<float>();

                if (this->cacheAll) {
                    // Load all N input streams ONCE into UB (eliminating N× redundant GM reads).
                    for (uint32_t m = 0; m < this->numStreams; ++m) {
                        const uint64_t sOff = sBase + static_cast<uint64_t>(m) * this->hidden + dOff;
                        AscendC::LocalTensor<float> sLocal = inQueue.AllocTensor<float>();
                        AscendC::DataCopyPad(sLocal, streamsGm[sOff], copyParams, pad);
                        inQueue.EnQue(sLocal);
                        AscendC::LocalTensor<float> sv = inQueue.DeQue<float>();
                        AscendC::LocalTensor<float> slot = acc[(2u + m) * stride];
                        AscendC::Adds(slot, sv, 0.0f, len);
                        inQueue.FreeTensor(sv);
                    }
                    AscendC::PipeBarrier<PIPE_V>();

                    for (uint32_t n = 0; n < this->numStreams; ++n) {
                        AscendC::Muls(acc, bv, hPostLocal[n], len);
                        for (uint32_t m = 0; m < this->numStreams; ++m) {
                            const float hr = hResLocal[n * kMhcMaxCachedStreams + m];
                            AscendC::LocalTensor<float> slot = acc[(2u + m) * stride];
                            AscendC::Axpy(acc, slot, hr, len);
                        }
                        AscendC::LocalTensor<float> oLocal = outQueue.AllocTensor<float>();
                        AscendC::Adds(oLocal, acc, 0.0f, len);
                        outQueue.EnQue(oLocal);
                        AscendC::LocalTensor<float> ov = outQueue.DeQue<float>();
                        const uint64_t oOff = sBase + static_cast<uint64_t>(n) * this->hidden + dOff;
                        AscendC::DataCopyPad(outGm[oOff], ov, copyParams);
                        outQueue.FreeTensor(ov);
                    }
                } else {
                    for (uint32_t n = 0; n < this->numStreams; ++n) {
                        const float hp = hPostGm.GetValue(n);
                        AscendC::Muls(acc, bv, hp, len);
                        for (uint32_t m = 0; m < this->numStreams; ++m) {
                            const float hr = hResGm.GetValue(n * this->numStreams + m);
                            const uint64_t sOff = sBase + static_cast<uint64_t>(m) * this->hidden + dOff;
                            AscendC::LocalTensor<float> sLocal = inQueue.AllocTensor<float>();
                            AscendC::DataCopyPad(sLocal, streamsGm[sOff], copyParams, pad);
                            inQueue.EnQue(sLocal);
                            AscendC::LocalTensor<float> sv = inQueue.DeQue<float>();
                            AscendC::Muls(scaled, sv, hr, len);
                            AscendC::Add(acc, acc, scaled, len);
                            inQueue.FreeTensor(sv);
                        }
                        AscendC::LocalTensor<float> oLocal = outQueue.AllocTensor<float>();
                        AscendC::Adds(oLocal, acc, 0.0f, len);
                        outQueue.EnQue(oLocal);
                        AscendC::LocalTensor<float> ov = outQueue.DeQue<float>();
                        const uint64_t oOff = sBase + static_cast<uint64_t>(n) * this->hidden + dOff;
                        AscendC::DataCopyPad(outGm[oOff], ov, copyParams);
                        outQueue.FreeTensor(ov);
                    }
                }

                branchQueue.FreeTensor(bv);
            }
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, kMhcBufferNum> inQueue;
    AscendC::TQue<AscendC::QuePosition::VECIN, kMhcBufferNum> branchQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, kMhcBufferNum> outQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> workBuf;
    AscendC::GlobalTensor<float> streamsGm;
    AscendC::GlobalTensor<float> branchGm;
    AscendC::GlobalTensor<float> outGm;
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

extern "C" __global__ __aicore__ void tp_mhc_residual_fused(
    GM_ADDR streams, GM_ADDR branch_out, GM_ADDR h_res, GM_ADDR h_post, GM_ADDR out,
    uint32_t tokens, uint32_t num_streams, uint32_t hidden)
{
    MhcResidualFused op;
    op.Init(streams, branch_out, h_res, h_post, out, tokens, num_streams, hidden);
    op.Process();
}
