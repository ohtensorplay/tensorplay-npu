#include "kernel_operator.h"
#include "add_custom_tiling.h"

using namespace AscendC;

// Elementwise y = x1 + x2.  One AI core walks the whole tensor in
// 128-element tiles, so `size` must be a multiple of 128 (keeps every
// DataCopy 32-byte aligned for both supported dtypes).
constexpr int32_t kTile = 128;

template <typename T>
__aicore__ inline void add_tiles(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, uint32_t count) {
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> q1;
    TQue<QuePosition::VECIN, 2> q2;
    TQue<QuePosition::VECOUT, 2> qy;
    GlobalTensor<T> g1, g2, gy;
    g1.SetGlobalBuffer((__gm__ T*)x1);
    g2.SetGlobalBuffer((__gm__ T*)x2);
    gy.SetGlobalBuffer((__gm__ T*)y);
    pipe.InitBuffer(q1, 2, kTile * sizeof(T));
    pipe.InitBuffer(q2, 2, kTile * sizeof(T));
    pipe.InitBuffer(qy, 2, kTile * sizeof(T));
    const uint32_t tiles = count / kTile;
    for (uint32_t t = 0; t < tiles; ++t) {
        const uint32_t off = t * kTile;
        LocalTensor<T> a = q1.AllocTensor<T>();
        LocalTensor<T> b = q2.AllocTensor<T>();
        DataCopy(a, g1[off], kTile);
        DataCopy(b, g2[off], kTile);
        q1.EnQue(a);
        q2.EnQue(b);
        a = q1.DeQue<T>();
        b = q2.DeQue<T>();
        LocalTensor<T> o = qy.AllocTensor<T>();
        Add(o, a, b, (const int32_t&)kTile);
        qy.EnQue(o);
        q1.FreeTensor(a);
        q2.FreeTensor(b);
        o = qy.DeQue<T>();
        DataCopy(gy[off], o, kTile);
        qy.FreeTensor(o);
    }
}

extern "C" __global__ __aicore__ void add_custom(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(AddCustomTilingData);
    GET_TILING_DATA(tilingData, tiling);
    if (tilingData.dtype == 1) {
        add_tiles<half>(x1, x2, y, tilingData.size);
    } else {
        add_tiles<float>(x1, x2, y, tilingData.size);
    }
}
