#ifndef ADD_CUSTOM_TILING_H
#define ADD_CUSTOM_TILING_H
#include <cstdint>

struct AddCustomTilingData {
    uint32_t size;
    uint32_t dtype;  // 0: float, 1: float16
};

#endif // ADD_CUSTOM_TILING_H
