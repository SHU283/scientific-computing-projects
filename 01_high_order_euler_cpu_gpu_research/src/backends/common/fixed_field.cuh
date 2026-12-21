#pragma once

#include "euler2d.h"
#include <cuda_runtime.h>
#include <cstddef>

namespace fp {

// Storage comes from cudaMalloc. Only AoS accesses it as Conservative2D.
// For SoA the plane length is the logical count. AoSoA pads the final group.
template<int Global>
__host__ __device__ constexpr size_t fixed_width(size_t count) {
    static_assert(Global >= 0 && Global <= 4);
    if constexpr (Global == 2) return 32;
    if constexpr (Global == 3) return 8;
    if constexpr (Global == 4) return 16;
    return count;
}

template<int Global>
__device__ __forceinline__ size_t fixed_offset(size_t i) {
    if constexpr (Global <= 1) return i;
    else {
        constexpr size_t width = fixed_width<Global>(0);
        return (i / width) * (4 * width) + i % width;
    }
}

template<int Global>
__device__ __forceinline__ Conservative2D fixed_load(const Conservative2D* field, size_t i, size_t n) {
    if constexpr (Global == 0) return field[i];
    else {
        const auto* p = reinterpret_cast<const double*>(field) + fixed_offset<Global>(i);
        const size_t w = fixed_width<Global>(n);
        return {p[0], p[w], p[2*w], p[3*w]};
    }
}

template<int Global>
__device__ __forceinline__ void fixed_store(Conservative2D* field, size_t i, size_t n,
                                           const Conservative2D& value) {
    if constexpr (Global == 0) field[i] = value;
    else {
        auto* p = reinterpret_cast<double*>(field) + fixed_offset<Global>(i);
        const size_t w = fixed_width<Global>(n);
        p[0] = value.rho; p[w] = value.mom_x; p[2*w] = value.mom_y; p[3*w] = value.energy;
    }
}

}  // namespace fp
