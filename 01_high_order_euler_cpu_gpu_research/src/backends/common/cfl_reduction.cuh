#pragma once
#include <cub/block/block_reduce.cuh>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {
struct DirectionalMax {
    __device__ double2 operator()(double2 a, double2 b) const {
        return make_double2(fmax(a.x, b.x), fmax(a.y, b.y));
    }
};

constexpr int kCflBlock = 256;

template<int Width>
__device__ __forceinline__ double2 warp_max_speed(double2 value, unsigned mask) {
    static_assert(Width >= 2 && Width <= 32 && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset /= 2) {
        value.x = fmax(value.x, __shfl_down_sync(mask, value.x, offset, Width));
        value.y = fmax(value.y, __shfl_down_sync(mask, value.y, offset, Width));
    }
    return value;
}

// All BlockThreads threads must enter, including out-of-range cells. Only
// thread 0 owns the result. Warp 0's first Warps lanes form a complete subgroup.
template<int BlockThreads>
__device__ __forceinline__ double2 shuffle_block_max_speed(double2 value) {
    static_assert(BlockThreads == 128 || BlockThreads == 256 || BlockThreads == 512);
    constexpr int Warps = BlockThreads / 32;
    __shared__ double2 warp_max[Warps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    value = warp_max_speed<32>(value, 0xffffffffu);
    if (lane == 0) warp_max[warp] = value;
    __syncthreads();
    if (warp == 0 && lane < Warps) {
        value = warp_max[lane];
        value = warp_max_speed<Warps>(value, (1u << Warps) - 1u);
    }
    return value;
}

template<int BlockThreads>
__device__ __forceinline__ double2 cub_block_max_speed(double2 value) {
    using Reduce = cub::BlockReduce<double2, BlockThreads>;
    __shared__ typename Reduce::TempStorage storage;
    return Reduce(storage).Reduce(value, DirectionalMax{});
}
// Only lane zero of the block consumes the result.
__device__ double2 block_max_speed(double2 speed) {
    using Reduce = cub::BlockReduce<double2, kCflBlock>;
    __shared__ Reduce::TempStorage storage;
    return Reduce(storage).Reduce(speed, DirectionalMax{});
}

bool use_block_cfl() {
    const char* setting = std::getenv("FP_CUDA_BLOCK_CFL");
    if (!setting || std::string(setting) == "0") return false;
    if (std::string(setting) == "1") return true;
    throw std::runtime_error("FP_CUDA_BLOCK_CFL expects 0 or 1");
}

}  // namespace
