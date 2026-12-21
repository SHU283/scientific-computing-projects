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
