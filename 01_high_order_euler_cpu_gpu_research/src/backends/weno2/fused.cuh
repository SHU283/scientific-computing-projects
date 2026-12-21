#pragma once

#include "spatial.cuh"
#include "../common/rk_cell.cuh"

namespace {

namespace weno2 {

template<RkStage stage>
__global__ void fp_cuda_weno_fused_stage_2d_kernel(
    const fp::Conservative2D* base, const fp::Conservative2D* current, fp::Conservative2D* out,
    int nx, int ny, double gamma, double inv_dx, double inv_dy, int periodic, double dt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= nx || j >= ny) return;
    const std::size_t idx = static_cast<std::size_t>(j) * nx + i;
    const auto rhs = weno2_cell_rhs(current, nx, ny, i, j, gamma, inv_dx, inv_dy, periodic);
    out[idx] = rk_cell<stage>(base[idx], current[idx], rhs, dt);
}

}  // namespace weno2

}  // namespace
