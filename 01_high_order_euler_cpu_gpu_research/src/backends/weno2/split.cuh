#pragma once

#include "spatial.cuh"

namespace {

__global__ void fp_cuda_weno2_rhs_2d_kernel(
    const fp::Conservative2D* cells, fp::Conservative2D* out, int nx, int ny,
    double gamma, double inv_dx, double inv_dy, int periodic) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < nx && j < ny) {
        out[static_cast<std::size_t>(j) * nx + i] =
            weno2_cell_rhs(cells, nx, ny, i, j, gamma, inv_dx, inv_dy, periodic);
    }
}

}  // namespace
