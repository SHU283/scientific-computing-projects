#include "rk_updates.cuh"
#include "rk_cell.cuh"

namespace fp {

__global__ void fp_cuda_add_scaled_2d_kernel(const fp::Conservative2D* base,
                                             const fp::Conservative2D* delta,
                                             fp::Conservative2D* out,
                                             int n,
                                             double scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    out[idx] = rk_cell<RkStage::euler>(base[idx], base[idx], delta[idx], scale);
}

__global__ void fp_cuda_rk3_stage2_2d_kernel(const fp::Conservative2D* field,
                                             const fp::Conservative2D* stage1,
                                             const fp::Conservative2D* rhs2,
                                             fp::Conservative2D* stage2,
                                             int n,
                                             double dt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    stage2[idx] = rk_cell<RkStage::rk3_middle>(field[idx], stage1[idx], rhs2[idx], dt);
}

__global__ void fp_cuda_rk3_finalize_2d_kernel(const fp::Conservative2D* field,
                                               const fp::Conservative2D* stage2,
                                               const fp::Conservative2D* rhs3,
                                               fp::Conservative2D* out,
                                               int n,
                                               double dt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    out[idx] = rk_cell<RkStage::rk3_final>(field[idx], stage2[idx], rhs3[idx], dt);
}

__global__ void fp_cuda_rk2_finalize_2d_kernel(const fp::Conservative2D* field,
                                               const fp::Conservative2D* stage1,
                                               const fp::Conservative2D* rhs2,
                                               fp::Conservative2D* out,
                                               int n,
                                               double dt) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    out[idx] = rk_cell<RkStage::rk2_final>(field[idx], stage1[idx], rhs2[idx], dt);
}

}  // namespace fp
