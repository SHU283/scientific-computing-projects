#pragma once

#include "euler2d.h"
#include <cuda_runtime.h>

namespace fp {

__global__ void fp_cuda_add_scaled_2d_kernel(const fp::Conservative2D* base,
                                             const fp::Conservative2D* delta,
                                             fp::Conservative2D* out,
                                             int n,
                                             double scale);

__global__ void fp_cuda_rk3_stage2_2d_kernel(const fp::Conservative2D* field,
                                             const fp::Conservative2D* stage1,
                                             const fp::Conservative2D* rhs2,
                                             fp::Conservative2D* stage2,
                                             int n,
                                             double dt);

__global__ void fp_cuda_rk3_finalize_2d_kernel(const fp::Conservative2D* field,
                                               const fp::Conservative2D* stage2,
                                               const fp::Conservative2D* rhs3,
                                               fp::Conservative2D* out,
                                               int n,
                                               double dt);

__global__ void fp_cuda_rk2_finalize_2d_kernel(const fp::Conservative2D* field,
                                               const fp::Conservative2D* stage1,
                                               const fp::Conservative2D* rhs2,
                                               fp::Conservative2D* out,
                                               int n,
                                               double dt);

}  // namespace fp
