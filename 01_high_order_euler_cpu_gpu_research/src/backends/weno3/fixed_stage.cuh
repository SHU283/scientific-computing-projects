#pragma once

#include "split.cuh"
#include "../common/rk_cell.cuh"

namespace {

using FixedStage = void (*)(const fp::Conservative2D*, const fp::Conservative2D*,
                           fp::Conservative2D*, int, int, double, double, double, int, double, int);

#if defined(FP_A11_REVIEW)
// Keep one compiled copy of the expensive spatial operator per candidate.
// The stage number is uniform across the entire grid.
template<bool Center, int M, int L, int G, int X, int Y, int S, int F>
__device__ __forceinline__ void fixed_stage_body(
    const fp::Conservative2D* base, const fp::Conservative2D* current, fp::Conservative2D* out,
    int nx, int ny, double gamma, double idx, double idy, int periodic, double dt, int stage) {
    static_assert(a11_selected<M,L,G,X,Y,S,F>);
    constexpr int local = M == 54 ? 6 : 7;
    fp::Conservative2D q;
    const auto rhs = weno3_tiled_rhs<true,M,L,G,X,Y,1,S,F,false,false,true,local,Center>(
        current,nx,ny,gamma,idx,idy,periodic,Center ? &q : nullptr);
    const int x = blockIdx.x*X + threadIdx.x, y = blockIdx.y*Y + threadIdx.y;
    if (x >= nx || y >= ny) return; // Only after both tile barriers.
    const size_t i = size_t(y)*nx+x, n = size_t(nx)*ny;
    if constexpr (!Center) q = fp::fixed_load<G>(current,i,n);
    fp::Conservative2D value;
    if (stage == 0) {
        value = rk_cell<RkStage::euler>(q,q,rhs,dt);
    } else {
        const auto initial = fp::fixed_load<G>(base,i,n);
        value = stage == 1 ? rk_cell<RkStage::rk3_middle>(initial,q,rhs,dt)
                           : rk_cell<RkStage::rk3_final>(initial,q,rhs,dt);
    }
    fp::fixed_store<G>(out,i,n,value);
}

#define FIXED_STAGE_KERNEL(N, Center) \
template<bool Faces, int M, int L, int G, int X, int Y, int K, int S, int F> \
__global__ void __launch_bounds__(256, (M == 54 ? 1 : 4)) fp_cuda_weno3_tiled_rhs_kernel_stage##N( \
    const fp::Conservative2D* base, const fp::Conservative2D* current, fp::Conservative2D* out, \
    int nx, int ny, double gamma, double idx, double idy, int periodic, double dt, int stage) { \
    static_assert(Faces && K == 1 && X*Y == 256); \
    fixed_stage_body<Center,M,L,G,X,Y,S,F>(base,current,out,nx,ny,gamma,idx,idy,periodic,dt,stage); \
}
FIXED_STAGE_KERNEL(1, false)
FIXED_STAGE_KERNEL(2, true)
#undef FIXED_STAGE_KERNEL
#endif

template<class Rhs>
FixedStage select_fixed_stage(const A11Options& a, Rhs rhs) {
    if (!a.stage) return nullptr;
#if defined(FP_A11_REVIEW)
    // Compare the already validated RHS specialization, not the problem size:
    // all selected configurations must also work on arbitrary partial grids.
#define MATCH_STAGE(Name,M,L,G,X,Y,S,F) \
    if (rhs == fp_cuda_weno3_tiled_rhs_kernel_##Name<true,M,L,G,X,Y,1,S,F>) \
        return a.stage == 1 ? fp_cuda_weno3_tiled_rhs_kernel_stage1<true,M,L,G,X,Y,1,S,F> \
                            : fp_cuda_weno3_tiled_rhs_kernel_stage2<true,M,L,G,X,Y,1,S,F>;
    MATCH_STAGE(local6,54,0,2,16,16,0,0)
    MATCH_STAGE(lb4_local7,26,3,2,8,32,2,1)
    MATCH_STAGE(lb4_local7,58,0,1,8,32,1,0)
#undef MATCH_STAGE
#endif
    throw std::runtime_error("A11 STAGE requires a selected Q or K kernel");
}

} // namespace
