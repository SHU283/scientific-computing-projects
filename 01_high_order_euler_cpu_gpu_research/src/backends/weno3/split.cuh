#pragma once

#include "spatial.cuh"
#include "tiling.cuh"

namespace {

__global__ void fp_cuda_weno3_rhs_2d_kernel(
    const fp::Conservative2D* cells, fp::Conservative2D* out, int nx, int ny,
    double gamma, double inv_dx, double inv_dy, int periodic) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < nx && j < ny) {
        out[static_cast<std::size_t>(j) * nx + i] =
            weno3_cell_rhs(cells, nx, ny, i, j, gamma, inv_dx, inv_dy, periodic);
    }
}

template<bool share_faces, int Mask = 0, int Layout = 0, int Global = 0,
         int BX = 16, int BY = 16, int K = 1, int S = 0, int F = 0>
__global__ void fp_cuda_weno3_tiled_rhs_kernel(
    const fp::Conservative2D* cells, fp::Conservative2D* out, int nx, int ny,
    double gamma, double inv_dx, double inv_dy, int periodic) {
    const int i = blockIdx.x * BX + threadIdx.x;
    const int j = blockIdx.y * (BY*K) + threadIdx.y;
    static_assert(share_faces || Mask == 0);
    const auto rhs = weno3_tiled_rhs<share_faces,Mask,Layout,Global,BX,BY,K,S,F>(
        cells, nx, ny, gamma, inv_dx, inv_dy, periodic, out);
    if constexpr (K == 1) {
        if (i < nx && j < ny)
            fp::fixed_store<Global>(out,size_t(j)*nx+i,size_t(nx)*ny,rhs);
    }
}

struct FixedShape {
    int bx = 16, by = 16, outputs = 1;
    size_t dynamic = 0, bytes = 30208;
};

struct A11Options {
    bool warp = false, lb4 = false, reload = false, zero_tau = false;
    int carveout = -1, local = 0, stage = 0, io = 0;
    bool active() const { return warp || lb4 || reload || zero_tau || carveout >= 0; }
};

// Only the three selected standalone specializations get experimental kernels.
// Keep the ordinary kernel's name, signature and launch bounds untouched.
template<int M, int L, int G, int X, int Y, int S, int F>
constexpr bool a11_selected =
    (M==58 && L==0 && G==1 && X==8  && Y==32 && S==1 && F==0) ||
    (M==54 && L==0 && G==2 && X==16 && Y==16 && S==0 && F==0) ||
    (M==26 && L==3 && G==2 && X==8  && Y==32 && S==2 && F==1);

#define A11_KERNEL(Name, Bounds, Warp, Reload, ZeroTau, Local) \
template<bool Faces, int M, int L, int G, int X, int Y, int K, int S, int F> \
__global__ void Bounds fp_cuda_weno3_tiled_rhs_kernel_##Name( \
    const fp::Conservative2D* cells, fp::Conservative2D* out, int nx, int ny, \
    double gamma, double inv_dx, double inv_dy, int periodic) { \
    static_assert(Faces && K==1 && X*Y==256 && a11_selected<M,L,G,X,Y,S,F>); \
    const int i = blockIdx.x * X + threadIdx.x; \
    const int j = blockIdx.y * Y + threadIdx.y; \
    const auto rhs = weno3_tiled_rhs<Faces,M,L,G,X,Y,K,S,F,Warp,Reload,ZeroTau,Local>( \
        cells,nx,ny,gamma,inv_dx,inv_dy,periodic,out); \
    if (i < nx && j < ny) fp::fixed_store<G>(out,size_t(j)*nx+i,size_t(nx)*ny,rhs); \
}
A11_KERNEL(warp,   , true, false, false, 0)
A11_KERNEL(reload, , false, true, false, 0)
A11_KERNEL(lb4, __launch_bounds__(256,4), false, false, false, 0)
A11_KERNEL(zero, , false, false, true, 0)
A11_KERNEL(lb4_zero, __launch_bounds__(256,4), false, false, true, 0)
A11_KERNEL(lb4_local1, __launch_bounds__(256,4), false, false, true, 1)
A11_KERNEL(lb4_local2, __launch_bounds__(256,4), false, false, true, 2)
A11_KERNEL(lb4_local3, __launch_bounds__(256,4), false, false, true, 3)
A11_KERNEL(lb4_local4, __launch_bounds__(256,4), false, false, true, 4)
A11_KERNEL(lb4_local5, __launch_bounds__(256,4), false, false, true, 5)
A11_KERNEL(lb4_local6, __launch_bounds__(256,4), false, false, true, 6)
A11_KERNEL(lb4_local7, __launch_bounds__(256,4), false, false, true, 7)
A11_KERNEL(local5, , false, false, true, 5)
A11_KERNEL(local6, , false, false, true, 6)
#undef A11_KERNEL

template<int M, int L, int G, int X, int Y, int S, int F>
auto select_padded_rhs(const A11Options& a11) {
#if defined(FP_A11_REVIEW)
    if constexpr (a11_selected<M,L,G,X,Y,S,F>) {
        if (a11.zero_tau) {
            switch (a11.local) {
                case 1: return fp_cuda_weno3_tiled_rhs_kernel_lb4_local1<true,M,L,G,X,Y,1,S,F>;
                case 2: return fp_cuda_weno3_tiled_rhs_kernel_lb4_local2<true,M,L,G,X,Y,1,S,F>;
                case 3: return fp_cuda_weno3_tiled_rhs_kernel_lb4_local3<true,M,L,G,X,Y,1,S,F>;
                case 4: return fp_cuda_weno3_tiled_rhs_kernel_lb4_local4<true,M,L,G,X,Y,1,S,F>;
                case 5:
                    if (a11.lb4) return fp_cuda_weno3_tiled_rhs_kernel_lb4_local5<true,M,L,G,X,Y,1,S,F>;
                    return fp_cuda_weno3_tiled_rhs_kernel_local5<true,M,L,G,X,Y,1,S,F>;
                case 6:
                    if (a11.lb4) return fp_cuda_weno3_tiled_rhs_kernel_lb4_local6<true,M,L,G,X,Y,1,S,F>;
                    return fp_cuda_weno3_tiled_rhs_kernel_local6<true,M,L,G,X,Y,1,S,F>;
                case 7: return fp_cuda_weno3_tiled_rhs_kernel_lb4_local7<true,M,L,G,X,Y,1,S,F>;
            }
            if (a11.lb4) return fp_cuda_weno3_tiled_rhs_kernel_lb4_zero<true,M,L,G,X,Y,1,S,F>;
            return fp_cuda_weno3_tiled_rhs_kernel_zero<true,M,L,G,X,Y,1,S,F>;
        }
        if (a11.warp)   return fp_cuda_weno3_tiled_rhs_kernel_warp<true,M,L,G,X,Y,1,S,F>;
        if (a11.reload) return fp_cuda_weno3_tiled_rhs_kernel_reload<true,M,L,G,X,Y,1,S,F>;
        if (a11.lb4)    return fp_cuda_weno3_tiled_rhs_kernel_lb4<true,M,L,G,X,Y,1,S,F>;
    } else if (a11.active()) {
        throw std::runtime_error("A11 options require the selected mask, layouts, block and padding");
    }
#else
    if (a11.active()) throw std::runtime_error("Rebuild with -DFP_A11_REVIEW=ON for A11 experiments");
#endif
    return fp_cuda_weno3_tiled_rhs_kernel<true,M,L,G,X,Y,1,S,F>;
}

template<int M, int L, int G, int X, int Y, int S>
auto fixed_flux_pad(int flux, FixedShape& shape, const A11Options& a11) {
#define PAD_FLUX(F) case F: { \
    using Tile = FixedGeometry<X,Y,1,S,F>; \
    shape = {X,Y,1,Tile::dynamic,Tile::bytes}; \
    return select_padded_rhs<M,L,G,X,Y,S,F>(a11); \
}
    switch (flux) {
        PAD_FLUX(0) PAD_FLUX(1) PAD_FLUX(2) PAD_FLUX(4)
        default: throw std::runtime_error("Invalid fixed flux padding");
    }
#undef PAD_FLUX
}

template<int M, int L, int G, int X, int Y>
auto fixed_pad_rhs(int state, int flux, FixedShape& shape, const A11Options& a11) {
    switch (state) {
        case 0: return fixed_flux_pad<M,L,G,X,Y,0>(flux,shape,a11);
        case 1: return fixed_flux_pad<M,L,G,X,Y,1>(flux,shape,a11);
        case 2: return fixed_flux_pad<M,L,G,X,Y,2>(flux,shape,a11);
        case 4: return fixed_flux_pad<M,L,G,X,Y,4>(flux,shape,a11);
        default: throw std::runtime_error("Invalid fixed state padding");
    }
}

template<int Mask, int Layout, int Global>
auto fixed_shape_rhs(const std::string& block, const std::string& outputs, FixedShape& shape) {
#define SELECT_SHAPE(X,Y,K) if (block==#X "x" #Y && outputs==#K) { \
    using G = FixedGeometry<X,Y,K>; \
    shape = {X,Y,K,G::dynamic,G::bytes}; \
    return fp_cuda_weno3_tiled_rhs_kernel<true,Mask,Layout,Global,X,Y,K>; \
}
    SELECT_SHAPE(16,16,1)
    SELECT_SHAPE(16,16,2)
    SELECT_SHAPE(8,8,1)
    SELECT_SHAPE(16,8,1)
    SELECT_SHAPE(32,4,1)
    SELECT_SHAPE(32,8,1)
    SELECT_SHAPE(8,32,1)
    SELECT_SHAPE(32,16,1)
    SELECT_SHAPE(16,8,2)
    SELECT_SHAPE(16,4,4)
#undef SELECT_SHAPE
    throw std::runtime_error("Unsupported FP_WENO3_FIXED_BLOCK / FP_WENO3_FIXED_OUTPUTS combination");
}

template<int Mask, int Layout>
auto fixed_global_rhs(int global) {
    switch (global) {
    case 0: return fp_cuda_weno3_tiled_rhs_kernel<true, Mask, Layout, 0>;
    case 1: return fp_cuda_weno3_tiled_rhs_kernel<true, Mask, Layout, 1>;
    case 2: return fp_cuda_weno3_tiled_rhs_kernel<true, Mask, Layout, 2>;
    case 3: return fp_cuda_weno3_tiled_rhs_kernel<true, Mask, Layout, 3>;
    case 4: return fp_cuda_weno3_tiled_rhs_kernel<true, Mask, Layout, 4>;
    default: throw std::runtime_error("Invalid FP_WENO3_FIXED_GLOBAL");
    }
}

template<int Mask>
auto fixed_layout_rhs(int layout) {
    switch (layout) {
    case 0: return fp_cuda_weno3_tiled_rhs_kernel<true, Mask, 0>;
    case 1: return fp_cuda_weno3_tiled_rhs_kernel<true, Mask, 1>;
    case 2: return fp_cuda_weno3_tiled_rhs_kernel<true, Mask, 2>;
    case 3: return fp_cuda_weno3_tiled_rhs_kernel<true, Mask, 3>;
    default: throw std::runtime_error("FP_WENO3_FIXED_LAYOUT expects 0, 1, 2 or 3");
    }
}

}  // namespace
