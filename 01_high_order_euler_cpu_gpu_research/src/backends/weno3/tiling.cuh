#pragma once

#include "spatial.cuh"
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {

enum class WenoTile { off, state, faces };

WenoTile weno3_tile_mode() {
    const char* setting = std::getenv("FP_WENO3_TILE");
    const std::string mode = setting ? setting : "off";
    if (mode == "off") return WenoTile::off;
    if (mode == "state") return WenoTile::state;
    if (mode == "faces") return WenoTile::faces;
    throw std::runtime_error("FP_WENO3_TILE expects off, state or faces");
}

constexpr int kWenoTileSide = 16;
constexpr int kWenoHalo = 2;
constexpr int kStatePitch = kWenoTileSide + 2 * kWenoHalo;

__device__ __forceinline__ double4 pack_tile_state(const fp::Conservative2D& q) {
    return make_double4(q.rho, q.mom_x, q.mom_y, q.energy);
}

__device__ __forceinline__ fp::Conservative2D unpack_tile_state(const double4& q) {
    return {q.x, q.y, q.z, q.w};
}

// Private fixed-faces mask. Bit 32 is lifetime here, not the generic direction switch.
enum FixedFaceBit {
    FaceReuse = 1, WeightInv = 2, PrimitiveReuse = 4, DensityInv = 8,
    LazyFlux = 16, EarlyDifference = 32
};

// Same static footprint in both layouts. No runtime pitch or layout selector.
template<int N, bool SoA>
struct FixedTable {
    double4 cells[N];
    __device__ __forceinline__ double4 operator[](int i) const { return cells[i]; }
    __device__ __forceinline__ void put(int i, double4 v) { cells[i] = v; }
};

template<int N>
struct alignas(16) FixedTable<N, true> {
    double x[N], y[N], z[N], w[N];
    __device__ __forceinline__ double4 operator[](int i) const {
        return make_double4(x[i], y[i], z[i], w[i]);
    }
    __device__ __forceinline__ void put(int i, double4 v) {
        x[i] = v.x; y[i] = v.y; z[i] = v.z; w[i] = v.w;
    }
};

// i is the lower-indexed cell of the interface, including halo cells.
template<bool x_axis, int Mask, int Pitch, int WeightMode = 0, class Table>
__device__ __forceinline__ fp::Conservative2D weno3_tile_flux(const Table& q, int i, double gamma) {
    constexpr int stride = x_axis ? 1 : Pitch;
    constexpr bool weight = Mask & WeightInv, rho = Mask & DensityInv;
    constexpr bool reuse = Mask & PrimitiveReuse, lazy = Mask & LazyFlux;
    const auto lower = unpack_tile_state(q[i]);
    const auto upper = unpack_tile_state(q[i + stride]);
    fp::Conservative2D left, right;
    if constexpr (Mask & FaceReuse) {
        weno3_reuse_face<weight>(unpack_tile_state(q[i - stride]), lower, upper,
                                unpack_tile_state(q[i + 2 * stride]), left, right);
    } else {
        left = weno3_left_state<weight,WeightMode>(unpack_tile_state(q[i - stride]), lower, upper);
        right = weno3_right_state<weight,WeightMode>(lower, upper, unpack_tile_state(q[i + 2 * stride]));
    }
    if (!fp_cuda_is_admissible_2d(left, gamma)) left = lower;
    if (!fp_cuda_is_admissible_2d(right, gamma)) right = upper;
    if constexpr (x_axis) return fp_cuda_hllc_flux_x_2d<rho, reuse, lazy>(left, right, gamma);
    else return fp_cuda_hllc_flux_y_2d<rho, reuse, lazy>(left, right, gamma);
}

// After the first barrier the state tile is immutable. Let the compiler
// discard the fallback values before starting the opposite reconstruction.
template<bool X, int Mask, int Pitch, bool Reload, int WeightMode, class Table>
__device__ __forceinline__ fp::Conservative2D fixed_face_flux(const Table& q, int i, double gamma) {
    if constexpr (!Reload) {
        return weno3_tile_flux<X,Mask,Pitch,WeightMode>(q,i,gamma);
    } else {
        static_assert(!(Mask & FaceReuse));
        constexpr int d = X ? 1 : Pitch;
        constexpr bool weight = Mask & WeightInv, rho = Mask & DensityInv;
        constexpr bool reuse = Mask & PrimitiveReuse, lazy = Mask & LazyFlux;
        auto left = weno3_left_state<weight>(unpack_tile_state(q[i-d]), unpack_tile_state(q[i]),
                                             unpack_tile_state(q[i+d]));
        if (!fp_cuda_is_admissible_2d(left,gamma)) left = unpack_tile_state(q[i]);
        auto right = weno3_right_state<weight>(unpack_tile_state(q[i]), unpack_tile_state(q[i+d]),
                                               unpack_tile_state(q[i+2*d]));
        if (!fp_cuda_is_admissible_2d(right,gamma)) right = unpack_tile_state(q[i+d]);
        if constexpr (X) return fp_cuda_hllc_flux_x_2d<rho,reuse,lazy>(left,right,gamma);
        else return fp_cuda_hllc_flux_y_2d<rho,reuse,lazy>(left,right,gamma);
    }
}

#include "local_faces.cuh"

template<int BX, int BY, int K, int S = 0, int F = 0>
struct FixedGeometry {
    static_assert((S==0 || S==1 || S==2 || S==4) && (F==0 || F==1 || F==2 || F==4));
    static_assert(BX > 0 && BY > 0 && (K == 1 || K == 2 || K == 4));
    static constexpr int height = BY*K;
    static constexpr int width = BX + 2*kWenoHalo, pitch = width + S;
    static constexpr int states = pitch*(height + 2*kWenoHalo);
    static constexpr int xfaces = (BX+1+F)*height;
    static constexpr int yfaces = (BX+F)*(height+1);
    static constexpr size_t bytes = sizeof(double4)*(states+xfaces+yfaces);
    static constexpr size_t dynamic = bytes > 48*1024 ? sizeof(double4)*states : 0;
};

template<class Table, bool Dynamic>
__device__ __forceinline__ Table& fixed_state_storage() {
    if constexpr (Dynamic) {
        extern __shared__ double4 fixed_state_scratch[];
        return *reinterpret_cast<Table*>(fixed_state_scratch);
    } else {
        __shared__ Table buffer;
        return buffer;
    }
}

template<int Mask, int BX, int F, class X, class Y>
__device__ __forceinline__ fp::Conservative2D fixed_difference(
    const X& fx, const Y& fy, int tx, int row, double inv_dx, double inv_dy) {
    const int xface = row*(BX+1+F) + tx;
    const int yface = row*(BX+F) + tx;
    if constexpr (Mask & EarlyDifference) {
        const auto r = fx[xface + 1], l = fx[xface];
        const double4 dx = make_double4(r.x-l.x, r.y-l.y, r.z-l.z, r.w-l.w);
        const auto u = fy[yface + BX + F], d = fy[yface];
        return {-inv_dx*dx.x - inv_dy*(u.x-d.x), -inv_dx*dx.y - inv_dy*(u.y-d.y),
                -inv_dx*dx.z - inv_dy*(u.z-d.z), -inv_dx*dx.w - inv_dy*(u.w-d.w)};
    }
    return weno3_flux_divergence(unpack_tile_state(fx[xface+1]), unpack_tile_state(fx[xface]),
                                 unpack_tile_state(fy[yface+BX+F]), unpack_tile_state(fy[yface]),
                                 inv_dx, inv_dy);
}

template<bool share_faces, int Mask = 0, int Layout = 0, int Global = 0,
         int BX = 16, int BY = 16, int K = 1, int S = 0, int F = 0,
         bool WarpFaces = false, bool Reload = false, bool SkipZeroTau = false, int Local = 0,
         bool ReturnCenter = false>
__device__ __forceinline__ fp::Conservative2D weno3_tiled_rhs(
    const fp::Conservative2D* cells, int nx, int ny, double gamma,
    double inv_dx, double inv_dy, int periodic, fp::Conservative2D* output = nullptr) {
    using G = FixedGeometry<BX,BY,K,S,F>;
    static_assert(!ReturnCenter || (share_faces && K == 1));
    static_assert(!SkipZeroTau || (share_faces && !WarpFaces && !Reload && !(Mask & FaceReuse)));
    static_assert(Local == 0 || (Local >= 1 && Local <= 7 && SkipZeroTau && K == 1));
    constexpr int pitch = G::pitch, threads = BX*BY;
    constexpr int mode = Local == 5 ? 2 : Local == 6 ? 3 : int(SkipZeroTau);
    const int x0 = blockIdx.x*BX, y0 = blockIdx.y*G::height;
    const int tx = threadIdx.x, ty = threadIdx.y, lane = ty*BX + tx;
    const int width = min(BX, nx-x0), height = min(G::height, ny-y0);
    static_assert(Layout >= 0 && Layout <= 3 && (share_faces || (Layout == 0 && K == 1)));
    using State = FixedTable<G::states, (Layout & 1) != 0>;
    auto& states = fixed_state_storage<State, (share_faces && G::dynamic != 0)>();
    // Padding changes shared addresses only. Keep logical cells and face assignments intact.
    for (int s = lane; s < G::width*(G::height+2*kWenoHalo); s += threads) {
        const int x = x0 + s % G::width - kWenoHalo;
        const int y = y0 + s / G::width - kWenoHalo;
        states.put(s + (s/G::width)*S, pack_tile_state(fp_cuda_sample_cell_2d<Global>(cells,nx,ny,x,y,periodic)));
    }
    __syncthreads();
    constexpr int interior = kWenoHalo*pitch + kWenoHalo;
    if constexpr (share_faces) {
        __shared__ FixedTable<G::xfaces, (Layout & 2) != 0> fx;
        __shared__ FixedTable<G::yfaces, (Layout & 2) != 0> fy;
        static_assert(sizeof(State) + sizeof(fx) + sizeof(fy) == G::bytes);
        constexpr int nx_faces = (BX+1)*G::height, ny_faces = BX*(G::height+1);
        if constexpr ((Local >= 1 && Local <= 3) || Local == 7) {
            local_face_loop<Local,Mask,BX,BY,F,pitch>(states,fx,fy,width,height,gamma);
        } else if constexpr (WarpFaces) {
            static_assert(threads == 256 && K == 1 && !Reload);
            // Each direction owns four whole warps. Compact the even/odd
            // warp IDs so each group covers face indices 0..127 per pass.
            const int warp = lane >> 5;
            const int group_lane = (warp >> 1)*32 + (lane & 31);
            if ((warp & 1) == 0) {
                for (int f = group_lane; f < nx_faces; f += threads/2) {
                    const int ix = f % (BX+1), jx = f / (BX+1);
                    if (ix <= width && jx < height)
                        fx.put(f + jx*F, pack_tile_state(weno3_tile_flux<true,Mask,pitch>(
                            states, interior + jx*pitch + ix - 1, gamma)));
                }
            } else {
                for (int f = group_lane; f < ny_faces; f += threads/2) {
                    const int iy = f % BX, jy = f / BX;
                    if (iy < width && jy <= height)
                        fy.put(f + jy*F, pack_tile_state(weno3_tile_flux<false,Mask,pitch>(
                            states, interior + (jy-1)*pitch + iy, gamma)));
                }
            }
        } else {
            constexpr int faces = nx_faces > ny_faces ? nx_faces : ny_faces;
            for (int f = lane; f < faces; f += threads) {
                const int ix = f % (BX+1), jx = f / (BX+1);
                // Policy 4 computes the full rectangular tile, including the
                // boundary-extended cells already loaded in a partial block.
                // The consumer below still guards every output cell.
                if (Local == 4 ? f < nx_faces : (ix <= width && jx < height))
                    fx.put(f + jx*F, pack_tile_state(fixed_face_flux<true,Mask,pitch,Reload,mode>(
                        states, interior + jx*pitch + ix - 1, gamma)));
                const int iy = f % BX, jy = f / BX;
                if (Local == 4 ? f < ny_faces : (iy < width && jy <= height))
                    fy.put(f + jy*F, pack_tile_state(fixed_face_flux<false,Mask,pitch,Reload,mode>(
                        states, interior + (jy-1)*pitch + iy, gamma)));
            }
        }
        // Every thread participates, including lanes serving only a neighbor's face.
        __syncthreads();
        if (tx >= width || ty >= height) return {};
        if constexpr (K == 1) {
            // The original tile remains live until the second barrier. The
            // fused caller passes a private scalar instead of a global RHS.
            if constexpr (ReturnCenter)
                *output = unpack_tile_state(states[interior + ty*pitch + tx]);
            return fixed_difference<Mask,BX,F>(fx,fy,tx,ty,inv_dx,inv_dy);
        } else {
            // Consume each valid row in place, including partial bottom tiles.
            #pragma unroll 1
            for (int row=ty; row<height; row+=BY) {
                const auto rhs = fixed_difference<Mask,BX,F>(fx,fy,tx,row,inv_dx,inv_dy);
                fp::fixed_store<Global>(output,size_t(y0+row)*nx+x0+tx,size_t(nx)*ny,rhs);
            }
            return {};
        }
    } else {
        if (tx >= width || ty >= height) return {};
        const int center = interior + ty*pitch + tx;
        return weno3_flux_divergence(weno3_tile_flux<true,0,pitch>(states, center, gamma),
                                     weno3_tile_flux<true,0,pitch>(states, center - 1, gamma),
                                     weno3_tile_flux<false,0,pitch>(states, center, gamma),
                                     weno3_tile_flux<false,0,pitch>(states, center - pitch, gamma), inv_dx, inv_dy);
    }
}

}  // namespace
