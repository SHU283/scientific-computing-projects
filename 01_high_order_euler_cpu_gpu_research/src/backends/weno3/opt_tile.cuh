#pragma once
#include "opt_types.cuh"
#include "arithmetic.cuh"
#include "spatial.cuh"

namespace opt {

// Strides are uniform across the CTA. Both layouts use the same padded pitch
// in cells; each has exactly pitch * rows * 4 FP64 slots.
struct SharedField {
    double* p;
    int pitch, step, plane;

    __device__ SharedField(double* start, int pitch_, int rows, int soa)
        : p(start), pitch(pitch_), step(soa ? 1 : 4), plane(soa ? rows*pitch_ : 1) {}
    __device__ __forceinline__ Q get(int x, int y) const {
        const double* q = p + (y*pitch+x)*step;
        return {q[0],q[plane],q[2*plane],q[3*plane]};
    }
    __device__ __forceinline__ void put(int x, int y, Q v) const {
        double* q = p + (y*pitch+x)*step;
        q[0]=v.rho; q[plane]=v.mom_x; q[2*plane]=v.mom_y; q[3*plane]=v.energy;
    }
};

__device__ __forceinline__ int halo_coord(long long i, int extent, int periodic) {
    if (!periodic) return i < 0 ? 0 : i >= extent ? extent-1 : int(i);
    while (i < 0) i += extent;
    while (i >= extent) i -= extent;
    return int(i);
}

template<bool Next>
__device__ __forceinline__ Q exchange_x(Q q) {
    constexpr unsigned mask = 0xffffffffu;
    if constexpr (Next)
        return {__shfl_down_sync(mask,q.rho,1), __shfl_down_sync(mask,q.mom_x,1),
                __shfl_down_sync(mask,q.mom_y,1), __shfl_down_sync(mask,q.energy,1)};
    else
        return {__shfl_up_sync(mask,q.rho,1), __shfl_up_sync(mask,q.mom_x,1),
                __shfl_up_sync(mask,q.mom_y,1), __shfl_up_sync(mask,q.energy,1)};
}

__device__ __forceinline__ Q x_difference(Q r, Q l) {
    return {r.rho-l.rho,r.mom_x-l.mom_x,r.mom_y-l.mom_y,r.energy-l.energy};
}

// Keep the original contraction opportunity. Do not round the x term to a
// scaled partial RHS before combining it with the y difference.
__device__ __forceinline__ Q finish_difference(Q dx, Q u, Q d, double ix, double iy) {
    return {-ix*dx.rho-iy*(u.rho-d.rho),-ix*dx.mom_x-iy*(u.mom_x-d.mom_x),
            -ix*dx.mom_y-iy*(u.mom_y-d.mom_y),-ix*dx.energy-iy*(u.energy-d.energy)};
}

template<int BX, int BY, int F, int A, int Coarse=1>
struct Tile {
    static_assert(BX>0 && BY>0 && BX*BY<=1024 && Coarse>0);
    static_assert(F>=0 && F<=3 && (F<2 || (BX==32 && Coarse==1)));
    static constexpr int H = BY*Coarse, T = BX*BY;
    static constexpr int SW = BX+4, SH = H+4;

    __host__ __device__ static size_t bytes(const Options& o) {
        const int ns = (SW+o.state_pad)*SH;
        const int nx = (BX+1+o.flux_pad)*H, ny = (BX+o.flux_pad)*(H+1);
        return sizeof(Q) * (ns + (F==0 ? nx+ny : F==1 ? (nx>ny ? nx : ny) : ny));
    }

    // (x,y) is a face index relative to the inner tile. The two adjacent
    // centers in shared coordinates are (x+1,y+2),(x+2,y+2) for x faces.
    template<bool X>
    __device__ __forceinline__ static Q face(SharedField s, int x, int y, double gamma) {
        constexpr int i = X ? 1 : 0, j = X ? 0 : 1;
        x+=2; y+=2;
        return flux<A,X>(s.get(x-2*i,y-2*j),s.get(x-i,y-j),
                         s.get(x,y),s.get(x+i,y+j),gamma);
    }

    // Cell-pair reuse in x needs a second shuffle for the state on the
    // opposite side of each interface. A warp never consumes a dummy lane.
    __device__ __forceinline__ static Q row_difference(
            SharedField s,int x,int y,int w,int h,double gamma) {
        const bool good = x<w && y<h;
        Q right{};
        if constexpr (F==3) {
            Q l{},r{};
            if (good) cell_pair<A>(s.get(x+1,y+2),s.get(x+2,y+2),s.get(x+3,y+2),l,r);
            Q other = exchange_x<true>(l);
            if (good) {
                if (x+1==w) {
                    Q unused;
                    cell_pair<A>(s.get(x+2,y+2),s.get(x+3,y+2),s.get(x+4,y+2),other,unused);
                }
                right = riemann<A,true>(r,other,s.get(x+2,y+2),s.get(x+3,y+2),gamma);
            }
        } else {
            if (good) right = face<true>(s,x+1,y,gamma);
        }
        Q left = exchange_x<false>(right);
        if (good && x==0) left = face<true>(s,0,y,gamma);
        return x_difference(right,left);
    }

    __device__ __forceinline__ static void cell_faces_y(
            SharedField s,SharedField fy,int x,int y,int w,int h,double gamma) {
        const bool good = x<w && y<h;
        Q lower{}, upper{}, other{};
        if (good) {
            cell_pair<A>(s.get(x+2,y+1),s.get(x+2,y+2),s.get(x+2,y+3),lower,upper);
            fy.put(x,y,lower);
        }
        __syncthreads();
        if (good) {
            if (y+1<h) other=fy.get(x,y+1);
            else {
                Q unused;
                cell_pair<A>(s.get(x+2,y+2),s.get(x+2,y+3),s.get(x+2,y+4),other,unused);
            }
        }
        __syncthreads(); // Last read of reconstructed states precedes flux writes.
        if (good) {
            fy.put(x,y+1,riemann<A,false>(upper,other,s.get(x+2,y+2),s.get(x+2,y+3),gamma));
            if (y==0) fy.put(x,0,face<false>(s,x,0,gamma));
        }
    }

    __device__ __forceinline__ static void run(View input,int nx,int ny,double gamma,
            double inv_dx,double inv_dy,int periodic,const Options& o,unsigned char* smem,
            Q (&rhs)[Coarse],Q (&centers)[Coarse]) {
        const int tx=threadIdx.x, ty=threadIdx.y, tid=ty*BX+tx;
        const int x0=blockIdx.x*BX, y0=blockIdx.y*H;
        const int w=min(BX,nx-x0), h=min(H,ny-y0);
        double* data=reinterpret_cast<double*>(smem);
        SharedField s(data,SW+o.state_pad,SH,o.state_soa);
        double* faces=data+4*s.pitch*SH;
        SharedField fx(faces,BX+1+o.flux_pad,H,o.flux_soa);
        SharedField fy(faces+(F==0 ? 4*fx.pitch*H : 0),BX+o.flux_pad,H+1,o.flux_soa);

        const bool direct=o.interior && x0>=2 && y0>=2 && nx-x0>=BX+2 && ny-y0>=H+2;
        for (int i=tid;i<SW*SH;i+=T) {
            const int x=i%SW, y=i/SW;
            // No x face reads a halo row; no y face reads a halo column.
            if (o.skip_corners && (x<2 || x>=w+2) && (y<2 || y>=h+2)) continue;
            const int ix=direct ? x0+x-2 : halo_coord((long long)x0+x-2,nx,periodic);
            const int iy=direct ? y0+y-2 : halo_coord((long long)y0+y-2,ny,periodic);
            const size_t idx=size_t(iy)*nx+ix;
            s.put(x,y,o.vector_load ? input.vector_load(idx) : input.load(idx));
        }
        __syncthreads();

        if constexpr (F<2) {
            for (int i=tid;i<(BX+1)*H;i+=T) {
                const int x=i%(BX+1), y=i/(BX+1);
                if (x<=w && y<h) fx.put(x,y,face<true>(s,x,y,gamma));
            }
            if constexpr (F==1) __syncthreads();
        }
        #pragma unroll
        for (int k=0;k<Coarse;++k) {
            const int y=ty+k*BY;
            rhs[k]={};
            centers[k]=tx<w && y<h ? s.get(tx+2,y+2) : Q{};
            if constexpr (F==1) {
                if (tx<w && y<h) rhs[k]=x_difference(fx.get(tx+1,y),fx.get(tx,y));
            } else if constexpr (F>=2) {
                rhs[k]=row_difference(s,tx,y,w,h,gamma);
            }
        }
        if constexpr (F==1) __syncthreads(); // Never overwrite a neighbor's x flux early.

        if constexpr (F==3) cell_faces_y(s,fy,tx,ty,w,h,gamma);
        else {
            for (int i=tid;i<BX*(H+1);i+=T) {
                const int x=i%BX,y=i/BX;
                if (x<w && y<=h) fy.put(x,y,face<false>(s,x,y,gamma));
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k=0;k<Coarse;++k) {
            const int y=ty+k*BY;
            if (tx>=w || y>=h) { rhs[k]={}; continue; }
            if constexpr (F==0) {
                if (!o.lifetime) {
                    rhs[k]=weno3_flux_divergence(fx.get(tx+1,y),fx.get(tx,y),
                                                  fy.get(tx,y+1),fy.get(tx,y),inv_dx,inv_dy);
                    continue;
                }
                rhs[k]=x_difference(fx.get(tx+1,y),fx.get(tx,y));
            }
            rhs[k]=finish_difference(rhs[k],fy.get(tx,y+1),fy.get(tx,y),inv_dx,inv_dy);
        }
    }
};

} // namespace opt
