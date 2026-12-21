#pragma once
#include "opt_pipeline.cuh"
#include "arithmetic.cuh"
namespace opt {
namespace {
__device__ __forceinline__ int coord(long long x,int n,int periodic) {
    if(!periodic) return x<0 ? 0 : x>=n ? n-1 : int(x);
    x%=n; return int(x<0?x+n:x);
}
// Cells outside the physical domain have to be filled from *this stage*.
// For outflow compute a ghost's update about its clamped interior center.
// Periodic ghosts instead evolve at the unwrapped local stencil location.
template<int A>
__device__ __noinline__ Q local_rhs(const Q* v,int s,Problem p) {
    auto xp=flux<A,true>(v[-1],v[0],v[1],v[2],p.gamma);
    auto xm=flux<A,true>(v[-2],v[-1],v[0],v[1],p.gamma);
    auto yp=flux<A,false>(v[-s],v[0],v[s],v[2*s],p.gamma);
    auto ym=flux<A,false>(v[-2*s],v[-s],v[0],v[s],p.gamma);
    return weno3_flux_divergence(xp,xm,yp,ym,p.ix,p.iy);
}
template<int Stages,int A>
__global__ void temporal_kernel(Task t) {
    constexpr int full=16+4*Stages;
    extern __shared__ __align__(16) unsigned char storage[];
    Q* a=reinterpret_cast<Q*>(storage);
    Q* b=a+full*full;
    int tid=threadIdx.x+16*threadIdx.y;
    const long long x0=blockIdx.x*16LL,y0=blockIdx.y*16LL;
    const auto p=t.p;
    for(int i=tid;i<full*full;i+=256) {
        const int x=coord(x0+i%full-2*Stages,p.nx,p.periodic);
        const int y=coord(y0+i/full-2*Stages,p.ny,p.periodic);
        a[i]=t.base.load(size_t(y)*p.nx+x);
    }
    __syncthreads();
    // Alternate two disjoint scratch arrays. U^n remains immutable in global
    // memory for both later RK bases even when scratch a is overwritten.
    #pragma unroll 1
    for(int j=1;j<=Stages;++j) {
        const int side=full-4*j, halo=2*(Stages-j);
        const int pitch=side+4;
        for(int i=tid;i<side*side;i+=256) {
            long long x=x0+i%side-halo,y=y0+i/side-halo;
            if(j==Stages && (x>=p.nx || y>=p.ny)) continue;
            int gx=coord(x,p.nx,p.periodic),gy=coord(y,p.ny,p.periodic);
            const size_t id=size_t(gy)*p.nx+gx;
            int ix=(p.periodic?x:gx)-x0+halo+2;
            int iy=(p.periodic?y:gy)-y0+halo+2;
            const Q* center=a+iy*pitch+ix;
            Q base=j==1?*center:t.base.load(id);
            Q updated=advance(j,base,*center,local_rhs<A>(center,pitch,p),t.dt);
            if(j==Stages) t.out.store(id,updated);
            else b[i]=updated;
        }
        __syncthreads();
        Q* tmp=a;a=b;b=tmp;
    }
}
template<int Stages,int A>
Launch temporal_launch(Problem p) {
    constexpr int w=16+4*Stages;
    constexpr size_t bytes=sizeof(Q)*(w*w+(w-4)*(w-4));
    int blocks;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,temporal_kernel<Stages,A>,256,bytes),"temporal resources");
    require(blocks>0,"temporal tile exceeds resource limits");
    return {reinterpret_cast<const void*>(temporal_kernel<Stages,A>),
            dim3(1+(p.nx-1)/16,1+(p.ny-1)/16),dim3(16,16),bytes};
}
}
Launch select_temporal(const OptimizationConfig& o,Problem p) {
    if(o.temporal==1) return o.arith?temporal_launch<2,1>(p):temporal_launch<2,0>(p);
    return o.arith?temporal_launch<3,1>(p):temporal_launch<3,0>(p);
}
} // namespace opt
