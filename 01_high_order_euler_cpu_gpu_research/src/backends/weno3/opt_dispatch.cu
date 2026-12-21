#include "opt_pipeline.cuh"
#include "opt_tile.cuh"
#include "../common/cfl_reduction.cuh"
namespace opt {
namespace {
template<int N>
__device__ __forceinline__ void publish(double2 pair,int tid,int kind,Maxima next) {
    // N is a multiple of 32. Use the linear tid also for the first warp.
    __shared__ double2 values[N/32];
    const int warp=tid/32,lane=tid%32;
    pair=warp_max_speed<32>(pair,0xffffffffu);
    if (!lane) values[warp]=pair;
    __syncthreads();
    if (warp==0) {
        pair=warp_max_speed<32>(lane<N/32?values[lane]:make_double2(0.,0.),0xffffffffu);
        if (!lane) {
            if (kind==1) {
                fp::cfl_atomic_update<false>(next.x,pair.x);
                fp::cfl_atomic_update<false>(next.y,pair.y);
            } else next.partial[blockIdx.y*gridDim.x+blockIdx.x]=pair;
        }
    }
}

template<class Block,int K>
__device__
#if FP_NOINLINE
__noinline__
#else
__forceinline__
#endif
void compute(Task t,unsigned char* sm,Q (&rhs)[K],Q (&center)[K]) {
    Block::run(t.in,t.p.nx,t.p.ny,t.p.gamma,t.p.ix,t.p.iy,t.p.periodic,t.o,sm,rhs,center);
}

template<int X,int Y,int F,int A,int K>
__global__
#if FP_LAUNCH_BOUNDS
__launch_bounds__(X*Y,2)
#endif
void spatial(Task t) {
    if (t.clock && t.clock->done) return;
    extern __shared__ __align__(16) unsigned char sm[];
    Q rhs[K],center[K];
    compute<Tile<X,Y,F,A,K>,K>(t,sm,rhs,center);
    double2 maximum=make_double2(0.,0.);
    const int x=blockIdx.x*X+threadIdx.x;
    const double dt=t.clock?t.clock->dt:t.dt;
    #pragma unroll
    for(int k=0;k<K;++k) {
        const int y=blockIdx.y*(Y*K)+threadIdx.y+k*Y;
        if(x<t.p.nx && y<t.p.ny) {
            const size_t i=size_t(y)*t.p.nx+x;
            Q v=rhs[k];
            if(t.stage) {
                Q current=t.deep?center[k]:t.in.load(i);
                // Stage 3 reads only this thread's base cell. No restrict alias.
                Q base=t.stage==1?current:t.base.load(i);
                v=advance(t.stage,base,current,rhs[k],dt);
            }
            t.out.store(i,v);
            if(t.cf) maximum=DirectionalMax{}(maximum,speed(v,t.p.gamma));
        }
    }
    if(t.cf) publish<X*Y>(maximum,threadIdx.y*X+threadIdx.x,t.cf,t.next);
}

template<int X,int Y,int F,int A,int K=1>
Launch make(const OptimizationConfig& o,Problem p) {
    auto fn=spatial<X,Y,F,A,K>;
    size_t bytes=Tile<X,Y,F,A,K>::bytes(o.mem);
    cudaFuncAttributes attr{};
    check(cudaFuncGetAttributes(&attr,fn),"spatial attributes");
    int dev,limit,normal,rows;
    check(cudaGetDevice(&dev),"device");
    check(cudaDeviceGetAttribute(&limit,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev),"opt-in shared memory");
    check(cudaDeviceGetAttribute(&normal,cudaDevAttrMaxSharedMemoryPerBlock,dev),"shared memory");
    check(cudaDeviceGetAttribute(&rows,cudaDevAttrMaxGridDimY,dev),"grid height");
    require(X*Y<=attr.maxThreadsPerBlock && (p.ny-1)/(Y*K)<rows,"block/grid exceeds hardware limits");
    require(bytes+attr.sharedSizeBytes<=size_t(std::max(limit,normal)),"tile exceeds shared memory limit");
    if(bytes+attr.sharedSizeBytes>size_t(normal))
        check(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,int(bytes)),"opt-in tile");
    int blocks;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,X*Y,bytes),"occupancy check");
    require(blocks>0,"no resident block fits (registers/shared memory)");
    if (std::getenv("FP_OPT_PRINT") && std::string(std::getenv("FP_OPT_PRINT"))=="1")
        std::cerr<<"WENO_RESOURCE registers="<<attr.numRegs<<" static_shared="<<attr.sharedSizeBytes
                 <<" dynamic_shared="<<bytes<<" local="<<attr.localSizeBytes<<" blocks_per_sm="<<blocks<<"\n";
    return {reinterpret_cast<const void*>(fn),dim3(1+(p.nx-1)/X,1+(p.ny-1)/(Y*K)),dim3(X,Y),bytes};
}
} // namespace
Launch select_tile(const OptimizationConfig& o, Problem p) {
    const int a=o.arith;
    if(o.coarse==2) return make<16,8,0,0,2>(o,p);
    if(o.coarse==4) return make<16,4,0,0,4>(o,p);
    if(o.bx==16 && o.by==16 && !o.flux) {
        switch(a) {
#define ARITH(M) case M: return make<16,16,0,M>(o,p)
            ARITH(0); ARITH(1); ARITH(2); ARITH(3); ARITH(4); ARITH(5); ARITH(8);
            ARITH(16); ARITH(17); ARITH(20); ARITH(21); ARITH(32); ARITH(33);
            ARITH(37); ARITH(49); ARITH(52); ARITH(53); ARITH(63);
            // W2 (mask 2 above) plus each nonempty subset of HLLC bits 4, 8, 16.
            ARITH(6); ARITH(10); ARITH(14); ARITH(18); ARITH(22); ARITH(26); ARITH(30);
#undef ARITH
        }
    }
    if(o.bx==32 && o.by==8 && (o.flux==0 || o.flux==2)) {
#define ROW(M) if(a==M) return o.flux?make<32,8,2,M>(o,p):make<32,8,0,M>(o,p)
        ROW(0); ROW(1); ROW(5); ROW(21);
#undef ROW
    }
    if(!a) {
        if(o.flux==3) return make<32,8,3,0>(o,p);
        if(o.flux==1 && o.bx==16 && o.by==16) return make<16,16,1,0>(o,p);
        if(o.flux==1 && o.bx==32 && o.by==8) return make<32,8,1,0>(o,p);
        if(!o.flux) {
#define SHAPE(X,Y) if(o.bx==X && o.by==Y) return make<X,Y,0,0>(o,p)
            SHAPE(8,8); SHAPE(16,8); SHAPE(32,4); SHAPE(8,32); SHAPE(32,16);
#undef SHAPE
        }
    }
    throw std::runtime_error("Unsupported arithmetic/block/flux specialization:"+o.description);
}
} // namespace opt
