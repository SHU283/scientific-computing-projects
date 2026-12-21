#pragma once
#include "opt_config.cuh"
#include "../common/rk_cell.cuh"
#include "../common/cfl_atomic.cuh"
#include "../common/euler_2d.cuh"

namespace opt {
using Word=fp::CflWord;
inline void check(cudaError_t rc,const char* where) {
    if (rc!=cudaSuccess) throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(rc));
}
struct Problem {
    int nx,ny,periodic,max_steps;
    double gamma,ix,iy,cfl,stop;
};
struct Clock {
    double time=0,dt=0,mx=0,my=0;
    int step=0,done=0,error=0;
};
struct Maxima {
    Word *x,*y;
    double2* partial;
};
struct Task {
    Problem p;
    Options o;
    View base,in,out;
    Clock* clock;
    double dt;
    int stage;  // 0 is split RHS. 1,2,3 perform fused updates.
    int deep,cf;
    Maxima next;
};
struct Launch {
    const void* fn;
    dim3 grid,block;
    size_t bytes;
    void submit(Task t,cudaStream_t stream) const {
        void* params[]={&t};
        check(cudaLaunchKernel(fn,grid,block,params,bytes,stream),"experimental spatial launch");
    }
};
Launch select_tile(const OptimizationConfig&,Problem);
Launch select_temporal(const OptimizationConfig&,Problem);

__device__ __forceinline__ Q advance(int stage,Q base,Q now,Q rhs,double dt) {
    if (stage==1) return rk_cell<RkStage::euler>(base,now,rhs,dt);
    if (stage==2) return rk_cell<RkStage::rk3_middle>(base,now,rhs,dt);
    return rk_cell<RkStage::rk3_final>(base,now,rhs,dt);
}
__device__ __forceinline__ double2 speed(Q u,double gamma) {
    const auto w=fp_cuda_conservative_to_primitive_2d(u,gamma);
    const double c=fp_cuda_sound_speed_2d(w,gamma);
    return make_double2(fmax(0.,fabs(w.u)+c),fmax(0.,fabs(w.v)+c));
}
} // namespace opt
