#pragma once

#include "../common/fixed_field.cuh"
#include "../common/rk_cell.cuh"
#include "../common/rk_updates.cuh"
#include <stdexcept>
#include <string>

namespace {

template<int From, int To>
__global__ void fixed_convert(const fp::Conservative2D* in, fp::Conservative2D* out, int n) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < size_t(n)) fp::fixed_store<To>(out,i,n,fp::fixed_load<From>(in,i,n));
}

template<int G>
__global__ void fixed_euler(const fp::Conservative2D* base, const fp::Conservative2D* rhs,
                            fp::Conservative2D* out, int n, double dt) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= size_t(n)) return;
    const auto q = fp::fixed_load<G>(base,i,n);
    fp::fixed_store<G>(out,i,n,rk_cell<RkStage::euler>(q,q,fp::fixed_load<G>(rhs,i,n),dt));
}

template<int G, RkStage Stage>
__global__ void fixed_blend(const fp::Conservative2D* base, const fp::Conservative2D* current,
                            const fp::Conservative2D* rhs, fp::Conservative2D* out, int n, double dt) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= size_t(n)) return;
    fp::fixed_store<G>(out,i,n,rk_cell<Stage>(fp::fixed_load<G>(base,i,n),
        fp::fixed_load<G>(current,i,n),fp::fixed_load<G>(rhs,i,n),dt));
}

struct FixedGlobal {
    int id = 0;
    size_t width = 1;
    using Convert = void (*)(const fp::Conservative2D*,fp::Conservative2D*,int);
    Convert pack = nullptr, unpack = nullptr;
    decltype(&fp::fp_cuda_add_scaled_2d_kernel) first = fp::fp_cuda_add_scaled_2d_kernel;
    decltype(&fp::fp_cuda_rk3_stage2_2d_kernel) middle = fp::fp_cuda_rk3_stage2_2d_kernel;
    decltype(&fp::fp_cuda_rk3_finalize_2d_kernel) last = fp::fp_cuda_rk3_finalize_2d_kernel;
};

template<int G>
FixedGlobal global_ops() {
    return {G, fp::fixed_width<G>(1),fixed_convert<0,G>,fixed_convert<G,0>,
            fixed_euler<G>,fixed_blend<G,RkStage::rk3_middle>,fixed_blend<G,RkStage::rk3_final>};
}

FixedGlobal select_global(const char* name) {
    if (!name || std::string(name)=="aos") return {};
#if defined(FP_FIXED_SET_global) || defined(FP_FIXED_SET_shape) || defined(FP_FIXED_SET_padding)
    const std::string s(name);
    if (s=="soa") return global_ops<1>();
    if (s=="aosoa32") return global_ops<2>();
    if (s=="aosoa8") return global_ops<3>();
    if (s=="aosoa16") return global_ops<4>();
#endif
    throw std::runtime_error("FP_WENO3_FIXED_GLOBAL requires aos or a supported FP_FIXED_SET=global layout");
}

}  // namespace
