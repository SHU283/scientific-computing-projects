#pragma once
#include "euler2d.h"
#include <cuda_runtime.h>
#include <cstddef>

namespace opt {
using Q = fp::Conservative2D;
static_assert(sizeof(Q) == 4 * sizeof(double));

// width=0: AoS, width=count: SoA, otherwise groups of width cells.
// Use a real Q array for AoS. For the plane formats memory holds only doubles.
struct View {
    void* ptr;
    size_t width;
    __device__ __forceinline__ size_t offset(size_t i) const {
        size_t group = i / width;
        return 3 * group * width + i;
    }
    __device__ __forceinline__ Q load(size_t i) const {
        if (!width) return static_cast<const Q*>(ptr)[i];
        const double* p = static_cast<const double*>(ptr) + offset(i);
        return {p[0],p[width],p[2*width],p[3*width]};
    }
    __device__ __forceinline__ Q vector_load(size_t i) const {
        // cudaMalloc is aligned, every cell is 32 bytes. AoS only.
        const auto* p = reinterpret_cast<const double2*>(ptr) + 2*i;
        double2 a = p[0], b = p[1];
        return {a.x,a.y,b.x,b.y};
    }
    __device__ __forceinline__ void store(size_t i,Q q) const {
        if (!width) { static_cast<Q*>(ptr)[i] = q; return; }
        double* p = static_cast<double*>(ptr) + offset(i);
        p[0]=q.rho; p[width]=q.mom_x; p[2*width]=q.mom_y; p[3*width]=q.energy;
    }
};
struct Options {
    int state_soa=0, flux_soa=0, state_pad=0, flux_pad=0;
    int interior=0, skip_corners=0, vector_load=0, lifetime=0;
};
} // namespace opt
