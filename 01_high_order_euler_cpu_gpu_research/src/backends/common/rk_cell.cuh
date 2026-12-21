#pragma once

#include "euler2d.h"
#include <cuda_runtime.h>

namespace {

enum class RkStage { euler, rk2_final, rk3_middle, rk3_final };

template<RkStage stage>
__device__ __forceinline__ double rk_component(double base, double current, double rhs, double dt) {
    const double advanced = current + dt * rhs;
    if constexpr (stage == RkStage::euler) return advanced;
    if constexpr (stage == RkStage::rk2_final) return 0.5 * base + 0.5 * advanced;
    if constexpr (stage == RkStage::rk3_middle) return 0.75 * base + 0.25 * advanced;
    return (1.0 / 3.0) * base + (2.0 / 3.0) * advanced;
}

template<RkStage stage>
__device__ __forceinline__ fp::Conservative2D rk_cell(
    const fp::Conservative2D& base, const fp::Conservative2D& current,
    const fp::Conservative2D& rhs, double dt) {
    return {rk_component<stage>(base.rho, current.rho, rhs.rho, dt),
            rk_component<stage>(base.mom_x, current.mom_x, rhs.mom_x, dt),
            rk_component<stage>(base.mom_y, current.mom_y, rhs.mom_y, dt),
            rk_component<stage>(base.energy, current.energy, rhs.energy, dt)};
}

}  // namespace
