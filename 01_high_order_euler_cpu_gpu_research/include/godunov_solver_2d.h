#pragma once

#include "config.h"
#include "euler2d.h"

namespace fp {

// 运行二维 Godunov 求解器跑一次2D模拟
SimulationResult2D run_godunov_2d(const RuntimeConfig& config, const Grid2D& grid, const Field2D& initial_state);

}  // namespace fp
