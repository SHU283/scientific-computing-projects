#pragma once

#include "config.h"
#include "euler2d.h"

namespace fp {

// 用 二维MUSCL 方法跑一次2D模拟
SimulationResult2D run_muscl_2d(const RuntimeConfig& config, const Grid2D& grid, const Field2D& initial_state);

}  // namespace fp
