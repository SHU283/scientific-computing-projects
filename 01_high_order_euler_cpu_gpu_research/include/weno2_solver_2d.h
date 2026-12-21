#pragma once

#include "config.h"
#include "euler2d.h"

namespace fp {

// 给定运行配置 config、二维网格 grid 和二维初始场 initial_state，
// 用 二维 WENO2 方法 跑一次模拟，
// 最后返回二维模拟结果 SimulationResult2D
SimulationResult2D run_weno2_2d(const RuntimeConfig& config, const Grid2D& grid, const Field2D& initial_state);

}  // namespace fp
