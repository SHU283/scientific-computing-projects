#pragma once

#include <vector>

#include "config.h"
#include "euler1d.h"

namespace fp {

// 运行一维 Godunov 求解器跑一次1D模拟
SimulationResult1D run_godunov_1d(const RuntimeConfig& config,
                                  const std::vector<Conservative1D>& initial_state);

}  // namespace fp
