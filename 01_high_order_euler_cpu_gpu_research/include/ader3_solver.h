#pragma once

#include <vector>

#include "config.h"
#include "euler1d.h"

namespace fp {

// 运行一个 1D 的 ADER-3 求解器
SimulationResult1D run_ader3_1d(
    const RuntimeConfig& config,
    const std::vector<Conservative1D>& initial_state);

}  // namespace fp
