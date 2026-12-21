#pragma once

#include <vector>

#include "config.h"
#include "euler1d.h"

namespace fp {

// 用 WENO3 空间重构 + RK3 时间推进 来跑一个一维模拟
SimulationResult1D run_weno3_rk3_1d(const RuntimeConfig& config,
                                    const std::vector<Conservative1D>& initial_state);

}  // namespace fp
