#pragma once

#include <vector>

#include "config.h"
#include "euler1d.h"

namespace fp {

// 给定运行配置和一维初始状态，
// 用 WENO2 空间重构 + RK2 时间推进 的一维方法跑一次模拟，
// 最后返回 SimulationResult1D 结果
SimulationResult1D run_weno2_rk2_1d(const RuntimeConfig& config,
                                    const std::vector<Conservative1D>& initial_state);

}  // namespace fp
