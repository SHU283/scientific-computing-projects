#pragma once

#include <vector>

#include "config.h"
#include "euler1d.h"

namespace fp {

// 根据 config 里面写的 method / backend / problem 这些信息，
// 自动选一个合适的 1D 求解器 去运行，
// 然后把结果作为 SimulationResult1D 返回
SimulationResult1D run_selected_solver(const RuntimeConfig& config,
                                       const std::vector<Conservative1D>& initial_state);

}  // namespace fp
