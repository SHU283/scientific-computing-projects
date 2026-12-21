#pragma once

#include <vector>

#include "config.h"
#include "euler1d.h"

namespace fp {

// 总入口函数，根据 config.problem 里写的是哪个问题，自动选择对应的初值生成函数，可能返回下三函数中一个
std::vector<Conservative1D> make_initial_condition(const RuntimeConfig& config);
// 这个是专门生成 Sod shock tube 初值的
std::vector<Conservative1D> make_sod_initial_condition(const RuntimeConfig& config);
// 这个函数是生成 一维平滑平流问题 的初值
std::vector<Conservative1D> make_smooth_advection_initial_condition(const RuntimeConfig& config);
// 这个函数也是生成平流类问题初值，不过这里名字表明是 Gaussian 形式
std::vector<Conservative1D> make_gaussian_advection_initial_condition(const RuntimeConfig& config);
// 给定问题配置和某个时刻 time，生成这个问题在该时刻的精确解/参考解
SimulationResult1D make_exact_solution(const RuntimeConfig& config, double time);

}  // namespace fp
