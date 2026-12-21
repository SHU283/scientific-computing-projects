#pragma once

#include <string>
#include <vector>

#include "euler1d.h"

namespace fp {

// 1D三种norm误差
struct ErrorNorms1D {
    double l1_rho = 0.0;
    double l2_rho = 0.0;
    double linf_rho = 0.0;
};

// 通过数值解和参考解计算1D密度误差
ErrorNorms1D compute_density_error(const SimulationResult1D& numerical,
                                   const SimulationResult1D& reference);
// 把1D误差范数打印到终端/屏幕上
void print_error_norms(const ErrorNorms1D& norms);
// 估计1D收敛阶
double estimate_order(double coarse_error, double fine_error);
// 根据一组网格分辨率 resolutions 和对应的一组误差 norms，打印一个1D收敛表
void print_convergence_table(const std::vector<int>& resolutions,
                             const std::vector<ErrorNorms1D>& norms);
// 把1D收敛实验结果写到一个 CSV 文件里
void write_convergence_csv(const std::string& path,
                           const std::vector<int>& resolutions,
                           const std::vector<ErrorNorms1D>& norms);

}  // namespace fp
