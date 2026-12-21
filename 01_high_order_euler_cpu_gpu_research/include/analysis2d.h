#pragma once

#include <string>
#include <vector>

#include "euler2d.h"

namespace fp {

// 1D三种norm误差
struct ErrorNorms2D {
    double l1_rho = 0.0;
    double l2_rho = 0.0;
    double linf_rho = 0.0;
};

// 通过数值解和参考解计算2D密度误差
ErrorNorms2D compute_density_error_2d(const Field2D& numerical, const Field2D& reference);
// 把2D误差范数打印到终端/屏幕上
void print_error_norms_2d(const ErrorNorms2D& norms);
// 估计2D收敛阶
double estimate_order_2d(double coarse_error, double fine_error);
// 根据一组网格分辨率 resolutions 和对应的一组误差 norms，打印一个2D收敛表
void print_convergence_table_2d(const std::vector<int>& resolutions,
                                const std::vector<ErrorNorms2D>& norms);
// 把2D收敛实验结果写到一个 CSV 文件里
void write_convergence_csv_2d(const std::string& path,
                              const std::vector<int>& resolutions,
                              const std::vector<ErrorNorms2D>& norms);

}  // namespace fp
