#include "analysis2d.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace fp {

// 2D 密度 rho 的误差
ErrorNorms2D compute_density_error_2d(const Field2D& numerical, const Field2D& reference) {
    // 检查场是否一致
    if (numerical.nx != reference.nx || numerical.ny != reference.ny) {
        throw std::runtime_error("2D numerical and reference fields must have the same size.");
    }

    // 2D 误差对象，先算1/N
    ErrorNorms2D norms;
    const double inv_n = 1.0 / static_cast<double>(numerical.cells.size());
    // 计算三种误差，存入误差对象
    for (std::size_t k = 0; k < numerical.cells.size(); ++k) {
        const double err = std::abs(numerical.cells[k].rho - reference.cells[k].rho);
        norms.l1_rho += err;
        norms.l2_rho += err * err;
        norms.linf_rho = std::max(norms.linf_rho, err);
    }

    // 使用平均误差
    norms.l1_rho *= inv_n;
    norms.l2_rho = std::sqrt(norms.l2_rho * inv_n);
    return norms;
}

// 把已经算好的 2D 误差范数打印到终端上
void print_error_norms_2d(const ErrorNorms2D& norms) {
    std::cout << "2D density error L1   : " << norms.l1_rho << "\n";
    std::cout << "2D density error L2   : " << norms.l2_rho << "\n";
    std::cout << "2D density error Linf : " << norms.linf_rho << "\n";
}

// 用粗网格误差和细网格误差来估计二维计算里的收敛阶数
double estimate_order_2d(double coarse_error, double fine_error) {
    if (coarse_error <= 0.0 || fine_error <= 0.0) {
        return 0.0;
    }
    return std::log2(coarse_error / fine_error);
}

// 把 2D 密度误差的收敛结果，按表格形式打印到终端
void print_convergence_table_2d(const std::vector<int>& resolutions,
                                const std::vector<ErrorNorms2D>& norms) {
    // 确保网格数一致
    if (resolutions.size() != norms.size()) {
        throw std::runtime_error("2D convergence table input sizes do not match.");
    }

    // 打印表格标题和首行
    std::cout << "\nConvergence table 2D (density)\n";
    std::cout << "n\tL1\t\torder(L1)\tL2\t\torder(L2)\tLinf\t\torder(Linf)\n";

    // 逐行打印每个分辨率的结果
    for (std::size_t i = 0; i < resolutions.size(); ++i) {
        // 打印分辨率，并设置保留六位的科学计数法，打印L1误差
        std::cout << resolutions[i] << "\t"
                  << std::scientific << std::setprecision(6) << norms[i].l1_rho << "\t";

        // 打印L1的order
        if (i == 0) {
            std::cout << "-\t\t";
        } else {
            std::cout << estimate_order_2d(norms[i - 1].l1_rho, norms[i].l1_rho) << "\t\t";
        }

        // 打印L2的误差和order
        std::cout << norms[i].l2_rho << "\t";
        if (i == 0) {
            std::cout << "-\t\t";
        } else {
            std::cout << estimate_order_2d(norms[i - 1].l2_rho, norms[i].l2_rho) << "\t\t";
        }

        // 打印L3的误差和order
        std::cout << norms[i].linf_rho << "\t";
        if (i == 0) {
            std::cout << "-";
        } else {
            std::cout << estimate_order_2d(norms[i - 1].linf_rho, norms[i].linf_rho);
        }
        std::cout << "\n";
    }

    // 重置设置
    std::cout << std::defaultfloat;
}

// 把二维收敛结果写成一个 CSV 文件
void write_convergence_csv_2d(const std::string& path,
                              const std::vector<int>& resolutions,
                              const std::vector<ErrorNorms2D>& norms) {
    // 检测网格数是否一致
    if (resolutions.size() != norms.size()) {
        throw std::runtime_error("2D convergence csv input sizes do not match.");
    }

    // 转化字符串为路径，并创建对应文件
    const std::filesystem::path output_path(path);
    if (output_path.has_parent_path()) {
        std::filesystem::create_directories(output_path.parent_path());
    }

    // 创建输出流对象并打开
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open 2D convergence csv file: " + path);
    }

    // 写入CSV第一行
    out << "n,l1_rho,order_l1,l2_rho,order_l2,linf_rho,order_linf\n";
    // 计算每个分辨率不同norm上的order
    for (std::size_t i = 0; i < resolutions.size(); ++i) {
        const double order_l1 = (i == 0) ? 0.0 : estimate_order_2d(norms[i - 1].l1_rho, norms[i].l1_rho);
        const double order_l2 = (i == 0) ? 0.0 : estimate_order_2d(norms[i - 1].l2_rho, norms[i].l2_rho);
        const double order_linf = (i == 0) ? 0.0 : estimate_order_2d(norms[i - 1].linf_rho, norms[i].linf_rho);

        // 把每行对应的分辨率，误差，阶数写入csv文件
        out << resolutions[i] << ','
            << norms[i].l1_rho << ','
            << order_l1 << ','
            << norms[i].l2_rho << ','
            << order_l2 << ','
            << norms[i].linf_rho << ','
            << order_linf << '\n';
    }
}

}  // namespace fp
