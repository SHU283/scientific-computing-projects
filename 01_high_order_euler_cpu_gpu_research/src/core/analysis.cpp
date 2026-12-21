#include "analysis.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace fp {

// 计算密度误差的函数，输入数值解和真实解
ErrorNorms1D compute_density_error(const SimulationResult1D& numerical,
                                   const SimulationResult1D& reference) {
    // 检查两个解单元格数量是否相同
    if (numerical.cells.size() != reference.cells.size()) {
        throw std::runtime_error("Numerical and reference solutions must have the same size.");
    }

    // 创建误差结果对象，并提前算出1/N
    ErrorNorms1D norms;
    const double inv_n = 1.0 / static_cast<double>(numerical.cells.size());

    // 遍历网格，计算差值
    for (std::size_t i = 0; i < numerical.cells.size(); ++i) {
        // 当前cell的密度差值
        const double err = std::abs(numerical.cells[i].rho - reference.cells[i].rho);
        norms.l1_rho += err;
        norms.l2_rho += err * err;
        norms.linf_rho = std::max(norms.linf_rho, err);
    }

    // 循环结束后，把 L1变成平均误差
    norms.l1_rho *= inv_n;
    // 把L2变成均方根误差
    norms.l2_rho = std::sqrt(norms.l2_rho * inv_n);
    return norms;
}

// 输出三个误差结果
void print_error_norms(const ErrorNorms1D& norms) {
    std::cout << "density error L1   : " << norms.l1_rho << "\n";
    std::cout << "density error L2   : " << norms.l2_rho << "\n";
    std::cout << "density error Linf : " << norms.linf_rho << "\n";
}

// 阶数判断：coarse_error：粗网格下的误差；fine_error：细网格
double estimate_order(double coarse_error, double fine_error) {
    if (coarse_error <= 0.0 || fine_error <= 0.0) {
        return 0.0;
    }
    return std::log2(coarse_error / fine_error);
}

// 把不同分辨率下的误差结果整理成一张收敛表打印出来，输入是分辨率和对应误差
void print_convergence_table(const std::vector<int>& resolutions,
                             const std::vector<ErrorNorms1D>& norms) {
    // 检查长度是否一致
    if (resolutions.size() != norms.size()) {
        throw std::runtime_error("Convergence table input sizes do not match.");
    }

    // 打印表头标题
    std::cout << "\nConvergence table (density)\n";
    // 打印列名
    std::cout << "nx\tL1\t\torder(L1)\tL2\t\torder(L2)\tLinf\t\torder(Linf)\n";

    // 开始逐行打印每个分辨率的数据
    for (std::size_t i = 0; i < resolutions.size(); ++i) {
        // 打印当前网格数
        std::cout << resolutions[i] << "\t"
                  // 打印对应L1范数，用科学计数法输出，保留 6 位有效显示精度
                  << std::scientific << std::setprecision(6) << norms[i].l1_rho << "\t";

        // 打印 order(L1)，第一行忽略
        if (i == 0) {
            std::cout << "-\t\t";
        } else {
            // 拿前一层和当前层的误差去估计阶数
            std::cout << estimate_order(norms[i - 1].l1_rho, norms[i].l1_rho) << "\t\t";
        }

        // 打印当前 L2 误差
        std::cout << norms[i].l2_rho << "\t";
        // 打印 order(L2)
        if (i == 0) {
            std::cout << "-\t\t";
        } else {
            std::cout << estimate_order(norms[i - 1].l2_rho, norms[i].l2_rho) << "\t\t";
        }

        // 打印当前 Linf 误差
        std::cout << norms[i].linf_rho << "\t";
        // 打印 order(Linf)
        if (i == 0) {
            std::cout << "-";
        } else {
            std::cout << estimate_order(norms[i - 1].linf_rho, norms[i].linf_rho);
        }
        // 换行
        std::cout << "\n";
    }

    // 最后恢复默认输出格式，因为前面设置了std::scientific等
    std::cout << std::defaultfloat;
}


/*

打印类似表格：
Convergence table (density)
nx    L1         order(L1)   L2         order(L2)   Linf       order(Linf)
50    1.23e-02   -           1.45e-02   -           2.00e-02   -
100   3.10e-03   1.99        3.70e-03   1.97        5.20e-03   1.94
200   7.80e-04   1.99        9.40e-04   1.98        1.35e-03   1.95

*/

// 把收敛表写进一个 CSV 文件里
// 输入是文件路径，分辨率列表，和分辨率对应误差值
void write_convergence_csv(const std::string& path,
                           const std::vector<int>& resolutions,
                           const std::vector<ErrorNorms1D>& norms) {
    if (resolutions.size() != norms.size()) {
        throw std::runtime_error("Convergence csv input sizes do not match.");
    }

    // 把普通字符串 path 包装成 C++17 的文件系统路径对象，数据类型从字符串变文件路径
    const std::filesystem::path output_path(path);
    // 如果父目录存在这一层需求，就先创建目录，防止不存在目录的时候报错
    if (output_path.has_parent_path()) {
        std::filesystem::create_directories(output_path.parent_path());
    }

    // 打开输出文件，准备了一个输出流文件out
    std::ofstream out(path);
    // 检查文件有没有成功打开
    if (!out) {
        throw std::runtime_error("Failed to open convergence csv file: " + path);
    }

    // 先写 CSV 表头
    out << "nx,l1_rho,order_l1,l2_rho,order_l2,linf_rho,order_linf\n";

    // 遍历每个分辨率，逐行写数据
    for (std::size_t i = 0; i < resolutions.size(); ++i) {
        // 先算这一行要写的三个 order
        const double order_l1 = (i == 0) ? 0.0 : estimate_order(norms[i - 1].l1_rho, norms[i].l1_rho);
        const double order_l2 = (i == 0) ? 0.0 : estimate_order(norms[i - 1].l2_rho, norms[i].l2_rho);
        const double order_linf = (i == 0) ? 0.0 : estimate_order(norms[i - 1].linf_rho, norms[i].linf_rho);

        // 把这一行写进 CSV
        out << resolutions[i] << ","
            << norms[i].l1_rho << ","
            << order_l1 << ","
            << norms[i].l2_rho << ","
            << order_l2 << ","
            << norms[i].linf_rho << ","
            << order_linf << "\n";
    }
}

}  // namespace fp
