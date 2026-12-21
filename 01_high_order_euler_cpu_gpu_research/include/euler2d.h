#pragma once

#include <vector>

namespace fp {

// 二维欧拉方程的守恒变量
struct Conservative2D {
    double rho = 0.0;
    double mom_x = 0.0;
    double mom_y = 0.0;
    double energy = 0.0;
};

// 二维原始变量
struct Primitive2D {
    double rho = 0.0;
    double u = 0.0;
    double v = 0.0;
    double p = 0.0;
};

// 二维网格信息
struct Grid2D {
    // x,y 方向有多少个格子
    int nx = 0;
    int ny = 0;
    // x,y 方向区间：[x_min, x_max]
    double x_min = 0.0;
    double x_max = 1.0;
    double y_min = 0.0;
    double y_max = 1.0;
};

// 一个二维守恒量场总概括，xy总格数和存放的数据
struct Field2D {
    int nx = 0;
    int ny = 0;
    std::vector<Conservative2D> cells;

    // 当你对一个可修改的 Field2D 对象写 field(i, j) 时，返回这个二维位置 (i,j) 上那个 Conservative2D 单元的引用
    Conservative2D& operator()(int i, int j);
    const Conservative2D& operator()(int i, int j) const;
};

// 二维模拟结果对象
struct SimulationResult2D {
    // 这次计算用的二维网格信息
    Grid2D grid;
    // 最终算出来的二维守恒量场
    Field2D field;
    // 最后跑到哪个时刻
    double final_time = 0.0;
    // 一共走了多少时间步
    int steps = 0;
};

// 守恒变量 → 原始变量
Primitive2D conservative_to_primitive(const Conservative2D& u, double gamma);
// 原始变量 → 守恒变量
Conservative2D primitive_to_conservative(const Primitive2D& w, double gamma);
// 计算二维欧拉方程在 x,y 方向 的物理通量
Conservative2D physical_flux_x(const Conservative2D& u, double gamma);
Conservative2D physical_flux_y(const Conservative2D& u, double gamma);
// 算声速
double sound_speed(const Primitive2D& w, double gamma);
// 估计这个状态在 x,y 方向 的最大信号传播速度
double max_signal_speed_x(const Conservative2D& u, double gamma);
double max_signal_speed_y(const Conservative2D& u, double gamma);
// 给 Conservative2D 定义加减乘除，重载
Conservative2D operator+(const Conservative2D& a, const Conservative2D& b);
Conservative2D operator-(const Conservative2D& a, const Conservative2D& b);
Conservative2D operator*(double scalar, const Conservative2D& value);
Conservative2D operator*(const Conservative2D& value, double scalar);
Conservative2D operator/(const Conservative2D& value, double scalar);
// 二维模块里的 minmod limiter
double minmod_2d(double a, double b);
// x 方向 Rusanov 数值通量
Conservative2D rusanov_flux_x(const Conservative2D& left, const Conservative2D& right, double gamma);
Conservative2D rusanov_flux_y(const Conservative2D& bottom, const Conservative2D& top, double gamma);
Conservative2D hllc_flux_x(const Conservative2D& left, const Conservative2D& right, double gamma);
Conservative2D hllc_flux_y(const Conservative2D& bottom, const Conservative2D& top, double gamma);
// 根据网格信息计算 x,y 方向网格步长
double dx(const Grid2D& grid);
double dy(const Grid2D& grid);
// 返回第 i 个 x,y 方向单元中心坐标
double x_center(const Grid2D& grid, int i);
double y_center(const Grid2D& grid, int j);

}  // namespace fp
