#pragma once

#include <vector>

namespace fp {

// 一维 Euler 方程的守恒变量。
struct Conservative1D {
    double rho = 0.0;
    double mom = 0.0;
    double energy = 0.0;
};

// 一维 Euler 方程的原始变量。
struct Primitive1D {
    double rho = 0.0;
    double u = 0.0;
    double p = 0.0;
};

// 一维模拟的结果对象
struct SimulationResult1D {
    // 每个单元中心的位置
    std::vector<double> x;
    // 这个存的是每个网格单元里的守恒量
    std::vector<Conservative1D> cells;
    // 最后模拟停止时的时间
    double final_time = 0.0;
    // 总共走了多少时间步
    int steps = 0;
};

// 让 Conservative1D 这种结构体也能像向量一样做加减乘除
Conservative1D operator+(const Conservative1D& a, const Conservative1D& b);
Conservative1D operator-(const Conservative1D& a, const Conservative1D& b);
Conservative1D operator*(double scalar, const Conservative1D& value);
Conservative1D operator*(const Conservative1D& value, double scalar);
Conservative1D operator/(const Conservative1D& value, double scalar);
Conservative1D& operator+=(Conservative1D& a, const Conservative1D& b);
Conservative1D& operator-=(Conservative1D& a, const Conservative1D& b);

// 把守恒变量 U=(ρ,ρu,E) 转成原始变量 W=(ρ,u,p)
Primitive1D conservative_to_primitive(const Conservative1D& u, double gamma);
// 把原始变量 (ρ,u,p) 转成守恒变量 (ρ,ρu,E)
Conservative1D primitive_to_conservative(const Primitive1D& w, double gamma);
// 计算物理通量 F(U)
Conservative1D physical_flux(const Conservative1D& u, double gamma);
// 计算声速
double sound_speed(const Primitive1D& w, double gamma);
// 给定界面左右两边状态，估计最大波速
double max_wave_speed(const Conservative1D& left, const Conservative1D& right, double gamma);
// HLL 数值通量
Conservative1D hll_flux(const Conservative1D& left, const Conservative1D& right, double gamma);
Conservative1D hllc_flux(const Conservative1D& left, const Conservative1D& right, double gamma);
// 限制器 limiter 函数
double minmod(double a, double b);

}  // namespace fp
