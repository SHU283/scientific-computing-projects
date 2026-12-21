#pragma once

#include <string>
#include <string_view>

namespace fp {

// 运行参数集合,它里面每一个成员，都是“运行时设置”
struct RuntimeConfig {
    // 默认值是 "serial"，意思是串行版本
    std::string backend = "serial";
    // 当前运行属于哪种实验模式/研究模式
    std::string study = "single";
    // 使用哪一种数值方法
    std::string method = "godunov";
    // 跑哪一个测试问题
    std::string problem = "sod";
    // 边界条件类型
    std::string boundary = "outflow";
    // x方向网格数默认200，y方向网格数默认1
    int nx = 200;
    int ny = 1;
    // 最多允许推进20000个时间步
    int max_steps = 20000;
    // 计算区域在 x 方向上的范围是 [0,1]
    double x_min = 0.0;
    double x_max = 1.0;
    // CFL数默认0.4
    double cfl = 0.4;
    // 模拟一直跑到0.2为止
    double final_time = 0.2;
    // 理想气体状态方程中的比热比 γ 默认1.4
    double gamma = 1.4;
    // 平流问题里的速度设成 0.73
    double advection_velocity = 0.73;
    // 结果输出到哪个文件路径
    std::string output_path = "results/stageA/sod_1d_godunov.csv";
};

// 创建一个默认配置
RuntimeConfig make_default_config();
// 从命令行参数里解析运行配置，int argc：命令行参数个数，char** argv：命令行参数内容
RuntimeConfig parse_runtime_config(int argc, char** argv);
// 把当前配置打印出来
void print_config(const RuntimeConfig& config);
// 检查给定的问题名是不是程序支持的
bool is_supported_problem(std::string_view problem);
// 检查给定的方法名是不是支持的
bool is_supported_method(std::string_view method);
// 根据当前配置，自动生成 Stage A 对应的输出路径
std::string stage_a_output_path(const RuntimeConfig& config);

}  // namespace fp
