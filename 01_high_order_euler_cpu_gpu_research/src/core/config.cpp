#include "config.h"

#include <iostream>
#include <stdexcept>

namespace {

// 判断字符串 text 是不是以 prefix 开头
bool starts_with(const std::string& text, const std::string& prefix) {
    return text.rfind(prefix, 0) == 0;
}

}  // namespace

namespace fp {

namespace {

// 定义了一个函数，这个函数每次被调用时，都返回字符串 "results/stageA/"
std::string stage_a_base_dir() {
    return "results/stageA/";
}

// 根据 problem 名字和 method 名字，自动拼出 Stage A 对应的输出 CSV 文件路径
// 输入一个问题名和一个方法名，返回一个输出文件路径
// std::string_view是一个“只读字符串视图”
std::string make_stage_a_output_path(std::string_view problem, std::string_view method) {
    // 判断是不是 2D 问题
    if (problem == "gaussian_advection_2d" || problem == "quadrant_riemann_2d" || problem == "shock_bubble_2d") {
        // 对应返回路径
        return stage_a_base_dir() + std::string(problem) + "_" + std::string(method) + ".csv";
    }
    // 否则按 1D 问题处理
    return stage_a_base_dir() + std::string(problem) + "_1d_" + std::string(method) + ".csv";
}

// 把命令行里传进来的一个参数字符串，解析成 key=value，然后更新到 config 这个运行配置里
// config：整个程序的初始运行配置，会被这个函数修改
// arg：一个命令行参数
void apply_argument(RuntimeConfig& config, const std::string& arg) {
    // 第一部分：先检查是不是以 -- 开头
    if (!starts_with(arg, "--")) {
        throw std::runtime_error("Unsupported argument format: " + arg);
    }

    // 第二部分：检查有没有 =
    // arg.find('=') 返回 = 出现的位置
    const std::size_t pos = arg.find('=');
    if (pos == std::string::npos) {
        throw std::runtime_error("Argument must use --key=value format: " + arg);
    }

    // 把参数拆成 key 和 value
    const std::string key = arg.substr(2, pos - 2);
    const std::string value = arg.substr(pos + 1);

    // 改对应参数的值
    if (key == "backend") {
        config.backend = value;
    } else if (key == "study") {
        config.study = value;
    } else if (key == "boundary") {
        config.boundary = value;
    } else if (key == "method") {
        config.method = value;
        config.output_path = make_stage_a_output_path(config.problem, config.method);
    } else if (key == "problem") {
        config.problem = value;
        if (value == "smooth_advection" || value == "gaussian_advection" || value == "gaussian_advection_2d") {
            // 自动把边界设成 periodic
            // 不选完整周期，避免在周期回归时出现误差抵消，导致阶数看起来虚高
            config.boundary = "periodic";
            // 自动把终止时间设成 0.3
            config.final_time = 0.3;
            // 如果是 2D Gaussian 且 ny == 1
            if (value == "gaussian_advection_2d" && config.ny == 1) {
                config.ny = config.nx;       
            } else if (value == "sod") {                
            // Sod 默认用流出边界 outflow
            // 默认终止时间设成 0.2
                config.boundary = "outflow";
                config.final_time = 0.2;
            }
        }
        config.output_path = make_stage_a_output_path(config.problem, config.method);
    // 一系列赋值并把字符串转化成浮点数(std::stod)或整数(std::stoi)
    } else if (key == "nx") {
        config.nx = std::stoi(value);
    } else if (key == "ny") {
        config.ny = std::stoi(value);
    } else if (key == "max_steps") {
        config.max_steps = std::stoi(value);
    } else if (key == "x_min") {
        config.x_min = std::stod(value);
    } else if (key == "x_max") {
        config.x_max = std::stod(value);
    } else if (key == "cfl") {
        config.cfl = std::stod(value);
    } else if (key == "final_time") {
        config.final_time = std::stod(value);
    } else if (key == "gamma") {
        config.gamma = std::stod(value);
    } else if (key == "advection_velocity") {
        config.advection_velocity = std::stod(value);
    } else if (key == "output") {
        // 手动指定输出文件路径
        config.output_path = value;
    } else {
        // 如果传了一个程序不认识的 key，报错
        throw std::runtime_error("Unknown argument key: " + key);
    }
}

}  // namespace

// 创建一个默认的运行配置 config，并顺手把它的默认输出路径也设置好，然后把整个配置返回出去
RuntimeConfig make_default_config() {
    RuntimeConfig config;
    config.output_path = stage_a_output_path(config);
    return config;
}

// 把命令行参数解析成一份最终可用的运行配置，并在返回前做合法性检查
RuntimeConfig parse_runtime_config(int argc, char** argv) {
    // 先拿默认配置
    RuntimeConfig config = make_default_config();

    // 循环读取命令行参数
    // argc：参数个数
    // argv：参数字符串数组
    for (int i = 1; i < argc; ++i) {
        // 把每一个参数应用到配置里
        apply_argument(config, argv[i]);
    }

    // 检查 problem 合不合法
    if (!is_supported_problem(config.problem)) {
        throw std::runtime_error("Unsupported problem: " + config.problem);
    }

    // 检查 method 合不合法
    if (!is_supported_method(config.method)) {
        throw std::runtime_error("Unsupported method: " + config.method);
    }

    // 检查 nx 是否合法
    if (config.nx <= 0) {
        throw std::runtime_error("nx must be positive.");
    }

    // 检查区间范围是否合理
    if (config.x_max <= config.x_min) {
        throw std::runtime_error("x_max must be greater than x_min.");
    }

    return config;
}

// 把最终的运行配置打印到终端上，给你确认程序现在到底会按什么设置运行
// 参数只读并且不反悔
void print_config(const RuntimeConfig& config) {
    std::cout << "========== Final Project Solver ==========\n";
    std::cout << "backend    : " << config.backend << "\n";
    std::cout << "method     : " << config.method << "\n";
    std::cout << "problem    : " << config.problem << "\n";
    std::cout << "boundary   : " << config.boundary << "\n";
    std::cout << "grid       : " << config.nx << " x " << config.ny << "\n";
    std::cout << "cfl        : " << config.cfl << "\n";
    std::cout << "final_time : " << config.final_time << "\n";
    std::cout << "adv_vel    : " << config.advection_velocity << "\n";
    std::cout << "output     : " << config.output_path << "\n";
    std::cout << "==========================================\n";
}

// 判断 problem 是不是程序支持的问题名之一
bool is_supported_problem(std::string_view problem) {
    return problem == "sod" || problem == "smooth_advection" || problem == "gaussian_advection" ||
           problem == "gaussian_advection_2d" || problem == "quadrant_riemann_2d" ||
           problem == "shock_bubble_2d";
}

// 判断 method 是不是程序支持的方法名之一
bool is_supported_method(std::string_view method) {
    return method == "godunov" || method == "muscl" || method == "weno2" ||
           method == "weno3" || method == "ader3" || method == "ader3_euler" ||
           method == "ader3_scalar";
}

// 根据 config 里的 problem 和 method，生成 Stage A 的输出路径
std::string stage_a_output_path(const RuntimeConfig& config) {
    return make_stage_a_output_path(config.problem, config.method);
}

}  // namespace fp
