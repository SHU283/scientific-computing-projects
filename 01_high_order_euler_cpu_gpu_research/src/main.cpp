#include "analysis.h"
#include "analysis2d.h"
#include "config.h"
#include "cuda_backend.h"
#include "csv_writer.h"
#include "csv_writer2d.h"
#include "problems.h"
#include "problems2d.h"
#include "solver_factory.h"
#include "godunov_solver_2d.h"
#include "muscl_solver_2d.h"
#include "weno2_solver_2d.h"
#include "weno3_solver_2d.h"
#include "ader3_euler_solver_2d.h"

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

// stageA路径的字符串
std::string stage_a_dir() {
    return "results/stageA/";
}

// 计算二维计算区域有多少个网格、x/y 方向范围是多少
fp::Grid2D make_grid_2d(const fp::RuntimeConfig& config) {
    fp::Grid2D grid;
    grid.nx = config.nx;
    grid.ny = config.ny;
    grid.x_min = config.x_min;
    grid.x_max = config.x_max;
    grid.y_min = config.x_min;
    grid.y_max = config.x_max;
    return grid;
}

// 单次函数运行
int run_single_case(const fp::RuntimeConfig& config) {
    // 如果用户选择的后端是 CUDA，就先打印当前配置，然后打印 CUDA 后端的状态说明
    if (config.backend == "cuda") {
        fp::print_config(config);
        std::cout << fp::cuda_backend_summary() << "\n";

        // 如果当前这个程序版本没有真正编译进 CUDA 后端，就打印提示，然后直接正常退出程序
        if (!fp::cuda_backend_compiled()) {
            std::cout << "CUDA solver kernels are not enabled in this build yet.\n";
            return 0;
        }

        // CUDA 可用性小测试 / smoke test
        const bool ok = fp::cuda_backend_probe();
        // 调用cuda_backend_probe()，ok为true代表可用，ok为false代表不可用
        std::cout << "cuda smoke test : " << (ok ? "passed" : "failed") << "\n";
        // 若ok为false直接退出
        if (!ok) {
            return 1;
        }

        // 选择运行的方法以及问题(一阶情况)
        if ((config.method == "godunov" || config.method == "muscl" || config.method == "weno2") &&
            (config.problem == "sod" || config.problem == "smooth_advection" || config.problem == "gaussian_advection")) {
            // 根据 config.problem 创建初始场
            const auto initial_state = fp::make_initial_condition(config);
            fp::SimulationResult1D result;
            // 根据方法选择具体 CUDA solver：
            if (config.method == "godunov") {
                result = fp::cuda_run_godunov_1d(config, initial_state);
            } else if (config.method == "muscl") {
                result = fp::cuda_run_muscl_1d(config, initial_state);
            } else {
                result = fp::cuda_run_weno2_1d(config, initial_state);
            }
            // 运行和输出数据并写入文件
            fp::write_result_csv(config.output_path, result, config.gamma);
            std::cout << "cuda 1D " << config.method << " solver : passed\n";
            std::cout << "time steps : " << result.steps << "\n";
            std::cout << "final time : " << result.final_time << "\n";
            std::cout << "output csv : " << config.output_path << "\n";
            // 若是连续性问题还要记录误差及阶数等信息
            if (config.problem == "smooth_advection" || config.problem == "gaussian_advection") {
                const auto exact = fp::make_exact_solution(config, result.final_time);
                const auto norms = fp::compute_density_error(result, exact);
                fp::print_error_norms(norms);
            }
            // 当前 CUDA 路径还只是一个最小 1D 版本
            std::cout << "Note: this is currently a minimal CUDA 1D path with GPU reconstruction/flux/update kernels.\n";
            return 0;
        }

        // 选择运行的方法以及问题(二阶连续)
        if ((config.method == "godunov" || config.method == "muscl" ||
             config.method == "weno2" || config.method == "weno3" ||
             config.method == "ader3" || config.method == "ader3_euler") &&
            config.problem == "gaussian_advection_2d") {
            // 根据config构造2D版网格
            const fp::Grid2D grid = make_grid_2d(config);
            // 构造二维高斯平流初始条件
            const auto initial_state = fp::make_gaussian_advection_2d_initial_condition(config, grid);
            // 声明一个变量来存result
            fp::SimulationResult2D result;
            // 根据选择的方法运行不同的方法函数
            if (config.method == "godunov") {
                result = fp::cuda_run_godunov_2d(config, grid, initial_state);
            } else if (config.method == "muscl") {
                result = fp::cuda_run_muscl_2d(config, grid, initial_state);
            } else if (config.method == "weno2") {
                result = fp::cuda_run_weno2_2d(config, grid, initial_state);
            } else if (config.method == "weno3") {
                result = fp::cuda_run_weno3_2d(config, grid, initial_state);
            } else {
                result = fp::cuda_run_ader3_2d(config, grid, initial_state);
            }
            // 把信息写入文件
            fp::write_result_csv_2d(config.output_path, result, config.gamma);

            // 打印运行信息
            std::cout << "cuda 2D " << config.method << " solver : passed\n";
            std::cout << "time steps : " << result.steps << "\n";
            std::cout << "final time : " << result.final_time << "\n";
            std::cout << "output csv : " << config.output_path << "\n";

            // 计算精确解
            const auto exact = fp::make_gaussian_advection_2d_exact_solution(config, grid, result.final_time);
            // 计算误差
            const auto norms = fp::compute_density_error_2d(result.field, exact);
            // 打印误差信息
            fp::print_error_norms_2d(norms);
            std::cout << "CUDA 2D solver completed with GPU flux, reconstruction, "
                         "time-step reduction, and update kernels.\n";
            return 0;
        }

        // 选择运行的方法以及问题(二阶连续)
        if ((config.method == "godunov" || config.method == "muscl" ||
             config.method == "weno2" || config.method == "weno3" ||
             config.method == "ader3" || config.method == "ader3_euler") &&
            (config.problem == "quadrant_riemann_2d" || config.problem == "shock_bubble_2d")) {
            // 根据配置构造二维网格
            const fp::Grid2D grid = make_grid_2d(config);
            // 根据问题选择初始网格以及条件
            const auto initial_state = (config.problem == "quadrant_riemann_2d")
                                           ? fp::make_quadrant_riemann_2d_initial_condition(config, grid)
                                           : fp::make_shock_bubble_2d_initial_condition(config, grid);
            // 声明一个变量来储存最终结果
            fp::SimulationResult2D result;
            // 根据方法来运行并保存结果
            if (config.method == "godunov") {
                result = fp::cuda_run_godunov_2d(config, grid, initial_state);
            } else if (config.method == "muscl") {
                result = fp::cuda_run_muscl_2d(config, grid, initial_state);
            } else if (config.method == "weno2") {
                result = fp::cuda_run_weno2_2d(config, grid, initial_state);
            } else if (config.method == "weno3") {
                result = fp::cuda_run_weno3_2d(config, grid, initial_state);
            } else {
                result = fp::cuda_run_ader3_2d(config, grid, initial_state);
            }
            // 把结果写入文件
            fp::write_result_csv_2d(config.output_path, result, config.gamma);

            // 打印误差信息
            std::cout << "cuda 2D " << config.method << " solver : passed\n";
            std::cout << "time steps : " << result.steps << "\n";
            std::cout << "final time : " << result.final_time << "\n";
            std::cout << "output csv : " << config.output_path << "\n";
            std::cout << "2D discontinuous CUDA case finished. Please inspect the exported field data.\n";
            std::cout << "CUDA 2D discontinuous solver completed.\n";
            return 0;
        }

        throw std::runtime_error(
            "The selected problem/method combination is not available on the CUDA backend.");
    }

    // 非cuda的情况，先选择问题(2D问题)
    if (config.problem == "gaussian_advection_2d" || config.problem == "quadrant_riemann_2d" ||
        config.problem == "shock_bubble_2d") {
        // 打印初始配置
        fp::print_config(config);

        // 根据初始配置构造网格
        const fp::Grid2D grid = make_grid_2d(config);

        // 声明变量并根据选择的问题把初始条件场保存进去
        fp::Field2D initial_state;
        if (config.problem == "gaussian_advection_2d") {
            initial_state = fp::make_gaussian_advection_2d_initial_condition(config, grid);
        } else if (config.problem == "shock_bubble_2d") {
            initial_state = fp::make_shock_bubble_2d_initial_condition(config, grid);
        } else {
            initial_state = fp::make_quadrant_riemann_2d_initial_condition(config, grid);
        }

        // 声明一个变量并根据不同方法把运行结果保存进去
        fp::SimulationResult2D result;
        if (config.method == "godunov") {
            result = fp::run_godunov_2d(config, grid, initial_state);
        } else if (config.method == "muscl") {
            result = fp::run_muscl_2d(config, grid, initial_state);
        } else if (config.method == "weno2") {
            result = fp::run_weno2_2d(config, grid, initial_state);
        } else if (config.method == "weno3") {
            result = fp::run_weno3_rk3_2d(config, grid, initial_state);
        } else if (config.method == "ader3" || config.method == "ader3_euler") {
            result = fp::run_ader3_euler_2d(config, grid, initial_state);
        } else {
            throw std::runtime_error(
                "2D single run currently supports method=godunov, method=muscl, "
                "method=weno2, method=weno3, or method=ader3.");
        }
        // 把结果写入文件
        fp::write_result_csv_2d(config.output_path, result, config.gamma);

        // 打印结果
        std::cout << "\n";
        std::cout << "2D calculation finished.\n";
        std::cout << "time steps : " << result.steps << "\n";
        std::cout << "final time : " << result.final_time << "\n";
        std::cout << "output csv : " << config.output_path << "\n";
        // 如果是连续平滑问题，则计算并打印误差
        if (config.problem == "gaussian_advection_2d") {
            const auto exact = fp::make_gaussian_advection_2d_exact_solution(config, grid, result.final_time);
            const auto norms = fp::compute_density_error_2d(result.field, exact);
            fp::print_error_norms_2d(norms);
        } else {
            std::cout << "2D discontinuous case finished. Please inspect the exported field data.\n";
        }
        return 0;
    }

    // 打印初始配置
    fp::print_config(config);

    // 非cuda非2D问题的默认1D问题的运行
    // 根据初始配置设置初始情况
    const auto initial_state = fp::make_initial_condition(config);
    // 根据config里的方法来运行
    const auto result = fp::run_selected_solver(config, initial_state);
    // 把结果写入文件
    fp::write_result_csv(config.output_path, result, config.gamma);

    // 打印结果
    std::cout << "\n";
    std::cout << "1D calculation finished.\n";
    std::cout << "time steps : " << result.steps << "\n";
    std::cout << "final time : " << result.final_time << "\n";
    std::cout << "output csv : " << config.output_path << "\n";
    // 若为连续平滑问题，算出误差并打印
    if (config.problem == "smooth_advection" || config.problem == "gaussian_advection") {
        const auto exact = fp::make_exact_solution(config, result.final_time);
        const auto norms = fp::compute_density_error(result, exact);
        fp::print_error_norms(norms);
    }
    std::cout << "Available 1D methods: godunov, muscl, weno2, weno3, ader3.\n";
    return 0;
}

// 收敛阶数测试
int run_convergence_study(const fp::RuntimeConfig& base_config) {
    // 如果是 gaussian_advection_2d，走 2D 收敛测试
    if (base_config.problem == "gaussian_advection_2d") {
        // 检查方法合法性
        if (base_config.method != "godunov" && base_config.method != "muscl" &&
            base_config.method != "weno2" && base_config.method != "weno3") {
            throw std::runtime_error(
                "2D convergence study currently supports method=godunov, method=muscl, "
                "method=weno2, or method=weno3.");
        }

        // 设置要测试的二维分辨率
        const std::vector<int> resolutions{25, 50, 100};
        // 声明一个变量，并把误差norms值存入
        std::vector<fp::ErrorNorms2D> norms;
        // 预留3个元素的空间
        norms.reserve(resolutions.size());

        // 打印选择的方法
        std::cout << "Running 2D convergence study for method=" << base_config.method << "\n";

        // 2D 收敛测试里面的核心循环：对不同网格分辨率分别跑一次二维高斯平流，然后保存结果、算误差
        // 遍历每一个分辨率
        for (const int n : resolutions) {
            // 复制一份基础配置
            fp::RuntimeConfig config = base_config;
            // 把网格根据分辨率设置
            config.nx = n;
            config.ny = n;
            // 给当前这一次运行设置输出文件名
            config.output_path =
                stage_a_dir() + config.problem + "_" + config.method + "_n" + std::to_string(n) + ".csv";

            // 打印网格数据
            std::cout << "\n";
            std::cout << "[case] n = " << n << " x " << n << "\n";

            // 根据当前配置构造二维网格信息
            const fp::Grid2D grid = make_grid_2d(config);
            // 构造二维高斯平流的初始条件
            const auto initial_state = fp::make_gaussian_advection_2d_initial_condition(config, grid);
            // 声明一个变量并根据选择的方法存入结果
            fp::SimulationResult2D result;
            if (config.method == "godunov") {
                result = fp::run_godunov_2d(config, grid, initial_state);
            } else if (config.method == "muscl") {
                result = fp::run_muscl_2d(config, grid, initial_state);
            } else if (config.method == "weno2") {
                result = fp::run_weno2_2d(config, grid, initial_state);
            } else {
                result = fp::run_weno3_rk3_2d(config, grid, initial_state);
            }
            // 把结果写入文件
            fp::write_result_csv_2d(config.output_path, result, config.gamma);

            // 构造最终时刻的二维高斯平流精确解
            const auto exact = fp::make_gaussian_advection_2d_exact_solution(config, grid, result.final_time);
            // 计算数值解和精确解之间的密度误差
            const auto error = fp::compute_density_error_2d(result.field, exact);
            // 把当前分辨率下的误差保存到 norms 这个数组里
            norms.push_back(error);

            // 打印误差以及写入数据的文件路径
            std::cout << "output csv : " << config.output_path << "\n";
            fp::print_error_norms_2d(error);
        }

        // 所有分辨率都跑完之后，汇总并保存收敛性结果
        // 在终端打印二维收敛表
        fp::print_convergence_table_2d(resolutions, norms);
        // 在构造收敛性汇总 CSV 的路径
        const std::string summary_path =
            stage_a_dir() + base_config.problem + "_" + base_config.method + "_convergence.csv";
        // 把二维收敛测试结果写入 CSV 文件
        fp::write_convergence_csv_2d(summary_path, resolutions, norms);
        // 打印汇总表保存在哪里
        std::cout << "\nsummary csv : " << summary_path << "\n";
        return 0;
    }

    // 1D convergence study 目前只支持光滑问题
    if (base_config.problem != "smooth_advection" && base_config.problem != "gaussian_advection") {
        throw std::runtime_error(
            "Convergence study currently supports only problem=smooth_advection or problem=gaussian_advection.");
    }

    // 设置 1D 收敛测试要跑的网格数
    std::vector<int> resolutions{50, 100, 200, 400};
    if (base_config.method == "weno3") {
        // 对高阶方法多看一档细网格，更容易判断是否真正进入渐近收敛区。
        resolutions.push_back(800);
    }
    // 创建一个数组 norms，用来存每个分辨率对应的误差
    std::vector<fp::ErrorNorms1D> norms;
    norms.reserve(resolutions.size());

    // 打印提示，告诉用户现在正在跑哪个方法的收敛性测试
    std::cout << "Running convergence study for method=" << base_config.method << "\n";

    // 1D 收敛性测试的核心循环
    for (const int nx : resolutions) {
        // 复制一份基础配置
        fp::RuntimeConfig config = base_config;
        // 把分辨率填入配置config，记录并打印写入文件路径
        config.nx = nx;
        config.output_path =
            stage_a_dir() + config.problem + "_1d_" + config.method + "_nx" + std::to_string(nx) + ".csv";

        // 打印分辨率
        std::cout << "\n";
        std::cout << "[case] nx = " << nx << "\n";

        // 根据基础配置设置初始条件，运行方法，并把结果写入文件
        const auto initial_state = fp::make_initial_condition(config);
        const auto result = fp::run_selected_solver(config, initial_state);
        fp::write_result_csv(config.output_path, result, config.gamma);

        // 求精确解，计算误差并在norm中记录
        const auto exact = fp::make_exact_solution(config, result.final_time);
        const auto error = fp::compute_density_error(result, exact);
        norms.push_back(error);

        // 打印文件路径和误差
        std::cout << "output csv : " << config.output_path << "\n";
        fp::print_error_norms(error);
    }

    // 在终端打印 1D 收敛表
    fp::print_convergence_table(resolutions, norms);
    // 构造汇总 CSV 的文件路径
    const std::string summary_path =
        stage_a_dir() + base_config.problem + "_1d_" + base_config.method + "_convergence.csv";
    // 把收敛测试结果写入 CSV
    fp::write_convergence_csv(summary_path, resolutions, norms);
    // 打印这个汇总表保存在哪里
    std::cout << "\nsummary csv : " << summary_path << "\n";
    return 0;
}

}  // namespace

// 整个程序的总入口，argc 和 argv 是命令行参数
int main(int argc, char** argv) {
    try {
        // 先把入口改成配置驱动，后面添加更多方法时就不需要重写 main
        // 读取用户输入的命令行参数，并生成运行配置 config
        const fp::RuntimeConfig config = fp::parse_runtime_config(argc, argv);

        // 跑单次算例
        if (config.study == "single") {
            return run_single_case(config);
        }

        // 跑收敛性测试
        if (config.study == "convergence") {
            return run_convergence_study(config);
        }

        // 若两种都不是就报错
        throw std::runtime_error("Unsupported study mode: " + config.study);
    } catch (const std::exception& ex) {
        // 捕获异常并打印错误原因
        std::cerr << "程序运行失败: " << ex.what() << "\n";
        std::cerr << "示例: ./final_project --study=convergence --problem=smooth_advection --method=muscl\n";
        return 1;
    }
}
