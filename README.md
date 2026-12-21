# Selected Scientific Computing Projects

## 中文快速说明

本仓库包含三个与科学计算、CFD 数值仿真、高性能计算和 GPU/并行计算相关的代表性项目，主要用于展示数值方法实现、并行计算实践和实验结果整理能力。

项目主线是：基于 C++ 实现可压缩 Euler 方程有限体积求解器，并围绕不同数值格式、CPU/OpenMP/MPI/CUDA 后端、运行时间、加速比、结果一致性和可视化后处理进行实验分析。

建议快速查看顺序：

1. [01_high_order_euler_cpu_gpu_research](01_high_order_euler_cpu_gpu_research/)
   - 高阶 Euler 有限体积求解器，支持 Serial、OpenMP 和 CUDA。重点研究二维 WENO-3 的 CFL 规约、通量计算、寄存器压力和 RK3 融合。
   - [构建与复现](01_high_order_euler_cpu_gpu_research/README.md) · [CUDA 源码导读](01_high_order_euler_cpu_gpu_research/src/backends/README.md) · [优化实验总览](01_high_order_euler_cpu_gpu_research/docs/optimizations/OPTIMIZATION_SUMMARY.md)
   - [A100 同卡对照](01_high_order_euler_cpu_gpu_research/docs/optimizations/OPT-11-RK-Fusion.md#same-gpu)中，1024² 网格的完整求解器均值由 306.809 ms 降至 263.868 ms，耗时降低 14.00%。

2. `02_shock_bubble_cuda_cpu_gpu_solver`
   - 重点体现 CUDA 版本实现、CPU/GPU 结果对比、运行时间对比和二维激波-气泡算例。
   - 侧重展示 GPU/仿真方向的实现与结果对比。

3. `03_shock_bubble_openmp_mpi_solver`
   - 重点体现从串行程序扩展到 OpenMP 与 MPI 并行版本，包括域分解、halo exchange、强/弱扩展测试和并行效率分析。
   - 侧重展示 HPC/并行计算方向的实现与性能分析。

项目 01 提供求解器源码、消融实验脚本、优化报告与可离线核验的配对计时记录。项目 02、03 包含代表性结果、图像、CSV 和后处理脚本。

This repository contains three selected scientific-computing / CFD projects.

## Projects

1. [01_high_order_euler_cpu_gpu_research](01_high_order_euler_cpu_gpu_research/)
   - High-order finite-volume solvers for the compressible Euler equations, with serial C++, OpenMP and CUDA backends.
   - WENO-3 experiments cover CFL reductions, register pressure, memory layout and SSPRK3 fusion. Includes Nsight analysis and paired A100 measurements.
   - [Build and run](01_high_order_euler_cpu_gpu_research/README.md) · [CUDA implementation](01_high_order_euler_cpu_gpu_research/src/backends/) · [A100 results](01_high_order_euler_cpu_gpu_research/results/stepwise/a100-pair-KDzdFfkp/pair/summary.csv)

2. `02_shock_bubble_cuda_cpu_gpu_solver`
   - CUDA/CPU comparison project for a 2D shock-bubble benchmark.
   - Godunov-HLL and MUSCL-Hancock finite-volume methods.
   - Includes representative CPU/GPU output fields, difference plots, runtime plots, and selected raw CSV samples.

3. `03_shock_bubble_openmp_mpi_solver`
   - OpenMP/MPI parallel finite-volume solver for a 2D shock-bubble benchmark.
   - Includes domain decomposition, halo exchange, strong/weak scaling scripts, figures, logs, and selected raw CSV samples.

Each project has its own `README.md` with implementation details, build instructions, and result guides.
