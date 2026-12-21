# 高阶 Euler 求解器与 WENO-3 CUDA 优化

这个项目用 C++17 实现可压缩 Euler 方程的有限体积求解器，在 Serial、OpenMP 和 CUDA 三个后端上比较计算结果与执行时间。优化实验聚焦二维 WENO-3，跟踪一次时间步从 CFL 最大波速规约、面通量重构到三阶段 SSPRK3 更新的开销。

[源码导读](src/backends/README.md) · [优化实验总览](docs/optimizations/OPTIMIZATION_SUMMARY.md) · [消融指南](docs/optimizations/ABLATION_GUIDE.md) · [数据与复核](results/README.md) · [实现报告](WENO3_CUDA_Implementation.tex) · [完整指南（Word）](WENO3_CUDA_全流程与性能优化指南.docx)

## 一组可以独立复核的 A100 实验

在同一块 A100-SXM4-40GB 上，用同一个 Release 程序对照前后两轮入选配置。算例为周期高斯平流，CFL 为 0.4，终止时间为 0.0125。每组预热 5 次，按轮随机交错运行 10 次。下表取完整求解器时间 `CUDA_SOLVER_TIME` 的算术平均，包含初场上传和终场取回。文件输出、数值校验与 Nsight 采集单独运行。

| 网格 | 步数 | 上轮 → 本轮 | 上轮均值 | 本轮均值 | 本轮耗时变化 | 建议配置 |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| 256² | 28 | Q → F + D | 32.742 ms | 33.750 ms | +3.08% | Q |
| 600² | 65 | K → K + J | 105.053 ms | 93.922 ms | −10.60% | K + J |
| 1024² | 111 | K → V + J | 306.809 ms | 263.868 ms | −14.00% | V + J |

小网格的配对差值区间跨过零，继续采用上轮 Q。600² 保留分离的空间计算与 RK 更新，合并 CFL 标量传输并推迟等待。1024² 进一步把空间计算和 RK 更新融合，复用共享内存中的中心格。该网格上轮有一次慢样本，比较中位数仍从 291.535 ms 降至 254.373 ms。三档逐步 dt 均相同，前后两轮终场最大绝对差为 1.91×10⁻¹⁴。

[方案与统计方法](docs/optimizations/OPT-11-RK-Fusion.md#same-gpu) · [各档运行参数](results/stepwise/a100-pair-KDzdFfkp/pair/plan.json) · [配对结果](results/stepwise/a100-pair-KDzdFfkp/pair/summary.csv) · [数值核验](results/stepwise/a100-pair-KDzdFfkp/pair/checks.csv)

## 从源码开始

以下命令在 Linux 或 WSL 中执行。克隆作品集后，进入本目录。基础构建需要 CMake 3.20+ 和支持 C++17 的编译器。实验脚本需要 Python 3.10+，绘图脚本另需 Matplotlib。

```bash
cd 01_high_order_euler_cpu_gpu_research
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_OPENMP=ON -DFP_ENABLE_CUDA=OFF
cmake --build build-cpu --parallel 4
./build-cpu/final_project --study=single --backend=serial --method=weno3 \
  --problem=gaussian_advection_2d --nx=33 --ny=31 --boundary=periodic \
  --cfl=0.4 --final_time=0.0125 --output=none
python3 -m unittest discover -s experiments -p 'test_*.py'
```

初值由求解器生成。将 `--backend=serial` 改为 `--backend=openmp` 即可使用 OpenMP。编译 CUDA 版本还需要 CUDA Toolkit 和支持相应计算能力的 NVIDIA GPU。

### CUDA 与三后端对照

以下构建选项用于 A100 的同卡对照。其他 GPU 请调整架构，例如 RTX 2050 使用 86。普通运行保留默认求解路径，入选配置由复测脚本显式选择。

```bash
cmake -S . -B build-a100 -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_OPENMP=ON \
  -DFP_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DFP_FIXED_SET=padding \
  -DFP_A11_REVIEW=ON -DFP_STRICT_FP=OFF -DFP_PROFILE_CUDA=OFF
cmake --build build-a100 --parallel 4
python3 experiments/check_backends.py --build-dir build-a100 --resolution 32 --openmp-threads 4
```

检查脚本用二维高斯平流、四象限 Riemann 和激波–气泡算例，逐分量对照串行结果，在 `results/checks/backend_consistency.csv` 中记录有限值、最小密度、最小压强与最大绝对差。[本机 27 组检查记录](results/validation/backend_consistency.csv)来自 RTX 2050、CUDA 12.0 和上述构建选项，架构改为 86。

### 复测表中的两轮方案

这组脚本要求 A100，历史实验使用 CUDA 12.4。复测会核对终场和 CFL 轨迹的哈希，工具链改变可能造成逐位差异。每次选择一个尚不存在的输出目录。仅需核对已发布数据时，可直接按[离线说明](results/README.md)操作。

```bash
python3 experiments/run_same_gpu.py --build build-a100 --out results/pair-rerun
python3 experiments/audit_same_gpu.py results/pair-rerun
```

## 代码阅读路线

| 从哪里开始 | 可以看到什么 |
| --- | --- |
| [主入口](src/main.cpp) · [核心模块](src/core/) · [初值](src/problems/) · [接口](include/) | 参数解析、问题构造、求解器调用与结果输出 |
| [CPU 与 OpenMP](src/methods/) · [CUDA 分派](src/backends/cuda_backend.cu) | 共享的算例和配置如何进入不同后端 |
| [WENO-2](src/backends/weno2/solver.cu) · [WENO-3](src/backends/weno3/solver.cu) · [ADER-3](src/backends/ader3/solver.cu) | 两阶段 SSPRK、三阶段 SSPRK 与一步时空预测 |
| [CFL 规约](src/backends/common/weno_cfl.cu) · [OPT-01](docs/optimizations/OPT-01-CFL-Reduction.md) | 逐线程原子、Warp Shuffle、块内规约、两阶段规约、CUB 与 CAS/MAX 对照 |
| [面通量](src/backends/weno3/local_faces.cuh) · [阶段融合](src/backends/weno3/fixed_stage.cuh) · [启动逻辑](src/backends/weno3/launch.cuh) | 寄存器活跃区间、共享内存、空间计算和时间推进 |
| [实验脚本](experiments/) · [性能分析](CUDA_EXPERIMENTS.md) · [分块与访存](docs/optimizations/FIXED_FACES.md) | 参数扫描、消融、尾块验证、Nsight Compute 和 Nsight Systems |
