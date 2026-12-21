# 二维 Euler CUDA 实验

## 远程运行

在已分配的 NVIDIA GPU 节点加载 CUDA Toolkit、CMake 和 Python 3.10+。请先进入包含 `CMakeLists.txt` 的项目目录。使用目标 GPU 的计算能力构建。下例适用于单一型号的 GPU 节点。

```bash
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d '. ')
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch"
cmake --build build --parallel 4
python3 experiments/cuda_variants.py --sizes 64 128 --repeats 5
```

检查配置日志中的 `CUDA enabled: ON`。快速试跑后，可用 `--methods weno3 --sizes 256 600 --repeats 7` 测目标规模，ADER-3 的大网格耗时更长。脚本为每轮建立新的 `results/cuda_variants/<UTC时间>/`，记录设备和驱动、二进制 SHA-256、场文件校验、逐次耗时和中位数。

## 对照设计

| 开关 | 取值与作用 |
| --- | --- |
| `FP_CUDA_BLOCK_CFL` | 默认 `0`，各线程比较全局最大值，必要时尝试原子更新。设为 `1` 后，二维 WENO-2、WENO-3 和 ADER-3 都先在 256 线程的 block 内用 CUB 同时归约两个波速，再由一个线程尝试更新全局值。尾块的无效线程贡献零。 |
| `FP_WENO3_LAUNCH` | 只作用于二维 CUDA WENO-3。默认 `baseline` 在三个 RK 阶段末尾各等待一次。`stream` 将各阶段按序提交，只在 RK 末尾等待一次。`graph` 将相同计算组成有依赖的 CUDA Graph，同样在 RK 末尾等待一次。 |
| `FP_CUDA_TIMING=1` | 输出求解器墙钟时间，包括设备分配、初始化、步进、最终场回传和缓冲区释放。Graph 模式包括建图与实例化，计时在析构 graph 对象前结束。对照脚本自动开启此项并关闭逐阶段诊断同步。 |
| `FP_WENO_FUSE_RK` | 默认 `0`。设为 `1` 后，二维 WENO-2 和 WENO-3 在每个 RK 阶段内融合空间残差计算与状态更新。兼容两种 CFL 归约与 WENO-3 的三种启动方式。 |
| `FP_WENO3_TILE` | 二维 WENO-3 的共享内存分块。默认 `off`；`state` 共享含两层 halo 的邻域状态，`faces` 进一步共享块内的 x、y 界面通量。可与 RK 融合及 Graph 组合。 |

WENO-3 的 Graph 默认包含三个 RHS 和三个更新节点，开启融合时包含三个阶段节点。自适应 CFL 及最后一步截断由主机处理，步长变化时更新三个带步长的节点。两套 Graph 分别绑定 A→B 和 B→A 的状态缓冲区并跨步复用。比较 Graph 收益时固定融合和 CFL 设置，对比 `stream` 与 `graph`。比较归约时固定融合和启动方式，对比 CFL 开关 0 与 1。

脚本先在 33×31 网格运行平滑和间断算例，要求步数及完整场 CSV 与同一设备同一方法的默认版一致。计时用二维高斯平流，每个变体先预热一次，再按固定随机种子打乱每轮顺序。每个样本独立启动进程；求解器计时不包含进程启动、最终误差计算和写 CSV。样本不足或区间重叠时，使用原始样本和更长的算例复查。

## 阶段内算子融合

每个 WENO 线程从当前阶段的只读状态重构四个界面的通量，得到本单元的四分量空间残差 `R`。第一阶段直接写出 `U1 = U0 + dt * R(U0)`，后续阶段使用相同的 RK 权重，结果写到独立的状态数组。各阶段之间保留 kernel 边界，下一阶段可读取完整的邻域状态。ADER-3 的 x、y 界面通量会被两侧单元复用，逐单元重算四个界面会增加时空预测计算量，本轮保留其原实现。

| 每个时间步 | WENO-2 | WENO-3 |
| --- | ---: | ---: |
| RK kernel 数（分开 → 融合） | 4 → 2 | 6 → 3 |
| 每单元释放的 RHS 工作区 | 64 B | 96 B |
| 每单元省去的 RHS 数组读写 | 128 B | 192 B |

每个残差占 4 个 double，每阶段省一次写入和一次读回。这是按数组访问计算的字节数，实际 DRAM 流量受缓存等因素影响。诊断模式下，融合阶段的完整耗时计入 `spatial_fused_s`。

```bash
python3 experiments/cuda_variants.py --compare-fusion --methods weno2 weno3 --sizes 128 256 600 --repeats 7
FP_WENO_FUSE_RK=1 bash experiments/profile_cuda.sh nsys
bash experiments/profile_cuda.sh ncu-fusion
```

对照脚本先在 33×31 网格检查高斯平流、四象限 Riemann 和激波–气泡，覆盖两种 CFL 归约。计时固定原 CFL，分别在相同启动方式下比较两个版本；`summary.csv` 的 `speedup_vs_same_launch_unfused` 为分开版中位耗时除以融合版中位耗时。`ncu-fusion` 在普通单流上分别采集同一时间步的 6 个或 3 个 RK kernel，比较每组总耗时、总 DRAM 读写量，以及各 kernel 的寄存器用量。[Nsight Compute 指标说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)

## WENO-3 空间算子分块

每个 16×16 线程块负责至多 256 个单元。线程合作把 20×20 个四分量状态装入共享内存，外圈两层 halo 按算例的周期或流出边界取值。`state` 直接在这个局部网格上重构每个单元的四个面。`faces` 再用两张面通量表存储每个方向的结果，块内相邻单元读取同一个面。块间公共面在各自的块内重算。尾块的所有线程参与同步，仅有效单元写回结果。

| 完整块，每个 RK 阶段 | off | state | faces |
| --- | ---: | ---: | ---: |
| 界面通量求值次数 | 1024 | 1024 | 544 |
| 每块静态共享内存 | 0 B | 12,800 B | 30,208 B |

比较三个版本时固定普通单流、原 CFL 和分开的 RK 阶段。每个网格先预热，然后按轮打乱顺序。`summary.csv` 中的 `speedup_vs_untiled` 为同一网格的未分块耗时中位数除以该版本中位数。计时包含整个求解器。下面第二条命令用于有性能计数器权限的节点，分别采集每个版本的前三个空间 kernel。

```bash
python3 experiments/cuda_variants.py --compare-tiling --sizes 64 128 256 600 --repeats 5 --final-time 0.0125
bash experiments/profile_cuda.sh ncu-tiling
```

分块校验要求步数和网格索引一致、场有限、密度和压强为正。对每个输出单元的每个分量，检查 `abs(value - ref) / max(1, abs(ref)) <= 32 * double_epsilon`，并记录 SHA-256、是否逐字节一致、最大绝对差及最大缩放差。原版与既有 CFL、RK、Graph 组合继续执行逐字节检查。

## Nsight 采集

在同一节点逐项运行，单独保留采集报告。GPU 运行时间用上面的非 profiler 对照脚本测量。

```bash
ncu --version
nsys --version
bash experiments/profile_cuda.sh nsys
bash experiments/profile_cuda.sh ncu
```

`nsys` 在 256×256 网格上采集三种启动方式，导出 SQLite，并核对 Graph 重放次数与求解器步数。默认以整个 Graph 为采集单位；需要观察六个节点时，运行 `FP_NSYS_GRAPH_TRACE=node bash experiments/profile_cuda.sh nsys`。查看 GPU 活动前先检查报告中的设备事件数。`ncu` 分别在默认和块归约模式采集一个 CFL kernel 的设备耗时和显存读取字节数，报告写入 `results/nsight/`。若节点报 `ERR_NVGPUCTRPERM`，需要有硬件计数器权限的 GPU 会话。[NVIDIA 性能计数器权限说明](https://developer.nvidia.com/ERR_NVGPUCTRPERM)

## RTX 2050 本机结果

WSL2，驱动 581.08，Release 构建。33×31 的平滑高斯和四象限间断算例共 20 组，所有变体的完整场 CSV 和步数与同方法基线一致。下表为关闭分块 CFL 时 WENO-3 的求解器耗时，每项为五次运行的中位数。

| 网格 | baseline | stream | graph |
| --- | ---: | ---: | ---: |
| 64×64 | 51.5 ms | 50.1 ms | 50.8 ms |
| 128×128 | 427.6 ms | 387.9 ms | 345.7 ms |

128×128 下三组的实测范围分别为 300–465、291–486、290–465 ms。Graph 相对 stream 的中位数比值约为 1.12 倍，64×64 时两者次序反转。只开启分块 CFL，在 128×128 上 WENO-2、WENO-3、ADER-3 的基线与优化版耗时比依次约为 0.99、1.28、1.00。以上结果保留为复测参照，默认开关保持原值。本工作区的逐次样本与场校验记录位于 `results/cuda_lab/local_2050/`。

Nsight Systems 2025.3.2 的 256×256 Graph 跟踪记录到 311 个时间步、311 次 Graph 启动和 2 次实例化。本机 WSL 报告缺少 GPU 设备活动记录，只能从该报告分析主机侧 CUDA API。Nsight Compute 2022.4.1 连接求解器后收到驱动的 `ERR_NVGPUCTRPERM`，CFL kernel 的硬件计数器数据仍需在有权限的节点采集。

### 融合实测

本轮终止时间取 0.025，每项预热一次、交错测五次，共 120 个计时样本。下表单位为毫秒，给出同一轮的分开版 → 融合版求解器耗时中位数。前一轮 Graph 实验的终止时间为 0.05。

| 方法与启动方式 | 64×64 | 128×128 | 256×256 |
| --- | ---: | ---: | ---: |
| WENO-2，baseline | 13.0 → 12.4 | 71.9 → 70.8 | 392.4 → 448.8 |
| WENO-3，baseline | 28.6 → 28.7 | 183.3 → 183.7 | 2081.4 → 2078.5 |
| WENO-3，stream | 26.1 → 28.0 | 180.2 → 177.4 | 2059.6 → 2050.0 |
| WENO-3，graph | 29.9 → 29.4 | 180.9 → 177.5 | 2062.2 → 2057.0 |

256×256 时，WENO-3 单流的融合收益约 0.5%，WENO-2 的中位耗时则上升约 14%。融合在这张卡上的直接收益是省去 RHS 工作区，速度需要按方法和网格判断。48 组场文件和步数检查全部通过。对 sm_86 的二进制使用 `cuobjdump --dump-resource-usage` 检查，WENO-2 和 WENO-3 的原空间 kernel 均使用 106 个寄存器/线程，五个融合阶段 kernel 均使用 104 个。详细计时、编译资源记录分别位于 `results/cuda_lab/fusion_2050/`、`results/cuda_lab/fusion_resources.txt`。

Nsight Systems 在同一 311 步算例中记录到单流版本的 `cudaLaunchKernel` 从 2178 次降到 1245 次，差值为每步三个 RK 启动。Graph 版本仍重放 311 次，两套实例一共添加的 kernel 节点从 12 个降到 6 个。实际 DRAM 读写量仍需在允许访问性能计数器的 GPU 上采集。

### WENO-3 分块实测

RTX 2050，sm_86 Release，二维周期高斯平流，CFL 0.4，终止时间 0.0125。普通单流、分开 RK、原版 CFL，每项预热一次并计时五次。下表为求解器中位耗时。

| 网格 | 时间步 | 原版 | 共享状态 | 共享状态与界面通量 | 共享通量相对原版加速比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64×64 | 7 | 15.69 ms | 13.57 ms | 10.98 ms | 1.43× |
| 128×128 | 14 | 139.02 ms | 130.90 ms | 54.35 ms | 2.56× |
| 256×256 | 28 | 1.052 s | 1.004 s | 0.624 s | 1.69× |
| 600×600 | 65 | 12.828 s | 12.204 s | 7.448 s | 1.72× |

128×128 的样本波动大，`faces` 耗时范围为 54–142 ms。600×600 的五轮中 `faces` 每轮都快于原版，范围分别为 7.402–7.492 s、12.746–12.883 s。仅缓存状态在该网格上约快 1.05 倍，块内复用界面通量得到进一步收益。该构建的独立 RHS kernel 分别使用 106、126、80 个寄存器/线程。实际 DRAM 流量和运行时占用率需在有计数器权限的节点采集。

33×31 网格上，三种算例、三个启动方式、两个 CFL 设置、两个融合设置和三个分块设置共 108 组检查通过。最大绝对差为 5.33e-15。关闭乘加合并后，三个算例的两种分块均与对应原版逐字节一致。另用 7×5、16×16、31×33 检查小网格、完整块和非整块。计时与场校验见 `results/cuda_lab/tiling_benchmark_2050/`，额外网格及乘加对照见 `results/cuda_lab/tiling_edge_checks.csv`。

本机 Compute Sanitizer 受 Windows WDDM 调试接口限制，未能采集动态内存或竞争报告。下列命令可在支持该工具的 Linux GPU 节点复查尾块和同步点。

```bash
for tool in memcheck racecheck synccheck; do
    FP_WENO3_TILE=faces FP_WENO_FUSE_RK=1 FP_WENO3_LAUNCH=stream \
        compute-sanitizer --tool "$tool" --error-exitcode 23 ./build/final_project \
        --backend=cuda --method=weno3 --problem=quadrant_riemann_2d --boundary=outflow \
        --nx=33 --ny=17 --cfl=0.2 --final_time=0.001 --output=none || break
done
```

## 2026-12-02 GPU 热点

本机 RTX 2050，WSL2，驱动 581.08。二维周期高斯平流终止时间 0.0125，WENO 用 CFL 0.4，ADER-3 用 0.25。WENO-3 采用单流、共享界面通量、分开 RK 阶段；三种方法均用原版 CFL。无采集器的求解器耗时和逐 kernel CUDA event 分开测，每项预热一次再测三次。另一个可执行文件使用同一套 Release 目标文件链接，在同一流的每次 kernel 启动前后插入 event，延后读取。表内占比为各轮该 kernel 时间除以该轮所有求解 kernel 时间后的中位数。不同方法使用的时间步数不同。

| 方法 | 网格 | 步数 | 无采集器求解耗时 | GPU 热点及占比 |
| --- | ---: | ---: | ---: | --- |
| WENO-3 | 600² | 65 | 7.563 s | 分块空间残差 97.51%，CFL kernel 1.34%，三个状态更新合计约 1.14% |
| WENO-3 | 256² | 28 | 0.621 s | 分块空间残差 97.28% |
| WENO-2 | 256² | 16 | 0.426 s | 空间残差 98.08% |
| ADER-3 | 256² | 45 | 3.042 s | x 通量 50.62%，y 通量 48.84% |

256² 激波–气泡、流出边界、终止时间 0.00625 另做一次预热和一次 event 采集。WENO-3 和 WENO-2 的空间 kernel 分别占 97.35%、98.06%，ADER-3 的双向通量合计约 99.52%。

Nsight Systems 成功生成四份时间线。本机 SQLite 有主机 CUDA API 记录，缺少 GPU kernel 活动。600² WENO-3 的 65 次步末同步累计占用主机 7.426 s，这段等待与 GPU 执行重叠。Nsight Compute 连接进程后返回 `ERR_NVGPUCTRPERM`，未取得实际 DRAM 流量、共享内存 bank conflict 或实测占用率。

- **ADER-3** 的两个面通量 kernel 各用 255 个寄存器/线程，256 线程的块在这张卡上每 SM 最多驻留一个。ptxas 报告 x/y 的栈帧分别为 1456/1232 B，两者都有寄存器溢出。可先对比原版和按单元预计算重构多项式的版本，检查栈帧、溢出及求解总耗时。单元多项式含 24 个 double，全网格缓存会增加读写。编译器溢出统计并非运行时流量。
- **WENO-2** 可将 WENO-3 的面通量分块复用移植到其自身的二阶重构，直接对照完整场及空间 kernel 耗时。
- **WENO-3** 的热点 kernel 每线程 80 个寄存器、每块 30208 B 共享内存，编译器报告零溢出。独立副本比较 16×16 与 32×8，均为 256 线程，每项预热后交替计时五次。256² 的中位数从 634.54 降到 632.45 ms，600² 从 7.622 降到 7.558 s，约节时 0.85%。33×31 三个算例的五个输出分量一致。进一步工作应优先区分 WENO 权重计算与 HLLC 面通量的指令开销，并在能访问硬件计数器的节点核对计算吞吐、等待原因和共享内存访问。

[CUDA event 汇总](results/nsight/profile_20261202/kernel_summary.csv) · [主机 API 汇总](results/nsight/profile_20261202/nsys_api.csv) · [分块形状样本](results/nsight/profile_20261202/shape_wall.csv) · [激波–气泡复查](results/nsight/profile_20261202/shock_check.csv) · [原始报告与诊断脚本](results/nsight/profile_20261202/)
