# OPT-00 · CUDA 测量与基线

## 基线和工作区

原实验工作树没有 Git 元数据。公开的[基线快照](../../results/engineering/baseline/before.tar.gz)保留了重建 B0 需要的 src 和 include，文件内容与实验时相同。精简后压缩包的 SHA-256 为 `2f3439fbfed9ba5c7f143493797ce157014c9f30615941aa88584b6cdba8636c`。原始构建缓存及二进制文件留在本地。

| 对照 | 入口 | 用途 |
|---|---|---|
| B0 | [重建脚本](../../experiments/build_legacy.sh) 复原 OPT-01 前的五个文件，其他依赖取快照 | 可追溯的论文旧路径，off、baseline、逐线程 CAS、分离 RK。没有论文提交哈希可验证源码身份 |
| B1 | [原 WENO-3 调度](../../src/backends/weno3/solver.cu) | faces、16×16、AoS、V5 CAS 256 线程、4×SM 上限、分离 RK、stream |
| E0 | [实验调度](../../src/backends/weno3/opt_solver.cu) 配置 `FP_OPT_ENGINE=1` | 与 B1 同算法参数，使用通用视图、动态共享表、显式流和新的提交接口。由 E0 对照计算单因素收益 |

原 `PhaseProfile` 在阶段间插入同步，进程墙钟又含探测及启动。二者难以分离短 kernel 和主机开销。本轮把算术微基准、同流事件、无插桩求解器和分析器分为独立调用。各自保留原始样本。

## 计时范围

1. [算术微基准](../../experiments/arithmetic_bench.cu) 固定输入、方向和项数，预分配工作区和 Event，验证两个方向及异常分支，读回输出并保存校验和。单独调用 WENO、HLLC。错误会中止该模式计时。
2. [独立 CFL](../../experiments/cfl_reduction_test.cu) 计入清零及全部规约。`--bench-all 360000 5` 生成 600² 的配置扫描。`CF1/CF2` 将后续波速合并进 fused3，不能从该实验推算时间步收益。
3. [流内计时](../../src/backends/weno3/opt_solver.cu) 用 `Events::mark/end` 成对记录，复用固定事件池，每步结束后读取。`cfl` 覆盖独立规约，`rhs1..3` 和 `rk1..3` 分开，融合用 `fused1..3`。`step` 从该步开始到最后一项工作，含首步初始 CFL。`solver` 从初值上传到最终回传，包含同步及记录引起的设备空隙，不含申请和释放。批图或条件图不允许插入本组逐步事件。
4. [微基准入口](../../experiments/run_microbench.py) 另起无 Event 的完整调用，`solver_host_ms` 使用求解器自身计时，包含分配与释放。正式比较使用[消融入口](../../experiments/run_ablation.py) 的随机交错样本，父配置与候选的 GPU、时间、网格、步数、物理问题须一致。比较默认设置和实验设置时保留 E0 的额外指令与资源代价。加载一次数据的微基准不能推断端到端耗时。

## 指令、设备时间线和 Roofline

[分析脚本](../../experiments/profile_engineering.sh) 支持 registers、ptx、sass、sanitizer、nsys 和 ncu。`FP_PROFILE_CUDA=ON` 在 Release 添加 lineinfo 与 ptxas 资源输出。SASS 统计区分 64/128 位装载、局部空间访问、DFMA、DMUL、DADD、MUFU 和 SHFL。静态次数不能替代执行次数。寄存器影响驻留上限，额外 spill 可能把压力转移到 L1/L2 或 DRAM。

NSYS 将 SQLite 中的内核、传输和 memset 时间段做并集，计算首尾之间没有这些记录的时间。该量只表示被捕获活动的间隙。主机 API 用时不能等同于设备启动延迟。单独检查 cudaGraphLaunch、实例化、参数更新和同步。NCU 先查询本机指标，使用已安装的完整分析章节及可用的附加指标。核对 shared wavefront、冲突、缓存、sector、分支、活跃和 eligible warp、stall、寄存器以及本地访存。重放改变时钟、缓存与排队，禁止与正式样本合并。

[分析器](../../experiments/analyze_engineering.py) 中普通 FP64 工作量定义为执行的 DADD + DMUL + 2×DFMA，按线程、谓词有效计数。强度 I = 工作量 / (DRAM 读字节 + 写字节)。按普通 FP64 峰值 P（GFLOP/s）与带宽 B（GB/s）计算上界 min(P, B×I)。输入 `FP64_GFLOPS` 与 `DRAM_GBS` 需对应同一块卡，记录来源，不使用张量核。除法、开方和同步占用时间，未折算为虚构的 FLOP 数。计数缺失或零流量时强度及相应上界为 N/A。

## 开关与验证

```bash
python3 experiments/run_microbench.py --build-dir build-eng-strict --grid 33x31 --warmup 1 --repeats 2 --output results/my-events
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite single --ids E0 --sizes 33x31 --check-only
bash experiments/profile_engineering.sh ncu build-engineering
bash experiments/profile_engineering.sh nsys build-engineering
```

不设置 `FP_OPT_EVENTS` 即关闭 Event。此次 RTX 2050 的[流内检查](../../results/engineering/micro-verified/summary.csv)仅验功能。旧版与 B1 在严格构建的三种算例（本地归档）下输出 CSV 和步数一致。默认 FMA 对照出现低位差，保留失败证据（本地归档）。NCU（本地归档） 返回 ERR_NVGPUCTRPERM。NSYS（本地归档） 只有主机记录，无法分析设备空隙或确定 Roofline 点。四种 Sanitizer（本地归档） 在插桩前退出，没有取得零错误证明。当前可用的是 Event、SASS、ptxas 及逐位数值验证。详见[复测指南](ABLATION_GUIDE.md)。
