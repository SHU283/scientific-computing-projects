# OPT-15 分阶段自动调优

## 原实现与假设

OPT-01 已独立扫描规约线程数和 Grid。B1 采用 16×16、AoS、共享状态与两张通量表、分离 RK、主机 dt、stream 和 V5 CAS。它在不同硬件上可能受到寄存器用量、共享内存驻留、尾块比例和主机同步的不同限制。固定参数难以同时适应小网格与大网格。全排列又会引入大量不兼容构建，增加编译、校验与设备时间。

本模块仅在独立实验脚本中选择候选，求解器不读取调优缓存，默认配置和运行成本保持原样。假设少量分阶段筛选可缩小后续精测范围。没有据此宣称内核获得加速。

## 数据流与源码

1. [gpu_info.cu](../../experiments/gpu_info.cu) 读取当前可见设备名称、计算能力、SM 数、每 SM 寄存器和共享内存、每块和每 SM 的线程上限、普通及可选共享容量、Toolkit、runtime 和驱动 API 版本。选择显卡使用 `CUDA_VISIBLE_DEVICES`。驱动 API 返回的 CUDA 兼容版本与发行版驱动号含义不同。
2. [run_autotune.py](../../experiments/run_autotune.py) 的 `candidates` 给出各阶段有限候选。`resource_limit` 按实际线程块与逻辑输出高度 H 计算动态共享预算。状态占 `32(BX+4+状态补列)(H+4)` B。X、Y 面分别占 `32(BX+1+通量补列)H` 和 `32(BX+通量补列)(H+1)` B。F0 取两者之和，F1 取较大者，F2 和 F3 仅取 Y。超过动态容量或线程上限的组合写入 `skipped.json`。实际静态共享内存、寄存器和最大驻留块数仍由求解器加载具体 kernel 后检查。
3. [run_ablation.py](../../experiments/run_ablation.py) 用同一程序和工作量依次校验并随机交错计时。每阶段重测 B1，另保留前一阶段的实验候选。每阶段只将通过校验且预热 5 次后 10 次完整求解器耗时的算术平均值最低的实验配置带到下一阶段。最后重新测试各阶段入围者，允许 B1 在最终确认阶段胜出。
4. 默认按 GPU 名称、网格和物理算例分别落盘，再按时间戳隔离。`decisions.json` 保存每次选择及其原始配置。`selected.json` 含确认结果、硬件、算例、终止时间、构建路径和哈希。处理失败会在对应目录写 `FAILED.json` 并停止，禁用部分批次排名。

| 阶段 | 搜索内容 | 资源与代价 |
|---|---|---|
| shape | 7 种形状和每线程 2 或 4 个输出 | 宽行布局可能改善访问合并，也会改变尾块覆盖、Halo 和每线程活跃变量 |
| layout | 共享 SoA、全局 SoA、AoSoA 8/16/32、状态与通量补列 1/2/4、外部寄存器构建 | 可能减少事务或冲突，也可能增加索引、共享容量或 spill |
| communication | 保留上轮候选，另测 16×16、32×8 的 F0/F1 与 32×8 的 F2/F3 | 共享表减少与同步、Shuffle 代价可能相抵 |
| pipeline | 分离、融合、深度融合、原地、CF0/1/2、主机或设备 dt、整步或批图、按 4/8/16/32 步提交 | 可能减少中间数组、启动或同步，可能增加寄存器与末批空转 |
| cfl | 128/256/512 线程和部分 SM 倍数组合、内部快路径、跳过 Halo 角点 | 规约并行度和强制提交次数依赖输入大小，Grid 由求解器截断 |
| confirm | 在独立轮次中重测 B1 与各阶段入围配置 | 筛选偏差可能使初次领先消失，使用新样本确认 |

只在有依赖的配置上比较。同一阶段的总体排名包含多项变化；若要归因于单个因素，应回到 [消融指南](ABLATION_GUIDE.md) 的父子实验。寄存器限制来自单独构建，选择 `--reg-build-dir` 引入候选。没有提供独立二进制时不扫描编译器上限。使用 `--fma-control-dir` 时还需提供配套的严格寄存器构建。

## 复现和验证

```bash
python3 experiments/test_engineering.py
python3 experiments/run_autotune.py --plan-only
python3 experiments/run_autotune.py --build-dir build-eng-strict \
  --smoke --sizes 7x3 --warmup 0 --repeats 1
CUDA_VISIBLE_DEVICES=0 python3 experiments/run_autotune.py \
  --build-dir build-engineering --fma-control-dir build-eng-strict \
  --sizes 600x600 --cases gaussian_advection_2d --warmup 5 --repeats 10
```

`--plan-only` 无需 GPU。预览中的 Grid 参数用 SM 倍数表示。实际搜索每次限定一个网格、一种算例和一个可见设备。`--smoke` 每阶段只增加一个挑战配置。省略运行脚本即关闭自动调优。

本机 WSL、RTX 2050、sm_86、16 SM、CUDA 12.0，使用 `FP_STRICT_FP=ON` 完成 7×3 周期高斯功能测试。五轮筛选和一次确认各执行 3 组检查，累计 18 组含重复基线。全部轨迹与终态逐位相同，18 次独立调用返回有效计时。已回读六个阶段的原始数据、配置、硬件、摘要、图表和选择记录（本地归档）。最后一轮逐位结果（本地归档） 可直接核查。功能测试无预热、每组仅 1 次，且同时有其他正确性任务，因此不能把本次选择用作性能结论。

## 边界

分阶段贪心选择可能错过跨阶段耦合。动态内存筛查不预测 bank conflict、实际 HBM 字节、spill 或达到的占用率，仍需 NCU 验证。未做大规模、多 GPU 调优；条件 WHILE 和时间分块留在显式消融中，避免不支持的工具链或大 Tile 被自动引入。请在正式目标卡上用足够重复轮次，复测入围配置并审查原始波动和数值结果；脚本不会自动推广候选到生产。
