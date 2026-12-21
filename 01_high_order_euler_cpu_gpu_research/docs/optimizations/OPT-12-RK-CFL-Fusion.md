# OPT-12 · 末阶段与下一步 CFL

## 原始工作与实验设计

CF0 每步先按 V5 读取当前状态并计算两方向最大波速。更新后的解已在阶段 3 线程内生成，若当场计算波速，可省去下一步单独扫描整场的读取请求。代价是加长寄存器活跃区间、增加块规约和同步，并在末步也执行一次不再使用的波速计算。

| FP_OPT_CFL_FUSION | 调度 | 工作区 |
|---|---|---|
| off | 每步独立 CFL，默认 | 原 CFL 缓冲 |
| atomic | 初始 V5，末阶段块最大值由线程 0 分方向提交 CAS | 两个 64 位字 |
| two_stage | 初始 V5，末阶段写块最大值，再由 256 线程单块合并 | 额外 16 × 空间块数 B |

[阶段调度](../../src/backends/weno3/opt_solver.cu) 使用明确的流顺序。第一个有效步前读取初始解。T0 在主机复制 Mx/My 后计算 dt，设备时间方案由 `choose_dt` 保存 mx/my/dt 快照。此后当前 RK 只读 dt 和各阶段的解，原最大值缓冲区可以安全地复用。CF1 在阶段 3 前以独立的受保护 kernel 清零两个标量。CF2 在初始化时申请 partial，之后每个有效块覆盖一个条目，无需预清零。

[空间内核](../../src/backends/weno3/opt_dispatch.cu) 先完成原 RK 舍入，将同一个局部值 v 交给存储和波速计算。粗化时同一线程先合并多个有效输出。无效格贡献零并继续参加屏障。线性编号为 ty×BX+tx，跨 warp 的 double2 由第一个 warp 完成最终合并，空间块按 by×gridDim.x+bx 编号。与 [OPT-01](OPT-01-CFL-Reduction.md) 相同，两个方向独立取最大，沿用原转换、声速函数、密度压力下限和 CAS 模板。设备 done 在任何写入、屏障或清零前整块一致判断。

## 消融和限制

```bash
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite single --ids EF CF1 CF2 --sizes 33x31 --check-only --events
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite interaction --ids CFT1 CFGraph CFDeep --sizes 600x600
```

要求融合 RK、V5 CAS 和 TB0。关闭选项回到 CF0。EF/CF1/CF2 固定相同的 RK 结构。初始 CFL 包含在首步 Event，后续最大值工作已计入 fused3（CF2 连同终规约），比较完整 step 和无插桩 solver。即便 CF0 禁用融合，通用实验 kernel 仍有一组静态 warp 临时值，16×16 为 128 B。应将其与原 RK 路径的差异分开报告。

完整对照（本地归档） 涵盖三个物理算例和常量场。跨规模检查（本地归档） 包含尾块和 1024²。时间状态回归（本地归档） 覆盖 CF1/CF2 与设备步长、直接批提交、整步图和批图的组合。上述严格构建通过，暂无 HBM 读取量和真实性能收益结论。
