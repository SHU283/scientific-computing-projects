# OPT-14 · 两阶段与三阶段时间分块

## 目标与实际依赖

普通 TB0 将 stage1、stage2 写入全局显存，通过流内 kernel 顺序向相邻线程块发布整个中间场。WENO-3 每次空间项只依赖坐标轴方向半径 2 的邻居。若同一个块局部重算外圈，就能以额外算术换取更少的跨阶段整场读写。研究版本默认关闭，使用固定 16×16 输出和 256 个线程。

| 版本 | 本块计算范围 | 片上暂存 | 整场状态 |
|---|---|---:|---|
| TB0 | 每阶段读取 20×20，输出 16×16 | F0 状态和面表 30,208 B，另计静态工作区 | base、stage1、stage2、next |
| TB1 | 24² → 20² → 16²，再用普通融合阶段 3 | 前两段 31,232 B | base、stage2、next |
| TB2 | 28² → 24² → 20² → 16² | 43,520 B | base、next |

[temporal.cuh](../../src/backends/weno3/temporal.cuh) 使用两张交替共享状态表。以 TB2 为例，先向 28² 输入表装载带 6 格 Halo 的基准解，第一段输出到 24² 表，第二段复用输入表的前 20² 个位置。原始解在全局缓冲区中保持只读，后两段的 RK 基准量按物理下标重新读取。最终每个输出只有一个写入者。各阶段之间整块同步，线程不依赖其他块已经发布中间值。

```cpp
int ix=(p.periodic?x:gx)-x0+halo+2;
int iy=(p.periodic?y:gy)-y0+halo+2;
const Q* center=a+iy*pitch+ix;
Q base=j==1?*center:t.base.load(id);
Q updated=advance(j,base,*center,local_rhs<A>(center,pitch,p),t.dt);
```

周期问题采用未折回的局部 stencil 坐标和折回后的全局基准地址。流出边界在每一段都以钳位后的物理格子为中心重算外圈。这保证边界外的中间状态来自同一阶段的边界解。原始坐标和 Halo 加法使用 64 位有符号整数。尾块只在最终输出时跳过域外位置，所有线程仍到达阶段屏障。

## 代价和限制

每块三阶段 768 次更新。TB1 为 400+256+256=912 次，增加 18.75%。TB2 为 576+400+256=1,232 次，增加 60.42%。局部 RHS 直接计算四个面，未保留普通 F0 的整块通量表，因此还会重复部分界面计算。共享内存容量、同步、基准场重读和寄存器压力都可能抵消节省的中间流量。与 EF 的总时间差包含这些变化，不能归因于单项访存优化。

`FP_OPT_TEMPORAL=0/1/2` 选择 TB0/TB1/TB2。要求 `FP_WENO_FUSE_RK=1`、16×16、AoS、host、CF0、非原地、普通融合。算术允许原始或独立面复用。与其他实验开关冲突时报错。

```bash
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite single --ids EF TB1 TB2 --sizes 33x31 --check-only
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite interaction --ids TB0Face TB1Face TB2Face --sizes 256x256
```

RTX 2050 严格构建通过四种输入（本地归档）及五种其他规模（本地归档）。调整 Halo 索引后复查 33×31（本地归档） 和 7×3 流出边界（本地归档），后者四象限推进 7 步、激波气泡推进 11 步，时间轨迹和守恒量与 B1 逐位一致。默认 FMA 的完整对照范围见[总表](OPTIMIZATION_SUMMARY.md)。仍需在支持插桩的机器执行内存与同步检查。
