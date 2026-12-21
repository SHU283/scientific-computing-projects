# Report 2 CUDA 后端

从各方法的 `solver.cu` 开始读。这里能看到一次求解分配哪些数组、每个时间步启动哪些 kernel，以及最后怎样取回结果。

| 方法 | 时间推进 | 空间计算 | 比较不同版本 |
| --- | --- | --- | --- |
| WENO-2 | [solver.cu](weno2/solver.cu) 中的两阶段 RK | [spatial.cuh](weno2/spatial.cuh) 计算一个单元的 RHS（空间残差） | [split.cuh](weno2/split.cuh) 和 [fused.cuh](weno2/fused.cuh) |
| WENO-3 | [solver.cu](weno3/solver.cu) 中的三阶段 RK | [spatial.cuh](weno3/spatial.cuh) 直接读取邻居，[tiling.cuh](weno3/tiling.cuh) 把邻域装入 shared memory | [split.cuh](weno3/split.cuh) 和 [fused.cuh](weno3/fused.cuh) |
| ADER-3 | [solver.cu](ader3/solver.cu) 推进一步，检查更新是否有效，必要时缩短步长重试 | [kernels.cuh](ader3/kernels.cuh) 实现时空预测、x/y 界面通量、波速归约与更新 | CFL 可以比较逐线程原子更新与块内归约 |

## 用 WENO-3 对照融合前后

1. **分开计算**（`FP_WENO_FUSE_RK=0`，默认）。在 [split.cuh](weno3/split.cuh) 找到 `out[...] = rhs` 对应的输出。第一阶段先写 `d_rhs1`，再由 [rk_updates.cu](common/rk_updates.cu) 中的更新 kernel 读取它，得到 `d_stage1`。三个阶段共启动六个 RK 相关 kernel。
2. **融合计算**（`FP_WENO_FUSE_RK=1`）。在 [fused.cuh](weno3/fused.cuh) 看同一线程如何算出 `rhs` 并传给 [rk_cell](common/rk_cell.cuh)，直接写出阶段状态。三个阶段共启动三个 RK 相关 kernel，阶段之间仍通过 `d_stage1`、`d_stage2` 交接邻域数据。
3. **对齐实验条件**。比较融合时固定 `FP_WENO3_TILE`、`FP_WENO3_LAUNCH` 和 `FP_CUDA_BLOCK_CFL`。例如先都取 `off`、`stream`、`0`，单独切换融合开关。

[tiling.cuh](weno3/tiling.cuh) 中的 `state` 共享邻域状态，`faces` 还共享块内界面通量。两种 tile 都可以配合 split 或 fused。[launch.cuh](weno3/launch.cuh) 负责流上的提交和 CUDA Graph 的构建与重放。CFL 归约独立于 RK 阶段，WENO 的两种归约入口在 [weno_cfl.cu](common/weno_cfl.cu)。

[cuda_backend.cu](cuda_backend.cu) 提供设备探测、smoke test 和一维状态拷贝。[legacy/](legacy/) 收纳早期求解路径。运行命令、开关取值和数值验证方式见 [CUDA 实验说明](../../CUDA_EXPERIMENTS.md)。
