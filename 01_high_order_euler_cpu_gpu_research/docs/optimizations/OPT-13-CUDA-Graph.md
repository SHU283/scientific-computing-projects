# OPT-13 · 整步图、批图和条件图

## 从三阶段图到完整时间步

旧 [RkGraph](../../src/backends/weno3/launch.cuh) 为 ping-pong 的两个方向分别实例化，在 dt 改变时更新对应参数。CFL、D2H 和终止检查仍由主机处理。保留 `FP_WENO3_LAUNCH=graph` 或 `FP_OPT_GRAPH=rk` 对照。新路径在 [opt_solver.cu](../../src/backends/weno3/opt_solver.cu) 用原地最终更新固定设备地址。所有节点通过同一非阻塞流顺序捕获，设备端步长来自 Clock，每步无需主机更新 dt 节点参数。

```text
初始化 → 可选首步 V5
       → [独立 CFL 或上步结果 → choose_dt → RK1 → RK2 → RK3
          → 可选 CF2 终规约 → commit] → 终止检查 → 结果回传
```

`FP_OPT_TIMESTEP=device_graph`、`FP_OPT_RK_INPLACE_FINAL=1` 和 V5 CAS 是完整图的前提。普通 stream 对照用 `FP_OPT_GRAPH=off` 和 `device_dt`。新图的实验入口使用 stream 作为原始 launch 模式。图创建成本包含在真实求解器计时内。逐步 Event 禁用，避免捕获时引入主机观察和额外依赖。

| GRAPH | 节点和重放 | 风险 |
|---|---|---|
| full_step | 捕获一步，每次回读 done | 仍有主机检查 |
| batched | 连续捕获 4、8、16 或 32 步 | 图更大，末批会执行空操作 |
| conditional | WHILE，设备端 commit 后更新条件 | 要求工具链与驱动均支持，实例化仍可能失败 |

`FP_OPT_GRAPH_BATCH_STEPS` 控制批长度。T2 和批图使用相同的保护逻辑。done 置位后，受保护的 V5、清零、dt、更新、CF 合并和时间提交均提前退出。无条件的独立清零只允许在确定会执行的一步中使用。终止后固定指针不交换。图的预分配、首步 V5、最终轨迹下载都在捕获之外。

## 验证与复测

```bash
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite single --ids RKgraph T1 T2 Full Batch --sizes 33x31 --check-only
FP_OPT_RK_INPLACE_FINAL=1 FP_WENO_FUSE_RK=1 FP_OPT_TIMESTEP=device_graph FP_OPT_GRAPH=batched FP_OPT_GRAPH_BATCH_STEPS=4 bash experiments/profile_engineering.sh nsys build-eng-strict
# 支持条件节点的主机再运行
python3 experiments/check_time_pipeline.py --build-dir build-eng-strict --conditional --output results/check-while
```

本机 102 项终止与异常测试（本地归档） 包括四档批长度，严格构建均通过。一次短程 NSYS 记录（本地归档） 共推进 6 步，批长 4，捕获后实例化 1 次，主机发起 2 次 graph launch。没有 GPU kernel 时间线，不能断言空隙缩短。

本机 nvcc 12.0.140 未提供条件 API。另核对了已安装的 CUDA 12.8 运行时头文件中 `cudaGraphConditionalHandleCreate`、`cudaGraphAddNode`、`cudaStreamBeginCaptureToGraph` 和 `cudaGraphSetConditional` 的声明。WHILE 代码通过 `CUDART_VERSION >= 12040` 隔离，显式创建默认值为真的 handle，向 WHILE 子图捕获一步，再在设备上设置下一轮条件。当前没有用支持该 API 的 nvcc 编译或运行 T3。请求该模式时报错，使用者可以显式选择已验证的 batched。
