# OPT-02 · GPU 驻留步长与时间提交

## 依赖和数值语义

原 [T0](../../src/backends/weno3/solver.cu) 每步将两个最大值传回 CPU，计算 dt 后提交三次 SSP-RK 更新。标量数据很少，传输依赖仍会隔开 CFL 和空间算子。新 [opt_solver.cu](../../src/backends/weno3/opt_solver.cu) 让设备上的 `Clock` 保存 time、dt、mx、my、step、done 和 error。`choose_dt` 先从两个无符号字恢复 FP64 最大值，再执行与主机相同的倒数网格间距乘法。

```cpp
const double sum = __dadd_rn(__dmul_rn(fmax(x,1.e-12),p.ix),
                             __dmul_rn(fmax(y,1.e-12),p.iy));
const double raw = p.cfl / sum;
const double dt = fmin(raw, p.stop - state->time);
```

主机先验证有限且正的 CFL 和有限终止时间。两个乘积分别舍入，阻止 nvcc 把主机的乘法与加法合成一条 DFMA。候选波速仍遵循 OPT-01 对单向 NaN 的过滤，非有限最大值、无效步长或时间无进展会置 error 和 done。此后所有更新统一退出，主机拒绝该次结果。最终 RK 输出成功进入同一流后才由 `commit` 更新时间、步数和终止状态。运行时 CUDA 错误通过流同步抛出。

| 版本 | FP_OPT_TIMESTEP | 每次主机检查的工作 | 适用条件 |
|---|---|---|---|
| T0 | host | 一步，传回 Mx/My | B1 或 E0，原默认 |
| T1 | device_dt | 一步，仅读回 done | 设备 dt，仍有每步同步 |
| T2 | device_batch | 4、8、16 或 32 步，仅读回 done | 末批额外节点必须空转 |
| 整步图和批图 | device_graph | 一步或一批 | full_step 或 batched |
| T3 | device_graph | 一次条件图提交，结束后读状态 | conditional，需要支持 WHILE 的构建与运行时 |

T1 起要求 `FP_OPT_RK_INPLACE_FINAL=1`、V5 CAS 和 stream。关闭开关恢复主机 dt。为了跨批次固定地址，原地模式保留每个线程独占的基准值，见 [OPT-11](OPT-11-RK-Fusion.md)。选择 device_batch 时，流内每个操作都有 done 保护，包括清零和 V5 读取。空间 kernel 在任何屏障、Shuffle 之前整块一致退出。每批结束只拷贝 4 字节标志，求解结束再读取 Clock。仅启用 TRACE 时按 max_steps 分配设备轨迹，结束后一次传回；常规计时没有这笔写入。

## 收益假设和限制

设备标量 kernel、终止检查及末批空转都有成本。批次越长，短问题的空转可能越多。实验比较应保持布局、CFL、RK 原地策略不变，分别计入图实例化、主机等待和最后一次拷贝。没有把减少同步次数换算为实测提速。条件图限制见 [OPT-13](OPT-13-CUDA-Graph.md)。

## 复测

```bash
python3 experiments/check_time_pipeline.py --build-dir build-eng-strict --output results/recheck-time
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite single --ids FIP T1 T2 Full Batch --sizes 33x31 --check-only
```

本机检查（本地归档） 中 18 种组合分别验证初始终止、零步上限、一步、三步上限和末步截断，共 90 次与 B1 对照。另有 4 项非法 CFL 和 8 项非法配置拒绝测试。累计 102 项通过。运行时异常和有限精度检查不能替代 Sanitizer，当前 WSL 未获得有效插桩。
