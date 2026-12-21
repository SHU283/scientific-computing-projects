# WENO-3 消融与复测指南

在项目根目录的 Linux 或 WSL 终端运行。Python 3.10 及以上即可，不依赖 NumPy。每次使用新的输出目录，未传 `--output` 时按 UTC 时间戳创建。以下示例不改变程序默认配置。

<a id="fixed-stage-run"></a>

## 专用 Q/K 的 RK3 融合实验

[内核实现](../../src/backends/weno3/fixed_stage.cuh)只在 `FP_A11_REVIEW=ON` 的 padding 构建中使用。沿用 Q/K 的 `FP_WENO_FUSE_RK=0`、`FP_WENO3_TILE=faces` 和 stream 提交。保留原 CUDA CFL，不打开通用优化引擎。新开关 `FP_WENO3_A11_STAGE` 只允许以下三种取值。

| 标记 | 取值 | 阶段处理 |
|---|---:|---|
| R | 0 或未设置 | 256² 为 Q，600² 和 1024² 为 K。三次 RHS 和三次 RK 更新分开 |
| F | 1 | 同一内核计算 RHS 与 RK，从全局布局重读当前单元 |
| V | 2 | 同一内核计算 RHS 与 RK，用共享内存中的当前单元 |

B 只提供 A11 原始数值基准。F、V 分别对比 R，V 再对比 F。每档每组每批预热 5 次、正式计时 10 次，按轮打乱，种子 13001 和 14009。NCU 跳过前 6 次匹配启动，采集第 7 次（第一阶段），NSYS 的 `nsys_rhs_rk_ms` 汇总三个阶段的完整内核时间。普通 Release 和严格浮点版本分开构建，计时使用前者。

```bash
bash experiments/run_stage_fusion.sh results/stepwise/a100-A11-2GgBadwO/layout stage-review
```

上述脚本针对 A100（sm_80）。输出目录必须是新目录。需要 CUDA 工具链、CMake、Compute Sanitizer、NSYS 和 NCU。单独检查小网格与常量场时，运行 `python3 -B experiments/test_stage_fusion.py --exe stage-review-build-OFF/final_project --previous results/stepwise/a100-A11-2GgBadwO/layout`。严格版将 OFF 替换为 ON 且增加 `--strict`。检查完整三档周期高斯平流时另加 `--formal`。

<a id="step-io-run"></a>

## 固定入选内核后的 CFL 通信与等待实验

沿用上节的构建和工作负载，保持 CPU 端计算时间步、每步 CFL 参数、浮点算术和初末场拷贝不变。先按阶段融合的两批均值固定 256² 的 F、600² 的 K、1024² 的 V，统一记作本轮 R。B 仍为原始 A11。每组独立两批，种子 15013 和 16001，每批预热 5 轮并计时 10 轮。

| 组 | `FP_WENO3_A11_IO` | 每步 CFL 清零与回传 | 步末显式等待 |
|---|---:|---|---|
| R | 0 或未设 | 各两次 8 B | 保留 |
| P | 1 | 各一次 16 B | 保留 |
| D | 2 | 各两次 8 B | 省去 |
| J | 3 | 各一次 16 B | 省去 |

```bash
bash experiments/run_stage_fusion.sh results/stepwise/a100-A11-2GgBadwO/layout io-review --step-io
python3 -B experiments/probe_stage_transfers.py > io-review/transfers.log
```

第二条命令单独诊断传输，需保证可加载 `libcudart.so`。在输出目录内用 `comparison.csv` 对照配对计时，用 `profiles.csv` 核查调用数。保留了 NSYS 导出的 SQLite 时，可从工程根目录运行 `python3 -B experiments/stage_copy_gaps.py io-review`。其中 step_gap_ms 汇总前一步最后一个内核结束至下一步首次清零的间隔，second_read_ms 汇总每步第一次标量读回结束至第二次读回结束的间隔。两者只反映该条轨迹，不能直接当作可节省的墙钟时间。

D/J 依靠同一条流保证先后次序。开启阶段剖析或 `FP_CUDA_CFL_PROFILE=1` 时保留原来的步末等待，以维护诊断时间边界。普通逐步轨迹记录不启用事件剖析。两种构建都要求 P、D、J 对 R 的终态和 CFL 轨迹逐位一致。

<a id="local-balance-run"></a>

## A11 局部访存与 FP64 权重实验

三组实验都使用下一节的普通 Release 和严格构建命令，保留 `FP_A11_REVIEW=ON`、`FP_FIXED_SET=padding`、`FP_PROFILE_CUDA=OFF`。计时与分析器独立运行。每个输出目录必须是新目录。首批 5 次预热、10 次正式计时，复测另换随机种子，再做相同次数。主程序未设置实验选项时继续使用原路径。

| 组 | 环境变量 `FP_WENO3_A11_LOCAL` | 与同批对照的区别 |
|---|---:|---|
| B、Z、Z4 | 0 或不设 | 原 A11、仅 τ=0 分支、四块加 τ=0 分支 |
| C | 0 | 仅 1024²，Z4 的共享内存偏好从 80% 提到 100% |
| S | 1 | 用 3 KiB 共享内存暂存面序号、有效宽度和高度。1024² 对照 C，其他网格对照 Z4 |
| M | 2 | 从线程坐标重算面序号 |
| D | 3 | x 和 y 面各自独立循环 |
| P | 4 | 计算完整矩形块的面，包括已做边界延拓的多余面，写回时仍检查有效网格 |
| T | 5 | 在可证明 FP64 修正因子舍入为 1 的范围内省略原始权重除法 |
| Q | 6 | 在 T 的范围内同时使用常量输入的映射权重，保留最终加权和与相除 |
| Q4 | 6 | 固定使用四块配置的 Q |
| H | 6 | 固定使用 100% 共享内存偏好的 Q4。600² 的 Q4 已使用该值 |
| K | 7 | 以 H 为对照，在 Q4 上加入 S 的三个共享内存槽 |

S、M、D、P 要求 `FP_WENO3_A11_ZERO_TAU=1` 和 `FP_WENO3_A11_LB4=1`。T、Q 使用上一轮各网格的最快配置，256² 以 Z 为对照，600² 和 1024² 以 Z4 为对照。边缘块使用 33×31 的周期高斯平流、四象限 Riemann 和激波气泡算例。常量场另测 9×7、17×33。不要把不同批次的绝对时间直接相减。

```bash
set -e
prev=results/stepwise/a100-A11-2GgBadwO/layout
python3 -B experiments/test_local_balance.py
python3 -B experiments/test_balance_constant.py --exe build/final_project --previous "$prev"
for mode in local-balance rounding combo; do
  out="review-$mode"
  python3 -u experiments/run_a11_review.py "--$mode" --previous "$prev" --out "$out" \
    init tail sanitize validate screen repeat
  python3 -u experiments/profile_a11_review.py --out "$out" --plan "$out/plan.json"
  python3 experiments/a11_local_traffic.py "$out" --export
  if [ "$mode" = local-balance ]; then
    python3 -u experiments/run_a11_review.py --local-balance --previous "$prev" --out "$out" shared
  fi
  python3 experiments/check_local_balance.py "$out"
  python3 experiments/profile_a11_review.py --out "$out" --plan "$out/plan.json" --audit-only
done
```

首轮按各网格的正式计时均值选出 S、M、D、P 中前两名，第二轮选出 T、Q 中第一名。复测保留 B、Z、Z4 和入选者，1024² 的 S 入选时同时保留 C。两轮分别使用种子 7993 / 8951 和 9137 / 9929。额外的 `shared` 复测只比较 1024² 的 B、Z4、C、S，种子 10039。归档中的这批补测在第二轮采样结束后运行。第三轮 `combo` 比较 B、Z4、Q4、H、K，256² 另带 Z 和 Q，600² 省略重复的 H。复测保留除 H 以外的所有组，种子为 11003 / 12007。

筛选与复测分开解释。误差在容差内但未能逐位一致的方案仍允许计时诊断，不能自动替换默认路径。离线复核时仅运行 `check_local_balance.py`、`profile_a11_review.py --audit-only` 和不带 `--export` 的 `a11_local_traffic.py`，用归档路径替代 `$out`。

<a id="zero-tau-run"></a>

## A11 的 WENO-Z 零值分支

[实验结果](OPT-05-Register-Pressure.md#zero-tau)使用普通 Release 做计时和采样，另编译关闭 FMA 收缩的严格对照。请在独立构建目录运行，避免与下节带行号的构建混用。准备好 A11 的 `layout` 目录（包含 `winners.json`、`correctness.csv` 和三档网格的原始轨迹）。复现本次数据需相同的设备配置和 CUDA 工具链。

```bash
set -e
prev=results/stepwise/a100-A11-2GgBadwO/layout
for dir in build strict; do
  strict_fp=OFF
  if [ "$dir" = strict ]; then strict_fp=ON; fi
  cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_CUDA=ON \
    -DFP_ENABLE_OPENMP=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DFP_FIXED_SET=padding \
    -DFP_PROFILE_CUDA=OFF -DFP_STRICT_FP="$strict_fp" -DFP_A11_REVIEW=ON
  cmake --build "$dir" --target final_project gpu_info --parallel 6
done
python3 -u experiments/run_a11_review.py --zero-tau --previous "$prev" init tail sanitize validate screen
cuobjdump --dump-resource-usage build/final_project > resources.txt
python3 -u experiments/profile_a11_review.py --out review --plan review/plan.json
python3 experiments/a11_local_traffic.py review --export
python3 -u experiments/run_a11_review.py --zero-tau --previous "$prev" repeat
python3 experiments/check_zero_tau.py review
python3 experiments/profile_a11_review.py --out review --plan review/plan.json --audit-only
```

`FP_WENO3_A11_ZERO_TAU=1` 在原 A11 入选模板上启用 Z，配合 `FP_WENO3_A11_LB4=1` 及对应共享内存配置得到 Z4。不能与 warp 分工或分段重读开关叠加。两批都测全部四组，`repeat` 只复核性能，不改变数值准入。离线复查[已归档数据](../../results/stepwise/a100-ztau-Zv5SzzeL/review/)时，使用上面最后两条命令并把 `review` 换成归档路径。已有 `source.csv.gz` 时可直接运行 `a11_local_traffic.py`，省略 `--export`。

<a id="a11-review-run"></a>

## A11 后续实验的复现方法

[实测结果和取舍](OPT-05-Register-Pressure.md#a11-review)对应三种可选实现。默认构建不编译额外的核实例。显式启用 `FP_A11_REVIEW` 时仍由运行参数选择版本，未设置任何新参数就使用原 A11。每次在干净环境使用新目录。需要 A11 的基线结果目录和旧版可执行文件，后者用于 256² 跨构建对照。

```bash
set -e
prev=results/stepwise/a100-A11-2GgBadwO/layout
# 指向上一轮保留的原版 A11 build/final_project
old="${A11_ORIGINAL_EXE:?set A11_ORIGINAL_EXE}"
for dir in build strict release plain; do
  line=OFF; strict_fp=OFF; review=ON
  case "$dir" in
    build) line=ON ;;
    strict) line=ON; strict_fp=ON ;;
    plain) review=OFF ;;
  esac
  cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_CUDA=ON \
    -DFP_ENABLE_OPENMP=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DFP_FIXED_SET=padding \
    -DFP_PROFILE_CUDA="$line" -DFP_STRICT_FP="$strict_fp" -DFP_A11_REVIEW="$review"
  cmake --build "$dir" --target final_project gpu_info --parallel 6
done
python3 experiments/test_a11_mapping.py
python3 -u experiments/run_a11_review.py --previous "$prev" init tail sanitize validate screen confirm
cuobjdump -sass build/final_project | gzip > sass.gz
python3 experiments/a11_sass.py sass.gz review/sass
python3 -u experiments/profile_a11_review.py --exe build/final_project --out review --plan review/plan.json
python3 experiments/a11_barriers.py review
python3 -u experiments/a11_release.py --old "$old"
python3 -u experiments/a11_confirm.py
python3 experiments/check_a11_review.py review --previous "$prev"
python3 experiments/profile_a11_review.py --out review --plan review/plan.json --audit-only
python3 experiments/a11_release.py --audit
```

在 1024²、600²、256² 上只为各自 A11 入选模板启用新开关。使用 plan.json（本地归档） 的 `plans[网格][组名]` 全部环境变量。以下例子从已生成的计划精确重放 1024² 的四块候选，去掉新参数即可回到基线。

```bash
python3 - <<'PY'
import json, os, subprocess
flags = json.load(open("review/plan.json"))["plans"]["1024x1024"]["R1C1"]
env = {k:v for k,v in os.environ.items() if not k.startswith("FP_")}
env.update(flags, FP_OPT_PRINT="1", FP_CUDA_TIMING="1")
subprocess.run(["release/final_project", "--method=weno3", "--backend=cuda",
                "--nx=1024", "--ny=1024", "--problem=gaussian_advection_2d",
                "--boundary=periodic", "--cfl=0.4", "--final_time=0.0125",
                "--output=none"], env=env, check=True)
PY
```

`FP_WENO3_A11_WARP_FACES=1`、`FP_WENO3_A11_LB4=1`、`FP_WENO3_A11_SCOPED_RELOAD=1` 三选一。共享内存偏好由 `FP_WENO3_A11_CARVEOUT` 独立指定，支持 -1（默认）、60、80、100。不要在普通计时中设置 `FP_PHASE_PROFILE`。分析机需安装 NCU、NSYS 和 Compute Sanitizer。可选命令 `python3 experiments/plot_a11_review.py review` 使用 Matplotlib 和中文字体绘制普通 Release 的配对区间。

<a id="fixed-faces"></a>

## 当前实验入口 · 专用空间核

[A11 共享内存补列](OPT-08-Shared-Bank-Conflict.md)继承 A10 入选的每档块形、算术、共享与显存布局以及 CFL。默认[逐项入口](../../experiments/run_stepwise.py)读取 [fixed_baseline.json](../../experiments/fixed_baseline.json)。先执行 `python3 experiments/run_stepwise.py` 查看各档当前配置。若仅需检查状态表的单因素配对，可用 `python3 experiments/run_stepwise.py --change SHARED_STATE_PAD=toggle` 预览。该操作只将 0 变为 1，或将非零值变为 0，通量表补列不变。执行时需指定 `--run --build-dir build-padding --output 新目录`。配对复核要求两组逐位一致。

### 复现 A11 的 16 组补列对照

使用原 A10 九组结果中的 `winners.json`、`correctness.csv` 和入选轨迹。完整离线复核还会读取其计时日志和严格构建的逐位对照。以下命令只运行补列实验。以同批 S0F0 为对照，常规 Release 计时，关闭浮点收缩的 Release 只检查同构建内的数值一致性。

```bash
set -e
for pair in build-padding:OFF strict-padding:ON; do
  dir=${pair%:*}
  cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_CUDA=ON -DFP_ENABLE_OPENMP=ON \
    -DCMAKE_CUDA_ARCHITECTURES=80 -DFP_FIXED_SET=padding -DFP_STRICT_FP="${pair#*:}"
  cmake --build "$dir" --target final_project gpu_info --parallel 6
done
prev=results/stepwise/a100-A10-W3e0YB4y/layout
out=results/stepwise/example-a11
python3 experiments/run_fixed_layout.py --padding --build-dir build-padding --strict-dir strict-padding \
  --previous "$prev" --output "$out" --run
python3 experiments/check_fixed_padding.py "$out" --previous "$prev"
python3 experiments/profile_fast_faces.py "$out" --build-dir build-padding
python3 experiments/summarize_fixed_padding.py "$out"
python3 experiments/inspect_layout_launch.py "$out"
```

汇总脚本包含对两种 Nsight 采集的核验。可选的 `python3 experiments/plot_fixed_padding.py "$out"` 使用 Matplotlib 生成对照图。若保存了 A10 原始可执行文件，将其路径赋给 `archive` 后可以复核 33×31 尾块。下列脚本会验证两轮二进制文件的哈希。

```bash
python3 experiments/test_fixed_global.py --previous "$prev" --round "$out" \
  --old "$archive" --new build-padding/final_project > "$out/tail.log"
python3 experiments/check_shape_tail.py "$out" "$out/tail.log" build-padding/final_project strict-padding/final_project
```

### 历史 A10 块形配对

如需在旧起点仅比较块形，显式指定 `--previous results/stepwise/a100-A10-W3e0YB4y/layout` 和 `--change BLOCK_SHAPE=8x8`，配合下方的 `build-shape`。新优化要先在专用路径中实现对应特化，再登记到 [solver.cu](../../src/backends/weno3/solver.cu) 和 [run_fixed_step.py](../../experiments/run_fixed_step.py)。缺少特化时脚本拒绝运行。

### 复现 A10 七种块形与两种多输出配置

在同一份源码上构建两个版本。正常 Release 用于计时和 Nsight，关闭浮点乘加收缩的 Release 只作同构建内的逐位对照。脚本会检查设备、编译选项和 A08/A09 分档配置。使用新的输出目录。

```bash
set -e
for pair in build-shape:OFF strict-shape:ON; do
  dir=${pair%:*}
  cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_CUDA=ON -DFP_ENABLE_OPENMP=ON \
    -DCMAKE_CUDA_ARCHITECTURES=80 -DFP_FIXED_SET=shape -DFP_STRICT_FP="${pair#*:}"
  cmake --build "$dir" --target final_project gpu_info --parallel 6
done
prev=results/stepwise/a100-A08-9oYpxIzd/layout
out=results/stepwise/example-a10
python3 experiments/run_fixed_layout.py --shape --build-dir build-shape --strict-dir strict-shape \
  --previous "$prev" --output "$out" --run
python3 experiments/check_fixed_shape.py "$out" --previous "$prev"
python3 experiments/profile_fast_faces.py "$out" --build-dir build-shape
python3 experiments/check_fixed_profiles.py "$out"
python3 experiments/summarize_fixed_shape.py "$out"
python3 experiments/analyze_shape_warps.py "$out"
python3 experiments/inspect_layout_launch.py "$out"
```

`FP_WENO3_FIXED_BLOCK` 和 `FP_WENO3_FIXED_OUTPUTS` 必须成对出现。每组预热 5 次，10 轮随机交错，按全部正式样本的完整求解器算术均值选型。只允许与前轮终态和轨迹逐位一致的候选入选。多输出若仅终态有低位差异，须先通过严格对照、轨迹一致、正性与守恒检查，且最大尺度化误差不超过 512 × FP64 机器精度 × 步数，才可保留诊断计时。

另有 33×31 尾块回归，需要给 `archive` 指定本轮父配置使用的 A08/A09 原始可执行文件。两份二进制文件均按 SHA-256 核对。

```bash
python3 experiments/test_fixed_global.py --previous "$prev" --round "$out" \
  --old "$archive" --new build-shape/final_project > "$out/tail.log"
python3 experiments/check_shape_tail.py "$out" "$out/tail.log" build-shape/final_project strict-shape/final_project
```

<a id="pair16"></a>

### 单独复测 16×16 每线程一格与两格

用含 `SELECT_SHAPE(16,16,2)` 的源码按上面的命令重新编译两份 shape 构建。沿用 A08/A09 的算术和布局，只改每线程输出数。两组均为 16×16 个线程，覆盖 16×16 和 16×32 个网格。原九组清单和后续实验的分档配置保持独立。

```bash
prev=results/stepwise/a100-A08-9oYpxIzd/layout
out=results/stepwise/example-a10-16x16-k2
python3 experiments/run_fixed_layout.py --shape-pair --build-dir build-shape --strict-dir strict-shape \
  --previous "$prev" --output "$out" --run
python3 experiments/check_fixed_shape.py "$out" --previous "$prev"
python3 experiments/profile_fast_faces.py "$out" --build-dir build-shape
python3 experiments/check_fixed_profiles.py "$out"
python3 experiments/summarize_fixed_shape.py "$out"
python3 experiments/analyze_shape_warps.py "$out"
```

33×31 尾块检查和启动 API 统计沿用上面的命令。详见[补测结果](OPT-07-Block-Shape.md#fixed-16x16-k2)。

### 复现 A08/A09 五组显存布局

沿用上面的常规 Release 编译参数，将构建目录改为 `build-global` 并设置 `-DFP_FIXED_SET=global`。环境变量 `FP_WENO3_FIXED_GLOBAL` 接受 `aos`、`soa`、`aosoa32`、`aosoa8`、`aosoa16`。精简构建仅为上轮的三个算术与共享布局组合生成这五种路径，另保留四个 AoS 对照模板。非 AoS 支持 V2/256 MAX 或 V5/512 MAX。CFL 与布局不兼容时直接拒绝执行。

```bash
set -e
prev=results/stepwise/a100-A07-zAEuZcE4/compact/layout
out=results/stepwise/example-a08
python3 experiments/run_fixed_layout.py --global-layout --build-dir build-global --previous "$prev" --output "$out" --run
python3 experiments/check_fixed_global.py "$out" --previous "$prev"
python3 experiments/profile_fast_faces.py "$out" --build-dir build-global
python3 experiments/check_fixed_profiles.py "$out"
python3 experiments/summarize_fixed_global.py "$out"
```

使用历史归档的 A07 可执行文件运行 33×31 短程回归时，运行 `python3 experiments/test_fixed_global.py --previous "$prev" --round "$out" --old "$archive" --new build-global/final_project`。其中 `archive` 指向原 A07 二进制文件，脚本核对两份二进制文件的 SHA-256。

### 复现 A07 的四组共享布局

布局开关 `SHARED_STATE_LAYOUT` 和 `SHARED_FLUX_LAYOUT` 接受 `aos`、`soa` 或 `toggle`。环境变量 `FP_WENO3_FIXED_LAYOUT` 将二者编码为 0–3，低位控制状态，高位控制通量。A07 的精简构建提供 22、26、54、58 四种算术掩码的全部共享布局，以及 0、2、8、10 的原布局。CMake 默认 `arithmetic` 只构建 A01–A06 的 20 个 AoS 版本。`all` 编译 80 个算术和共享布局组合，显存仍为 AoS。不同构建不可混在同一组计时中。

```bash
set -e
cmake -S . -B build-layout -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_CUDA=ON -DFP_ENABLE_OPENMP=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DFP_STRICT_FP=OFF -DFP_FIXED_SET=layout
cmake --build build-layout --target final_project gpu_info --parallel 6
prev=results/stepwise/a100-fixed-SEgxeO7R/lifetime
out=results/stepwise/example-a07
python3 experiments/run_fixed_layout.py --build-dir build-layout --previous "$prev" --output "$out" --run
python3 experiments/check_fixed_layout.py "$out" --previous "$prev"
python3 experiments/profile_fast_faces.py "$out" --build-dir build-layout
python3 experiments/check_fixed_profiles.py "$out"
# 仅在保留 NSYS SQLite 导出的环境下运行
python3 experiments/inspect_layout_launch.py "$out"
```

### 从头复现 A01–A06 补测

在 CUDA 12.4、A100 上运行。两批计时全部结束后才运行 Nsight。每次复现要使用空闲的输出路径。原始 OPT-01 终态哈希来自仓库中的校验文件。

```bash
set -e
for dir in build strict; do
  fp=OFF
  if [ "$dir" = strict ]; then fp=ON; fi
  cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_CUDA=ON -DFP_ENABLE_OPENMP=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DFP_STRICT_FP="$fp" -DFP_FIXED_SET=arithmetic
  cmake --build "$dir" --target final_project gpu_info --parallel 6
done
ref=results/opt01_a100/atomic_ext/check/correctness.csv
python3 experiments/run_fixed_round.py --output fixed
python3 experiments/run_fixed_round.py --previous fixed --output lifetime
python3 experiments/check_fixed_round.py fixed --reference "$ref"
python3 experiments/check_fixed_round.py lifetime --previous fixed --reference "$ref"
for dir in fixed lifetime; do
  if [ -s "$dir/summary.csv" ]; then
    python3 experiments/profile_fast_faces.py "$dir" --build-dir build
    python3 experiments/check_fixed_profiles.py "$dir"
  fi
done
```

如果某档 HLLC 结果与历史所选相同，第二批直接复用第一批已有的同一对 A06 数据。若全部相同，第二批仅生成计划和最终配置。严格浮点构建只做 W0/W1 校验，所有计时和性能采集都使用常规 Release。

## 早期专用路径四组复测（仅供复现）

首次复测得到固定 16×16 专用核的入选配置（本地归档）开始。保持 `FP_WENO3_TILE=faces`、`FP_WENO3_LAUNCH=stream`、`FP_WENO_FUSE_RK=0`，清除之前导出的 `FP_OPT_*`。在 `FP_WENO3_FAST_ARITH` 中选择 `base`、`weno`、`rho` 或 `both`。不设置该变量时不改变原有分派。启用通用核或其事件记录会与此显式开关冲突。下方旧版逐项脚本供复现历史实验，勿将专用核胜者直接送入通用引擎。

以下命令在 A100 上构建，脚本自动选择三档 CFL。可用 `--archive /path/to/original/final_project` 给第一条 Python 命令加上原始 OPT-01 扩展版二进制对照。该文件需与归档哈希一致。省略时仅测当前构建的四个专用版本。

```bash
cmake -S . -B build-fast -DCMAKE_BUILD_TYPE=Release -DFP_ENABLE_CUDA=ON -DFP_ENABLE_OPENMP=ON -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build-fast --target final_project gpu_info --parallel 6
out=results/stepwise/fast-retest
python3 experiments/run_fast_faces.py --build-dir build-fast --output "$out"
python3 experiments/profile_fast_faces.py "$out" --build-dir build-fast
python3 experiments/check_fast_faces.py "$out" --profiles
```

每组预热 5 次，交错测量 10 次取算术平均。每档同时测量原算术和候选配置。NSYS 与 NCU 在正式计时后单独采集。[本次结果与读数说明](OPT-03-WENO-Arithmetic.md#fast-faces)。

## 通用路径的历史逐项消融（CUDA）

按下节构建 Release 和严格浮点两个版本。每轮聚焦一个模块，同一模块可做多开关组合实验。判断一个开关的效果时，固定其他开关并在同一批内比较。首轮基于 [OPT-01 的 A100 原始汇总](../../results/opt01_a100/atomic_ext/comparison.csv)，按完整求解器耗时中位数分别选择 CFL。表中旧时间仅用于确定起点。

| 网格 | CFL | 线程数 / 块数 | 历史中位数（ms） |
|---|---|---:|---:|
| 256×256 | V2 shuffle_atomic + MAX | 256 / 256（自动） | 11.5843 |
| 600×600 | V2 shuffle_atomic + MAX | 256 / 1407（自动） | 62.8169 |
| 1024×1024 | V5 stride_atomic + MAX | 512 / 216 | 265.4215 |

两组都启用实验分派框架，保留 faces、16×16、AoS、stream 和分离 RK。首轮只改变 A01，即同一界面左右重构能否复用中间量。固定周期高斯平流、FP64、CFL 0.4、终止时间 0.0125。B1 仅参与数值校验，严格构建和正式构建按原协议检查轨迹和终态。从 HLLC 复测起，每个网格的每个版本各预热 5 次，再交错测量 10 次，每轮随机调整先后顺序。正式样本全部纳入算术平均，保留标准差、极值和中位数用于观察波动。早期 2 次预热、5 次计时的中位数实验单独归档。

```bash
# 预览，不运行 GPU
python3 experiments/run_stepwise.py --historical-generic
# 单独启动首轮
python3 experiments/run_stepwise.py --historical-generic --run --output results/stepwise/01
# WENO 四组同批对照。复现历史 A02 需保留 A01 相同的两套二进制文件
python3 experiments/run_weno_group.py --previous results/stepwise/01 \
  --output results/stepwise/02 --run
```

每个网格目录保留 `samples.csv`、`summary.csv`、`correctness.csv` 和 `report.md`。加速比为当轮 Current 平均耗时除以 Trial 平均耗时。三组均通过后，`winners.json` 保存各自耗时更短的配置，完全相等时沿用 Current。差异落在波动范围内时可另开输出目录复测，再选用哪一轮作为 `--previous`。下一轮继承每个网格所选的完整配置。未完成的轮次不生成胜者文件。

### HLLC 组合实验与后续 WENO 设置

三档网格统一使用 W2，固定 `FP_OPT_WENO_FACE_REUSE=0` 和 `FP_OPT_WENO_RECIPROCAL=1`。保留历史 A02 的原始排名。256² 曾由 W3 胜出，后续也按指定配置使用 W2。HLLC 脚本从 A02 的 `round.json` 读取各档 W2，按原样继承 CFL。若只复测 HLLC，可直接使用仓库中已归档的 A02 文件夹。请先用当前源码构建支持新增特化的两个版本。

```bash
python3 experiments/run_hllc_group.py --previous results/stepwise/a100-A02-DsQQ3KTi/A02 \
  --output results/stepwise/HLLC-mean10 --run
python3 experiments/profile_weno_group.py results/stepwise/HLLC-mean10
python3 experiments/check_hllc_group.py results/stepwise/HLLC-mean10 --profiles
```

省略 `--run` 可预览 H0–H7。基线 H0 为 W2 加原始 HLLC。将 H 后的数字按位拆开，最低位控制原始变量复用，第二位控制密度倒数，第三位控制延迟计算物理通量。方向模板保持关闭。完整求解器和 CUDA Event 分开采集，每种组合在每个批次各预热 5 次、计时 10 次。组目录的 `group_summary.csv` 汇集完整求解器、时间步及空间项的算术平均时间。各网格子目录的 `samples.csv` 和 `event_samples.csv` 保存两批原始数据，`winners.json` 依完整求解器平均耗时选取下一轮配置。需要复测时使用新目录。

本次 A100 [复测结果](OPT-04-HLLC-Arithmetic.md)已写入当时的通用路径配置（本地归档）。A06 实验将 `--previous` 指向 `results/stepwise/a100-HLLC-mean10-QuhoBw4K/HLLC`，以继承 256² 的 H3 和 600²、1024² 的 H2。NSYS 和 NCU 各配置各采一次用于诊断，单独运行，不参与 10 次均值。

[A06 实测](OPT-05-Register-Pressure.md)三档均保留关闭。下一轮使用 `--previous results/stepwise/a100-A06-vNom5p6u/A06` 读取已验证的继承配置（本地归档）。此流程给出当前组合下的增量收益，可能受优化次序影响。若后续特性依赖其他配置，例如现有设备端步进、全局布局转换和 CFL 融合要求 V5 CAS，应为两组另建相同的兼容起点，注明依赖，单独评估。脚本不会自动替换已选的 CFL。

## 环境、编译和旧基线

```bash
# RTX 2050 使用 86，A100 改为 80
export ARCH=86
export CUDA_VISIBLE_DEVICES=0
cmake -S . -B build-engineering -DCMAKE_BUILD_TYPE=Release \
  -DFP_ENABLE_CUDA=ON -DFP_ENABLE_OPENMP=ON -DFP_PROFILE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH"
cmake --build build-engineering -j2 > build-engineering/build.log 2>&1
build-engineering/gpu_info
cmake -S . -B build-eng-strict -DCMAKE_BUILD_TYPE=Release \
  -DFP_ENABLE_CUDA=ON -DFP_ENABLE_OPENMP=ON -DFP_PROFILE_CUDA=ON \
  -DFP_STRICT_FP=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH"
cmake --build build-eng-strict -j2 > build-eng-strict/build.log 2>&1
python3 experiments/test_engineering.py
bash experiments/build_legacy.sh build-eng-b0-strict "$ARCH" strict
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite single --ids B0 B1 \
  --legacy-exe build-eng-b0-strict/final_project --sizes 33x31 --check-only
```

- B0 在独立目录使用归档的 OPT-01 之前源码构建，逐线程 CAS、无共享分块、未融合、baseline 同步。重建需要 `results/engineering/baseline/before.tar.gz` 和 `results/opt01/original/`。B0 没有轨迹或原始状态接口，验证其终态全精度 CSV 字节和步数。旧版不支持注入常量场，组合请求会记录到 `skipped.csv`。
- B1 为当前原路径，`faces`、16×16、AoS、RK 不融合、stream、V5 `stride_atomic`、CAS、256 线程、`min(ceil(N/256), 4×SM)` 块。它是所有现代配置的数值参照。
- E0 在相同参数下启用实验分派框架，单独观察框架开销。其他优化通常以 E0 或其兼容后代为直接计时对照。`speedup` 计算父配置平均耗时除以当前平均耗时，`speedup_vs_B1` 统一以 B1 为分子。B0 行同样以 B1 为分子。
- 实验脚本清除外部 `FP_*` 后再注入独立环境。用 `--plan-only` 检查实际环境，直接调用二进制时可用 `FP_OPT_PRINT=1` 打印有效配置及资源。更换 GPU 后重新构建目标架构、复测父配置，不跨 GPU 计算加速比。

上述 B0 和 B1 都关闭 FMA 收缩。默认收缩下 33×31 的旧版 CSV 字节比对未通过（本地归档），保留失败记录。旧版逐字节检查不能直接套用针对现代路径的逐步对照模式。

## 两种浮点对照

下文命令默认传入 `--build-dir build-eng-strict`，所有 CUDA 路径一起关闭 FMA 收缩，便于逐位排查。推荐直接在正常 Release 构建上另测一次真实耗时。开发机 33×31 周期高斯四步实验的默认构建中，E0 相对 B1 的轨迹一致，终态最大缩放差为 6.66×10⁻¹⁶，默认逐位检查判定失败。失败样本（本地归档） 保留供审计。

```bash
python3 experiments/run_ablation.py --build-dir build-engineering \
  --fma-control-dir build-eng-strict --suite single --ids A01 F2 T1 \
  --sizes 33x31 --check-only
python3 experiments/run_ablation.py --build-dir build-engineering \
  --fma-control-dir build-eng-strict --suite single --ids A01 F2 \
  --sizes 600x600 --warmup 5 --repeats 10
```

`--fma-control-dir` 先检查设备 JSON、构建类型、架构、寄存器限制、CUDA flags 等配置和 OFF/ON 配对，再在 `strict/` 对相同配置、网格、物理算例和终止时间做完整逐位验证。只有控制组全部通过，才允许正常构建的对应实验行使用 `controlled_contraction` 标签和与倒数复用相同的逐步误差预算。B1 永远自检逐位。旧版 B0 与主动改变舍入顺序的两个倒数开关沿用独立验收规则。`fma_control.json` 保存配对设置和逐位验证证据，`strict/environment.json` 与主目录分别保存二进制 SHA-256。两个构建请从同一份源码生成。不要将两次构建之间的耗时比作为算法加速。若另指定寄存器构建，需要按相同顺序传入 `--fma-reg-control-dir`。出现 `FAILED.json` 的批次不可用于排名。

## 校验与单项测量

```bash
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite quick --plan-only
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite quick --check-only
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite single --ids A01 --sizes 33x31 \
  --cases gaussian_advection_2d quadrant_riemann_2d shock_bubble_2d constant --check-only
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite single --ids A01 A03 F2 --full-check
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite convergence --sizes 32x32 64x64 128x128
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite single --ids F2 --sizes 600x600 \
  --warmup 5 --repeats 10 --seed 1701 --events
```

`--full-check` 覆盖 1×1、7×3、33×31、256²、600²、1024² 和上述四种场。`--suite quick` 默认前三种尺寸和周期高斯算例。默认高斯、常量场采用周期边界，CFL 0.4，终止时间 0.0125。四象限和激波气泡采用流出边界，CFL 0.2，终止时间 0.0005。`--final-time` 可统一指定正终止时间。若验证失败则保留错误、相应日志和可用的失败状态，退出码非零，该组不会进入计时。不同 GPU 驱动和编译器优化可能改变舍入结果，需定位差异来源后决定是否参与后续实验。

### 内置实验编号

| 组别 | 编号含义 |
|---|---|
| 算术 | A01 面复用，A02 WENO 倒数，A03 原始量复用，A04 HLLC 倒数，A05 惰性分支，A05dir 方向特化 |
| 生命周期与布局 | A06 缩短生命周期，A07s 共享状态 SoA，A07f 共享通量 SoA，A07 两表 SoA，A08 在 A07 上加全局 SoA，A09 在 A07 上加 AoSoA32 |
| 线程映射 | A10 为 32×8，其他为 Shape8x8、Shape16x8、Shape32x4、Shape8x32、Shape32x16。Output2 和 Output4 保持逻辑 16×16 区域 |
| 通信和 Halo | A11 状态补一列，A11f 通量补一列，A12 内部块直读，A12c 跳过四角，A12v 向量读取。F1 单表，F2 在 A10 上做混合交换，F3 在 F2 上加入中心重构交换 |
| 融合与时间推进 | RK 原有融合，RKgraph 原有 RK Graph，EF 实验融合，A13 在 EF 上做深度融合，IP 分离原地，FIP 融合原地。T1 设备 dt，T2 设备批提交，Full 整步图，Batch 批图，T3 条件图 |
| 跨阶段 | CF1 融合 CAS，CF2 融合两阶段。TB1、TB2 为两级和三级时间分块 |

单因素按依赖自动补测父配置。`--suite single` 默认遍历候选，T3 需要支持 Conditional WHILE 的工具链和设备，仅显式选择时执行。非法配置或超限的实际求解器会报错并中止。可通过 `--ids` 选择兼容子集。

## 单因素、累积、移除和交互

```bash
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite single --sizes 256x256 600x600 1024x1024
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite cumulative --sizes 600x600
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite loo --sizes 600x600
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite interaction --sizes 600x600
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite single --ids T3 --sizes 33x31 --check-only
```

`cumulative` 从 E0 依次加入面复用、原始量复用、内部块直读、共享 SoA、32×8、F2、融合、原地、设备 dt、CF1 和整步图。F2 内部已顺序消费通量，所以独立的 A06 不进入这条链。`loo` 以 L00 为兼容示例，在每一行移除一个开关。两套示例只定义测试设计，用户可按独立验证结果重新指定组合。

`interaction` 包含复用及 RK 融合与生命周期、全局与共享布局、补列与布局、两个块形状与 F1、32×8 与 F2、深度融合与 CF1、设备更新与 Graph、时间分块与算术复用等组合。F2 受整 warp 行约束，仅比较同为 32×8 的 A10 与 F2。原始 RK Graph 和整步 Graph 覆盖范围不同，不能用它们的差值单独归因于 dt。要评估两因素交互，用同一工作量的四组算术平均值计算 `(t11 - t10) - (t01 - t00)`，并同时检查原始波动范围。

### 寄存器上限与独立编译

```bash
cmake -S . -B build-reg80 -DCMAKE_BUILD_TYPE=Release \
  -DFP_ENABLE_CUDA=ON -DFP_ENABLE_OPENMP=ON -DFP_PROFILE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DFP_STRICT_FP=ON -DFP_MAX_REGISTERS=80
cmake --build build-reg80 --target final_project -j2 > build-reg80/build.log 2>&1
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite interaction --reg-build-dir build-reg80 --sizes 600x600
```

可重复传入 `--reg-build-dir`。Reg0_E0、Reg0_A01、Reg0_A03、Reg0_EF 均以相同算法的主程序构建为对照。替换编译参数可分别测试 48、64、80、96、128、`FP_LAUNCH_BOUNDS=ON`、`FP_NOINLINE=ON`。各版本使用新建目录，相同架构与其他构建设置，保留对应 ptxas 日志。

### 自定义组合和反向移除

```bash
cat > my-plan.json <<'JSON'
[
  {"id":"Combo","parent":"E0","env":{"FP_OPT_WENO_FACE_REUSE":"1","FP_OPT_HLLC_PRIMITIVE_REUSE":"1"}},
  {"id":"NoFace","parent":"Combo","env":{"FP_OPT_WENO_FACE_REUSE":null}},
  {"id":"NoPrimitive","parent":"Combo","env":{"FP_OPT_HLLC_PRIMITIVE_REUSE":null}}
]
JSON
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite custom --plan my-plan.json --sizes 600x600
```

父配置需先出现。每项继承父环境，`null` 删除对应键。使用 `"build":"reg0"` 时要同时提供首个 `--reg-build-dir`。自定义配置仍经过求解器的依赖检查。改变 CFL、全局布局或线程形状后，需重新确认比较的物理任务相同。

## 验收口径与产物

- `correctness.csv` 记录相对 B1 的最终四个守恒量、两速度、未截断压力的平均绝对误差、均方根误差和最大绝对误差。初值通过同一网格 B1 的零终止时间导出。单位方形上用 `math.fsum` 计算质量、两动量和能量积分及其变化。周期算例允许每步 `128 ε max(1, |初始积分|)` 的累积舍入预算，流出边界有净通量，只记录变化。常量场要求精确保持输入。
- 严格路径要求终态字节及逐步 Mx、My、dt、物理时间一致。每行必须有限且为正，显式检查时间累加、步号、最终截断和步数。精度 ε 取 FP64 机器精度。仅显式开启任一倒数复用时允许 `max(|x-x_ref| / max(1,|x_ref|)) ≤ 512 ε × 步数`，同时覆盖轨迹与全部变量。这是为短程比较预先设置的逐步舍入预算，不为间断放大或长时混沌误差背书。
- `convergence` 读取原求解器打印的高斯密度 L1 解析误差，按相邻网格长宽比计算阶数，要求误差严格下降且观测阶与 B1 相差至多 0.05，保留 `convergence.csv`。原日志打印精度限制阶数的有效数字。倒数路径需联合物理场和收敛检查后再采用。
- `environment.json` 保存 CUDA 设备、可见卡、构建路径及 SHA-256，`config.json` 保存参数、优化环境和父配置。`samples.csv` 含负编号预热和各轮随机交错顺序。`summary.csv` 只用正式样本，`solver_time_ms` 和 `mean_ms` 为算术平均，`median_ms` 为中位数，另含样本标准差、极值、线性插值 P05/P95 和两套加速比。`report.md`、`solver.svg` 供浏览。
- `kernel_stats.csv` 记录实验空间 kernel 的 CUDA 函数属性及可选的独立 Event 运行。最大驻留块数来自占用率 API，不能代替达到的占用率。`--events` 仅用于支持逐步事件的实验 stream 路径。事件的 solver、step 和局部区间彼此嵌套，不能直接求和。旧版、图、批提交以及未采到的计数器标记 `N/A`。正式求解时间使用 `CUDA_SOLVER_TIME`，排除 Event、Nsight 重放和诊断输出。
- `--check-only` 仍保存六份基础文件，未计时的 CSV 仅有表头。`logs/` 保留诊断轨迹及每次调用日志，成功的二进制状态按哈希校验后释放，避免磁盘随网格数增长。

若指定 `--events`，各配置另做独立的预热与正式采集。每次先求分组时长总和，`summary.csv` 保存正式轮次的算术平均。分离版本分别记录 `spatial_time_ms` 和 `rk_time_ms`，融合版本只记录 `fused_time_ms`。后者在 CF1/2 中包含产生下轮波速的成本，此时 `cfl_time_ms` 留空为 `N/A`。嵌套区间 `event_step_ms`、`event_solver_ms` 不参与排名。对照组或设备未提供的指标保持 `N/A`。

## 自动调优

```bash
python3 experiments/run_autotune.py --build-dir build-eng-strict --smoke --sizes 7x3 --warmup 0 --repeats 1
python3 experiments/run_autotune.py --build-dir build-eng-strict --sizes 600x600 --cases gaussian_advection_2d --warmup 5 --repeats 10
python3 experiments/run_autotune.py --build-dir build-eng-strict --sizes 1024x1024 --cases quadrant_riemann_2d --reg-build-dir build-reg80
```

候选生成、二次确认和硬件筛查见 [OPT-15](OPT-15-Autotuning.md)。

## CUDA Event 微基准与正式求解器计时

下列命令从项目根目录运行。输出目录必须尚不存在。`--grid` 只接收一个尺寸，`--case` 只接收一个物理问题。算术微基准取该尺寸的单元数，空间及 RK 微基准使用实际二维网格。

```bash
python3 experiments/run_microbench.py --build-dir build-engineering \
  --grid 600x600 --case gaussian_advection_2d --final-time 0.0125 \
  --mode all --mask 0 --warmup 5 --repeats 10 --output results/micro-base
python3 experiments/run_microbench.py --build-dir build-engineering \
  --grid 600x600 --mode arithmetic --mask 1 --warmup 5 --repeats 10 \
  --output results/micro-face
python3 experiments/run_microbench.py --build-dir build-engineering \
  --grid 600x600 --mode all --cell --mask 0 --warmup 5 --repeats 10 \
  --output results/micro-cell
```

- `--mode arithmetic` 单测 WENO 和 HLLC，校验和见 `arithmetic.csv`。`--mode split`、`fused`、`deep` 只跑选定空间与 RK 路径，`all` 覆盖这四种模式。掩码按位相加，1、2、4、8、16、32 依次代表面复用、WENO 倒数、原始量复用、HLLC 倒数、惰性分支、方向特化。算术独立目标可用 0–63，完整空间核只支持已实例化的掩码。`--cell` 使用 32×8 的中心重构和交换，仅配合 0。
- `samples.csv` 保留每次正式调用与各步记录。`cfl` 包含必要的清零和规约，`rhs1` 至 `rhs3` 与 `rk1` 至 `rk3` 分列，融合时记录 `fused1` 至 `fused3`。`summary.csv` 对同名记录直接汇总，逐步指标的样本数量是正式轮数乘实际步数。
- `solver` 是流内 CUDA Event 区间，从初始场上传前到最终场回传完成，排除设备缓冲分配和释放。该区间可能包含主机等待、提交间隙与诊断同步。`solver_host_ms` 来自独立新进程的无 Event、无结果输出运行，采用 `CUDA_SOLVER_TIME`，包含求解器内的缓冲分配和释放。正式排名使用前文通过校验的 `run_ablation.py` 无插桩样本，不从嵌套 Event 累加总时间。

## Nsight Systems 与 Nsight Compute

`profile_engineering.sh` 的位置参数依次为工具、构建目录、新结果目录。前两组展示 stream 与整步图的差别。单独命令前的变量仅影响该次运行。建议在没有遗留 `FP_*` 开关的 shell 运行。

```bash
NX=600 NY=600 STOP=0.0125 \
  bash experiments/profile_engineering.sh nsys build-engineering results/nsys-stream
NX=600 NY=600 STOP=0.0125 FP_WENO_FUSE_RK=1 FP_OPT_RK_INPLACE_FINAL=1 \
  FP_OPT_TIMESTEP=device_graph FP_OPT_GRAPH=full_step \
  bash experiments/profile_engineering.sh nsys build-engineering results/nsys-full
NX=600 NY=600 STOP=0.0125 FP_OPT_ENGINE=0 FP_WENO3_LAUNCH=graph \
  bash experiments/profile_engineering.sh nsys build-engineering results/nsys-rk
NX=600 NY=600 STOP=0.001 KERNEL='regex:spatial' SKIP=0 \
  bash experiments/profile_engineering.sh ncu build-engineering results/ncu-spatial
NX=600 NY=600 STOP=0.001 KERNEL='regex:spatial' SKIP=0 \
  FP_OPT_BLOCK_SHAPE=32x8 FP_OPT_FLUX_REUSE=warp_hybrid \
  bash experiments/profile_engineering.sh ncu build-engineering results/ncu-hybrid
```

`trace.nsys-rep` 可在 Nsight Systems 打开。`trace.sqlite` 和 `nsys.json` 保留 kernel、传输、清零及运行时 API 统计。检查图启动、参数更新及同步调用时，API 时间不等同于设备执行时间。活动间隙按 kernel、memcpy、memset 的区间并集计算。设备记录不可用时不推算 GPU 空闲。

NCU 先查询本机指标和分区，录制跳过 `SKIP` 次匹配后的首个目标 kernel。查看 `kernel.ncu-rep`、`raw.csv`、`sections.csv` 和 `roofline.json`。匹配失败、权限不足或无有效报告会返回非零退出码，先查 `solver.log`。有可信的普通 FP64 峰值和 DRAM 带宽时，可设置 `FP64_GFLOPS`、`DRAM_GBS` 后重新执行 `python3 experiments/analyze_engineering.py roofline results/ncu-spatial`。缺失的硬件指标和上限保留 `N/A`。分析器重放样本不参加求解器排名。

## Compute Sanitizer、SASS、PTX 和寄存器扫描

```bash
NX=33 NY=31 STOP=0.0125 FP_OPT_BLOCK_SHAPE=32x8 FP_OPT_FLUX_REUSE=warp_hybrid \
  bash experiments/profile_engineering.sh sanitizer build-eng-strict results/san-warp
NX=33 NY=31 STOP=0.0125 FP_WENO_FUSE_RK=1 FP_OPT_RK_INPLACE_FINAL=1 \
  FP_OPT_TIMESTEP=device_graph FP_OPT_GRAPH=batched FP_OPT_GRAPH_BATCH_STEPS=4 \
  bash experiments/profile_engineering.sh sanitizer build-eng-strict results/san-batch
NX=33 NY=31 STOP=0.0125 FP_WENO_FUSE_RK=1 FP_OPT_TEMPORAL=2 \
  bash experiments/profile_engineering.sh sanitizer build-eng-strict results/san-temporal
bash experiments/profile_engineering.sh sass build-engineering results/sass-main
bash experiments/profile_engineering.sh ptx build-engineering results/ptx-main
CAPS='default 96 bounds noinline' \
  bash experiments/profile_engineering.sh registers build-eng-strict results/register-sweep
python3 experiments/run_ablation.py --build-dir build-eng-strict --suite interaction \
  --reg-build-dir results/register-sweep/build-96 --sizes 33x31 --check-only
```

Sanitizer 每个配置依次执行 memcheck、racecheck、synccheck、initcheck，须逐个确认日志有有效零错误或零危险摘要。`sass` 读取实际可执行文件并保留静态资源、反汇编及指令计数。`ptx` 按当前可见卡的计算能力重新编译 `opt_dispatch.cu`，沿用 strict、内联和启动约束选项。编译器的最终调度、spill 和寄存器分配须检查 ptxas 日志与 SASS。`registers` 使用独立目录逐档构建，默认涵盖 default、48、64、80、96、128、bounds、noinline。该命令只构建候选，性能与数值需另行测量。
