# 复核 A100 同卡对照

项目根目录下用 Python 3.10+ 即可复核计时统计，无需 GPU。以下命令将数据复制到临时目录再计算，避免覆盖发布的汇总表。

~~~bash
work=$(mktemp -d)
cp -r results/stepwise/a100-pair-KDzdFfkp/pair "$work/pair"
python3 experiments/audit_same_gpu.py "$work/pair" --samples-only
diff -w results/stepwise/a100-pair-KDzdFfkp/pair/summary.csv "$work/pair/summary.csv"
~~~

- [运行配置](stepwise/a100-pair-KDzdFfkp/pair/plan.json)给出两组参数和随机种子。逐轮样本分为 [256²](stepwise/a100-pair-KDzdFfkp/pair/256x256/samples.csv)、[600²](stepwise/a100-pair-KDzdFfkp/pair/600x600/samples.csv) 和 [1024²](stepwise/a100-pair-KDzdFfkp/pair/1024x1024/samples.csv)。
- 脚本检查配置、步数、采样次序和时间范围。每组排除 5 次预热后，用 10 次计时计算[均值、中位数和配对节时区间](stepwise/a100-pair-KDzdFfkp/pair/summary.csv)。[数值核验表](stepwise/a100-pair-KDzdFfkp/pair/checks.csv)单独记录终场与时间步的差异。
- 公开版仅附关键表格、图、复测参数和必要的基线源码。日志、编译输出、全场数据、轨迹和原始 Nsight 采集留在本地。报告内标注“本地归档”的内容可通过对应实验重新生成，部分历史实验需要先运行前序步骤。
- 用 [A100 复测脚本](../experiments/run_same_gpu.py) 做新实验时，分别校验终场和按步排列的 FP64 波速、dt 与时间的 SHA-256。新实验会生成日志，运行 [audit_same_gpu.py](../experiments/audit_same_gpu.py) 时省略 `--samples-only` 即可核查日志。
