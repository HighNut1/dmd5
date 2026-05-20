# Pareto-Analysis V1

本目录用于 `Pareto-Analysis V1`，目标是把已有模板保护实验结果统一整理到多目标 Pareto frontier 分析框架中。

本阶段不训练模型。
本阶段不修改任何旧实验目录。
本阶段只做结果整理、Pareto 计算、画图和报告生成。

## 输入资源

只读输入主要来自：

- `CTM-chaotic/Final-D4-Freeze`
- `CTM-chaotic/Paper-Writing/tables_for_paper`
- `Chaos-Binarization-Improve/Stage1-Threshold-Ranking`
- `Chaos-Binarization-Improve/Stage2-BinaryHead`
- `Chaos-Binarization-Improve/Stage2-Refine`
- `RawBinary-Backbone-TailImprove/stageA`
- `RawBinary-Backbone-TailImprove/stageB_freezebn_v3`
- `RawBinary-Backbone-TailImprove/stageB_refine_tail`

如果某些旧路径不存在，流程会记录 `missing_sources` 并自动回退到 manual 表，不会中断整个流程。

## 输出文件

主要输出包括：

- `results/manual_key_results.csv`
- `results/pareto_master_table.csv`
- `results/pareto_master_table.json`
- 各 Pareto 子表 CSV
- `results/pareto_family_summary.csv`
- `results/dominated_points_report.csv`
- `results/pareto_decision_report.json`
- `plots/*.png`
- `reports/pareto_report.md`

## 运行方式

```bash
cd /root/autodl-tmp/cui/bio/Pareto-Analysis
PYTHONDONTWRITEBYTECODE=1 python run_pareto_analysis.py
```

## 如何追加新实验点

可以先把新点加入 `results/manual_key_results.csv`，或者后续补一个 `append_results.csv` 并在 `collect_results.py` 中并入主表。重新运行后，新的点会自动参与 guardrail 检查、Pareto 计算和画图。

## Pareto-Analysis V1.1

V1.1 在 V1 基础上整合 `Unknown-Key-Risk-Audit` 的 fixed-threshold FAR、bootstrap CI 和风险状态，不训练模型、不重跑旧实验，只在本目录内生成新的 `v1_1` 输出。

- 如何运行：

```bash
cd /root/autodl-tmp/cui/bio/Pareto-Analysis
PYTHONDONTWRITEBYTECODE=1 python run_pareto_v1_1.py
```

- 输入：
Pareto V1 + Unknown-Key-Risk-Audit

- 输出：
`v1_1` 后缀的 csv/png/md/json

- 如何追加 Tail-v2 新点：
将新点追加到 `pareto_master_table_v1_1` 或 `append_results_v1_1.csv`，再重跑 V1.1，让新点重新参与 safe feasible frontier 判断。


## Pareto-Analysis V1.2

V1.2 在 V1.1 基础上并入 `StageB-Refine-Tail-v2` 的 `pareto_append_v1_1.csv`，重新计算 safe feasible / deploy feasible frontier，并形成最终的 RawBinary tail-refine tradeoff 结论。

- 如何运行：

```bash
cd /root/autodl-tmp/cui/bio/Pareto-Analysis
PYTHONDONTWRITEBYTECODE=1 python run_pareto_v1_2.py
```

- 输入：
Pareto V1.1 + StageB-Refine-Tail-v2 pareto_append

- 输出：
`v1_2` 后缀的 csv/png/md/json

- V1.2 的结论：
Tail-v2 未产生 deploy candidate，RawBinary tail refine 线应停止。
