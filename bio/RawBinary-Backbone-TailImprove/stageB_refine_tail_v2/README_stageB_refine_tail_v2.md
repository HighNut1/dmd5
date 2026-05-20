# StageB-Refine-Tail-v2

本目录用于在 `FreezeBN` 与 `Rank+Imp` 两个已知 RawBinary tradeoff 点之间，做小范围 checkpoint interpolation 和极弱 tail 微调，尝试寻找新的 deploy-feasible 候选。

## 输入

- Pareto V1.1 主表与决策报告
- `stageB_loader_align` 对齐后的 baseline checkpoint 信息
- `stageB_freezebn_v3` 的 `FreezeBN` 候选与 checkpoints
- `stageB_refine_tail` 的 `Rank+Imp` 候选与 checkpoints
- StageA baseline 汇总
- baseline train/test embeddings
- Final-D4-Freeze 评估资源
- FVC2004 训练数据

## 输出

- `results/input_resource_audit.json`
- `results/interpolation_summary.csv`
- `results/microtrain_summary.csv`
- `results/full1024_eval.csv`
- `results/allpairs_tail_eval.csv`
- `results/frozen_ctm_eval.csv`
- `results/recomputed_ctm_eval.csv`
- `results/unknown_revocation_eval.csv`
- `results/bit_drift_eval.csv`
- `results/d4_selected_bit_drift.csv`
- `results/stageB_refine_tail_v2_summary.csv`
- `results/stageB_refine_tail_v2_summary.json`
- `results/pareto_append_v1_1.csv`
- `results/best_tail_v2_candidate.json`
- `results/stageB_refine_tail_v2_decision_report.json`
- `reports/stageB_refine_tail_v2_report.md`

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageB_refine_tail_v2
PYTHONDONTWRITEBYTECODE=1 python run_stageB_refine_tail_v2.py
```

## 如何解读结果

- 先看 `input_resource_audit.json`，确认 A/B checkpoint 是否正确定位。
- 再看 `interpolation_summary.csv` 与 `microtrain_summary.csv`，判断新点是否进入 `deploy_candidate`、`near_deploy_candidate` 或仅是 `tradeoff_candidate`。
- `stageB_refine_tail_v2_decision_report.json` 给出最终推荐：进入更小规模 StageC、继续 Tail-v3，还是停止 tail refine。

## 如何将 `pareto_append_v1_1.csv` 合并回 Pareto V1.1

将本阶段生成的 `results/pareto_append_v1_1.csv` 与 Pareto V1.1 主表一起并入后，重新运行 `Pareto-Analysis` 的 V1.1 流程，让新点重新参与 safe feasible frontier 判断。
