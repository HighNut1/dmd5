# README: Annealing Margin History Audit

## 用途

本目录用于只读审计旧 `bio/annealing` 方向，整理过去做过的 annealing / margin-aware binarization / inter-margin / stage-margin-decorr 尝试，并把它们映射到当前 BQ-CT 评价框架。

## 输入

- `/root/autodl-tmp/cui/bio/annealing`
- `/root/autodl-tmp/cui/bio/results`
- `/root/autodl-tmp/cui/bio/checkpoints`
- `/root/autodl-tmp/cui/bio/Binary-Quality-Evaluation/baseline_vs_best_bqct/results`
- `/root/autodl-tmp/cui/bio/Binary-Quality-Evaluation/bqct_extended_audit/results`

## 输出

- `results/annealing_file_inventory.csv`
- `results/annealing_loss_inventory.csv`
- `results/annealing_experiment_inventory.csv`
- `results/annealing_result_summary.csv`
- `results/annealing_to_bqct_mapping.csv`
- `results/reusable_components.csv`
- `results/annealing_history_decision_report.json`
- `reports/annealing_margin_history_audit_report.md`

## 运行

```bash
cd /root/autodl-tmp/cui/bio/Binary-Quality-Evaluation/annealing_margin_history_audit
PYTHONDONTWRITEBYTECODE=1 python run_annealing_margin_history_audit.py
```

## 解读方式

- `annealing_file_inventory.csv` 看旧源码有哪些训练/评估/写结果脚本。
- `annealing_loss_inventory.csv` 看旧 loss 到底作用在 `hash_code` 还是 `z_prebinary`。
- `annealing_result_summary.csv` 看旧实验是否只有 loss/near_zero，还是已经有 raw/CTM EER。
- `annealing_to_bqct_mapping.csv` 看旧目标和当前 BQ-CT 指标之间的对应关系。
- `reusable_components.csv` 看哪些组件值得升级复用，哪些只能重写。
