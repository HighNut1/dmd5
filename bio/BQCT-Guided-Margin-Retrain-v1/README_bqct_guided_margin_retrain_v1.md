# BQCT-Guided Margin Retrain v1

本目录用于运行一个小规模、保守的 BQ-CT-guided margin-aware binarization retrain。它不是旧 annealing 的简单重跑：初始化来自当前 aligned checkpoint，margin loss 直接作用在 `z_prebinary`，每个 checkpoint 都用 BQ-CT guardrails 评估。

## 输入资源

- aligned checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- baseline train/test embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/train_embeddings.npz`, `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz`
- BQ-CT / StageA / Final-D4 / Pareto 资源均只读读取。

## 输出结果

主要结果在 `results/`，包括 `bqct_margin_retrain_summary.csv`、`bqct_checkpoint_eval.csv`、`guardrail_eval.csv`、`best_margin_candidate.json` 和 `bqct_margin_retrain_decision_report.json`。图在 `plots/`，报告在 `reports/`。

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/BQCT-Guided-Margin-Retrain-v1
PYTHONDONTWRITEBYTECODE=1 python run_bqct_guided_margin_retrain_v1.py
```

## 如何解读

先看 `results/bqct_margin_retrain_summary.csv` 的 `safe_feasible`、`deploy_feasible` 和 `bqct_role`，再看 `results/best_margin_candidate.json`。完整解释见 `reports/bqct_guided_margin_retrain_v1_report.md`。
