# BQCT-Guided Margin Retrain v3

本目录用于 V3 稳定性确认：围绕 V2_B deploy margin candidate 做 dense checkpoint replication、multi-seed 稳定性、小范围 local micro-sweep、score-level audit 和 bootstrap CI。

## V3 和 V2 的区别

V2 找到了 `V2_B_m5_ultralow_lr / batch8` deploy candidate，但收益极小。V3 不新增 loss family，不做长程训练，不从 V2 checkpoint 初始化，只从 aligned checkpoint 重新开始，验证 V2_B 配方是否可复现。

## 为什么 V3 是稳定性确认

V3 的核心不是追更低 EER，而是确认 batch6-12 是否存在稳定窗口、多个 seed 是否能复现 deploy 或 near-deploy、local micro-sweep 是否找到更稳定点，以及 bootstrap 是否支持 CTM EER 小幅改善。

## 输入资源

- aligned checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- baseline embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/train_embeddings.npz`, `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz`
- V2/V1/BQ-CT/StageA/Final-D4 资源均只读读取。

## 输出结果

主要结果在 `results/`：`v3_margin_retrain_summary.csv`、`v3_replication_summary.csv`、`v3_local_sweep_summary.csv`、`v3_score_level_audit.csv`、`v3_bootstrap_ci.csv`、`v3_best_candidate.json` 和 `v3_decision_report.json`。score records 在 `score_records/`，图在 `plots/`，报告在 `reports/`。

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/BQCT-Guided-Margin-Retrain-v3
PYTHONDONTWRITEBYTECODE=1 python run_bqct_guided_margin_retrain_v3.py
```

## 如何解读

先看 `results/v3_decision_report.json` 的 `stable_deploy_candidate_available`、`multi_seed_stable`、`batch_window_stable` 和 `bootstrap_improvement_stable`。再看 `results/v3_replication_summary.csv` 判断 batch window 和 seed 稳定性，看 `results/v3_local_sweep_summary.csv` 判断局部微扫是否优于 exact recipe，最后用 `reports/bqct_guided_margin_retrain_v3_report.md` 做论文叙述。
