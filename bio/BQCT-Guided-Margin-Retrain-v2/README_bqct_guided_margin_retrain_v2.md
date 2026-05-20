# BQCT-Guided Margin Retrain v2

本目录用于 V2 收口验证：在 V1 的弱收益基础上，用更低学习率、更早 checkpoint、更弱 margin/decorrelation 和 high-confidence preservation，检查能否恢复 raw gate/all-pairs/overlap guardrails。

## V2 和 V1 的区别

V1 证明了 margin-aware retrain 的小收益，但 gate/all-pairs 失败。V2 不扩大训练，只做弱更新和 preservation 诊断；selected-bit margin 只保留为弱诊断组。

## 输入资源

- aligned checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- baseline embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/train_embeddings.npz`, `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz`
- V1 / BQ-CT / StageA / Final-D4 资源均只读读取。

## 输出结果

主要结果在 `results/`：`v2_margin_retrain_summary.csv`、`v2_bqct_checkpoint_eval.csv`、`v2_guardrail_eval.csv`、`v2_best_candidate.json` 和 `v2_decision_report.json`。图在 `plots/`，报告在 `reports/`。

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/BQCT-Guided-Margin-Retrain-v2
PYTHONDONTWRITEBYTECODE=1 python run_bqct_guided_margin_retrain_v2.py
```

## 如何解读

先看 `results/v2_margin_retrain_summary.csv` 的 `deploy_feasible`、`bqct_role` 和 gate/allpairs/overlap，再看 `results/v2_best_candidate.json`。完整解释见 `reports/bqct_guided_margin_retrain_v2_report.md`。
