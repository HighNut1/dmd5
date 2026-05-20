# CTM-Aware Binary Retrain v2

本目录用于运行 CTM-Aware-Binary-Retrain-v2。v2 不是扩大训练，也不是 margin retrain V4；它在 v1 已验证 CTM-aware loss 可行的基础上，把普通 pair 平均优化改成 batch 内 hard genuine、hard impostor 和 tail-aware gap 优化。

v1 的主要问题是 selected-bit quality 有轻微提升，但 weighted Hamming gap 没提升，也没有超过 V3 margin refinement。v2 因此只做短程、小步、无 memory bank、无 multi-key mask ensemble 的诊断训练，目标是看 hard/tail 信号能否真正转化到 protected-template matching。

## 输入资源

- aligned checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- baseline embeddings: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/`
- Final-D4 resources: `/root/autodl-tmp/cui/bio/CTM-chaotic/Final-D4-Freeze`
- CTM-aware v1、BQ-CT audit、V3 margin retrain、StageA baseline 结果均只读读取。

## 输出结果

- `results/input_resource_audit.json`: 输入资源审计。
- `results/ctm_mask_audit.csv`: selected bits / weights 来源与统计。
- `results/hard_pair_stats.csv`: 每个 batch 的 hard genuine / hard impostor 数量和距离。
- `results/tail_gap_trace.csv`: 每个 batch 的 tail gap、p90/p10 和 loss。
- `results/ctm_aware_v2_summary.csv`: 每个 checkpoint 的 BQ-CT、guardrail、role 和候选状态。
- `results/best_ctm_aware_v2_candidate.json`: 综合选择出的 best candidate。
- `results/ctm_aware_v2_decision_report.json`: 最终决策 JSON。
- `reports/ctm_aware_binary_retrain_v2_report.md`: 中文阶段报告。

## 运行

```bash
cd /root/autodl-tmp/cui/bio/CTM-Aware-Binary-Retrain/v2
PYTHONDONTWRITEBYTECODE=1 python run_ctm_aware_binary_retrain_v2.py
```

## 解读

先看 `input_resource_audit.json` 和 `ctm_mask_audit.csv`，确认 R0/Z0、selected bits 和 weights 是否可靠。`hard_pair_stats.csv` 判断 hard pair mining 是否真的生效，`tail_gap_trace.csv` 判断 genuine tail 和 impostor tail 是否被拉开。最终以 `ctm_aware_v2_summary.csv`、`best_ctm_aware_v2_candidate.json`、`guardrail_eval.csv` 和报告第 6-11 节判断 weighted Hamming gap、selected-bit quality、frozen CTM EER、preservation 必要性，以及是否值得进入 CTM-Aware-v3。
