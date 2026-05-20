# README Stage 0 Diagnostics

## 1. 目录定位

本目录是 `Chaos-Binarization-Improve` 的 Stage 0。

## 2. 本阶段范围

本阶段只诊断 raw hard-binary，不训练模型，不修改旧目录，不修改 Final D4。

## 3. 输入来源

- iter2 train embedding: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/train_embeddings.npz`
- iter2 test embedding primary: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz`
- iter2 test embedding fallback: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz`
- Final D4 frozen files:
  - `/root/autodl-tmp/cui/bio/CTM-chaotic/Final-D4-Freeze/final_d4_results.json`
  - `/root/autodl-tmp/cui/bio/CTM-chaotic/Final-D4-Freeze/final_d4_selected_bits_audit.csv`
  - `/root/autodl-tmp/cui/bio/CTM-chaotic/Final-D4-Freeze/final_d4_config.json`
  - `/root/autodl-tmp/cui/bio/CTM-chaotic/Final-D4-Freeze/final_d4_manifest.json`

## 4. 输出文件

- `results/stage0_summary.json` / `results/stage0_summary.csv`: 运行总览与关键结论
- `results/raw_embedding_global_stats.json`: raw embedding 全局与 per-dim 统计
- `results/raw_binary_global_metrics.json`: hard-binary 全局统计、pair tail 指标与 EER 复现
- `results/raw_binary_pair_stats.csv`: all-pairs 与 frozen protocol 的 genuine / impostor 距离分布
- `results/per_bit_quality_*.csv`: train / test / merged 的 per-bit 质量分析
- `results/near_zero_bit_analysis.csv`: near-zero sign-flip 风险位诊断
- `results/bad_bits_report.csv`: 坏 bit 分类清单
- `results/hard_pairs_report.csv` / `results/pair_tail_analysis.csv`: hard pairs 与 tail overlap 审计
- `results/d4_selected_bit_quality.csv` / `results/d4_selected_vs_unselected_quality.csv`: D4 selected-bit 审计
- `results/stage0_decision_report.json`: 是否进入 Stage 1 与路线建议
- `reports/stage0_diagnostics_report.md`: 诊断报告

## 5. 如何运行

```bash
cd /root/autodl-tmp/cui/bio/Chaos-Binarization-Improve
PYTHONDONTWRITEBYTECODE=1 python run_stage0_diagnostics.py
```

## 6. 如何判断是否进入 Stage 1

- 先看 `results/stage0_decision_report.json`
- 若 `decision_flags.stage0_valid=true` 且 `decision_flags.full1024_reproduced=true`，才允许进入 Stage 1 训练讨论
- 若 `recommend_stage1_training=false`，优先修正诊断口径或数据问题，不进入训练

## 7. 当前最终推荐

- `recommend_stage1_training = True`
- `recommended_next_route = adaptive_threshold + pair_ranking_loss + impostor_floor_loss`
- `recommendation_text = full1024 hard-binary 已按 frozen protocol 复现，因此可以把本轮诊断作为后续训练的可靠起点。 当前 tail 问题判断为 `impostor_low_tail`，其中 overlap_proxy=0.056689。 近零位占比并不小，说明部分 bit 的 sign 在 0 附近不稳定，优先级较高。 高 genuine flip bits 有明显集中现象，说明可以考虑更直接的 tail-aware / pair-aware 约束。 D4 selected bits 虽然更稳定，但对 impostor_diff 的帮助明显不足，说明后续还需要显式拉高类间分离下限。 D4 selected bits 的质量优势率约为 0.998，可作为“当前 D4 是否已避开坏 bit”的参考。 因此后续优先路线建议为 `adaptive_threshold + pair_ranking_loss + impostor_floor_loss`。`
