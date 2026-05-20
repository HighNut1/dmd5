# BQCT-Guided Margin Retrain v1 Report

## 1. 目的

本阶段不是盲目重做 annealing，而是把旧 prebinary margin 思路升级为 BQ-CT-guided margin-aware binarization。核心目标是让 sign 前的 `z_prebinary` 远离 0，同时用 BQ-CT guardrails 检查二值化质量、稳定性、selected-bit CTM compatibility 和 protected-template 安全性。

## 2. 与旧 annealing 的区别

旧 annealing：
- 主要看 loss / selection_score / near_zero / 局部 EER；
- 部分 zero penalty 作用在 tanh hash_code；
- 没有完整 unknown / revocation / bit_flip / selected-bit quality / weighted Hamming / safe-deploy 判断。

本阶段：
- 直接作用 `z_prebinary`；
- 新增 selected-bit margin；
- 每个 checkpoint 用 BQ-CT 完整评估；
- checkpoint 不按 EER 选，而按 guardrail + Pareto role 选。

## 3. 实验设置

R0 直接读取 baseline embeddings / StageA 结果，Z0 加载 aligned checkpoint 后不训练导出。M1-M5 使用 fixed beta=1、freeze_bn=true、短步数、低学习率。

- M1_margin_light: lr=1e-07, margin=0.1, selected_margin=0.1, lambda_margin=0.002, lambda_sel_margin=0.0, lambda_sel_quality=0.0, lambda_decorr=0.0, max_batches=20
- M2_margin_mid: lr=1e-07, margin=0.15, selected_margin=0.15, lambda_margin=0.005, lambda_sel_margin=0.0, lambda_sel_quality=0.0, lambda_decorr=0.0, max_batches=20
- M3_selected_margin: lr=1e-07, margin=0.1, selected_margin=0.1, lambda_margin=0.002, lambda_sel_margin=0.005, lambda_sel_quality=0.0, lambda_decorr=0.0, max_batches=20
- M4_selected_margin_quality: lr=1e-07, margin=0.1, selected_margin=0.1, lambda_margin=0.0, lambda_sel_margin=0.003, lambda_sel_quality=0.001, lambda_decorr=0.0, max_batches=20
- M5_margin_decorr_ablation: lr=1e-07, margin=0.1, selected_margin=0.1, lambda_margin=0.002, lambda_sel_margin=0.0, lambda_sel_quality=0.0, lambda_decorr=0.0001, max_batches=20

## 4. R0 / Z0 门禁

- R0 reproduced: True
- Z0 reproduced: True
- R0 full1024_gate_eer=0.07816091954022988, allpairs_eer=0.0927801724137931, overlap=0.056689453124999956, frozen_ctm=0.07289326765188835, unknown=0.0, revocation=0.4090270671248436
- Z0 full1024_gate_eer=0.07816091954022988, allpairs_eer=0.0927801724137931, frozen_ctm=0.07289326765188835, bit_flip=0.0, z_cosine=1.0

## 5. Margin loss 是否降低 near-zero

- M1_margin_light: best near_zero_ratio_010=0.19091389973958334 at batch5
- M2_margin_mid: best near_zero_ratio_010=0.19088541666666664 at batch5

结论：M1/M2 global margin 本身没有降低 near-zero；整体 near-zero reduction 主要来自其他保守组的轻微变化。

## 6. Selected-bit margin 是否改善 CTM compatibility

- M3_selected_margin: best selected_bit_quality_gap=0.43658740846703886, weighted_hamming_gap=0.2889984321830347 at batch5
- M4_selected_margin_quality: best selected_bit_quality_gap=0.43658741070968576, weighted_hamming_gap=0.2890621853951861 at batch5

结论：M3/M4 selected-bit 目标没有稳定改善 selected-bit quality gap；本轮 observed improvement 不是由 M3/M4 主导。

## 7. Decorrelation ablation

M5 best selected_bit_quality_gap=0.4366156213179932, bit_entropy_mean=0.936382264903741, bit_flip=0.0005818684895833333.

## 8. Security and stability guardrails

- security_failure_observed: False
- stability_failure_observed: False
- skipped / failed items:
- none

## 9. Candidate selection

- best_margin_candidate: M5_margin_decorr_ablation / batch5
- best role: near_zero_only_not_candidate
- deploy_candidate_available: False
- safe_margin_quality_improvement_available: False

## 10. 结论

R0 门禁通过，Z0 无训练导出门禁通过。本轮训练从 aligned checkpoint 初始化，没有使用旧 annealing checkpoint，也没有向旧目录写入结果。margin loss 观察到 near-zero 降低。M3/M4 selected-bit margin/quality 没有稳定改善 CTM compatibility；本轮轻微 selected-bit gap 改善主要来自其他组。deploy candidate 尚未出现。safe margin quality improvement 尚未出现。安全门禁方面没有观察到 unknown/revocation 失败。稳定性方面没有观察到超阈值 bit flip 风险。下一步建议继续 v2，围绕有效组做更细学习率和 lambda 扫描。
