# ReliabilityWeighted-CTM-v2 Final Report

## Executive Summary

- 本轮没有训练模型，没有修改 backbone，没有修改 checkpoint，也没有修改 DataHub/v1。
- Frozen config: `R0_DataHub_Replay` / `near_zero_gate__near_zero_ratio_tau005__t0p1`。
- Calibration random / hard EER: `0.0` / `0.0`。
- Validation random / hard EER: `0.0` / `0.0`。
- Final test EER: `0.07520525451559934`；Final test AUC: `0.9773563218390805`。
- Minimum pass: `False`；Strong diagnostic: `False`；Deploy candidate: `False`。
- Security mode: `unavailable_for_reliability_weighted`。

## Protocol

- pair-wise confidence weighted Hamming 使用 `min(|z1_i|, |z2_i|)` 动态权重，test sweep 很强但 calibration 后不稳定。
- v2 改成 train calibration split 上统计的静态 per-bit reliability weights；权重在 final test 前冻结。
- hard calibration 在 random pairs 外增加 R0 full1024 Hamming 难度 top-K pairs，并把 validation hard EER 纳入 objective；本轮 hard split 仍然 EER=0，说明 train calibration/validation 依然过易。
- final test 没有参与 source、weight formula、threshold 或超参选择。

## Bit Reliability

- 使用 genuine_mismatch、impostor_mismatch、stability、separation、confidence mean/median、near-zero ratios、bit balance、orig/aug stability 和 hard-pair stability。
- 权重在 1024 bit 空间生成，匹配时只取 Final-D4 selected dims 上的子集。

## Selected Config

- Source: `R0_DataHub_Replay`
- Weight config: `near_zero_gate__near_zero_ratio_tau005__t0p1`
- Formula type: `near_zero_gate`
- Formula: `near_zero_ratio_tau005`
- Threshold: `0.125` from `calibration_random_eer`
- Effective dim: `768`

## Results

- Final-D4 reference baseline EER: `0.07289326765188835`
- ReliabilityWeighted final test EER: `0.07520525451559934`
- Final allpairs EER: `0.09152298850574712`
- Final overlap proxy: `0.061197906732559204`
- Corrected FA / new FA / net error change: `457` / `0` / `-272`

## Comparisons

- Weighted diagnostic best: `0.06748768472906404`
- ConfidenceWeighted calibrated final: `0.07717569786535304`
- Ternary diagnostic best: `0.07142857142857142`

## Stability

- Nested CV mean EER: `0.0`
- Nested CV std EER: `0.0`
- Bootstrap improvement CI95: `[0.0, 0.0]`
- Bootstrap p_improve: `0.0`

## Security

- security_eval_available: `False`
- unknown_key_eer: `None`
- revocation: `None`
- cross_version_distance: `unavailable`
- stolen_key_eer: `None`

## Answers

1. 本轮是否训练模型：否；`actually_trained=false`。
2. 从 pair-wise confidence weighted 改成 static reliability weighted，是因为动态 pair 权重在 test sweep 强但 calibration 后不稳定；静态权重可在 train calibration 中冻结。
3. hard calibration 通过 R0 hard difficulty top-K genuine/impostor pairs，把难 pair 纳入 validation objective；但本轮 hard calibration/validation 仍为 0，说明它没有充分消除 easy split 误导。
4. bit reliability 使用 genuine/impostor mismatch、stability、separation、confidence、near-zero、balance、orig/aug 和 hard-pair stability。
5. selected config 是 `R0_DataHub_Replay` / `near_zero_gate__near_zero_ratio_tau005__t0p1` / threshold `0.125`。
6. calibration / validation / final test 结果：random `0.0`，hard `0.0`；validation random `0.0`，hard `0.0`；final `0.07520525451559934`。
7. final test 是否超过 Final-D4 baseline：`False`。
8. 与 0.067 diagnostic、0.077 calibrated weighted、ternary diagnostic 的对比见上方 Comparisons 和 `results/baseline_comparison.csv`。
9. nested CV 和 bootstrap 是否支持稳定收益：strong_diagnostic `False`。
10. security 是否可用：`False`，mode `unavailable_for_reliability_weighted`。
11. 是否可以 deploy：`False`。
12. 是否继续 v3 / security v2 / ternary calibrated：promote_to_v3 `False`；security_v2 `False`；ternary `True`。
13. 如果失败，是否停止后处理 weighting 方向：`True`；stop reason `calibrated final_test_eer did not beat Final-D4 baseline and nested/bootstrap stability was insufficient`。

## Artifacts

- `results/reliability_weighted_v2_decision_report.json`
- `results/selected_frozen_config.json`
- `results/final_test_eval.csv`
- `results/nested_cv_summary.csv`
- `results/bootstrap_ci.json`
- `results/security_eval.json`
- `results/baseline_comparison.csv`
