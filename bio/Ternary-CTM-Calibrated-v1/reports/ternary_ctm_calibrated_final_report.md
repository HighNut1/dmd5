# Ternary-CTM-Calibrated-v1 Final Report

## Executive Summary

- 本轮没有训练模型，没有修改 backbone，没有修改 checkpoint，也没有修改 DataHub/v1。
- Frozen config: `R0_DataHub_Replay` / tau `0.005` / minbits `256` / `selected_finald4`。
- Calibration random / hard EER: `0.0` / `0.0`。
- Validation random / hard EER: `0.0` / `0.0`。
- Final test EER: `0.07504105090311987`；Final test AUC: `0.9778297755883962`。
- Effective bits mean / p5: `752.733492063492` / `745.0`；invalid pair ratio `0.0`。
- Minimum pass: `False`；Strong diagnostic: `False`；Deploy candidate: `False`。
- Security mode: `unavailable_for_ternary`。

## Protocol

- Ternary code 将低置信 prebinary 值置 0，只比较两边都非 0 的 bit。
- 它和 weighted 的关系是：weighted 保留所有 bit 并给连续权重；ternary 直接 hard-gate 掉 near-zero bit，距离仍是有效 bit 上的 Hamming。
- tau、min_effective_bits、source 和 threshold 都在 calibration/validation 冻结；final test 没有参与选择。

## Selected Config

- Source: `R0_DataHub_Replay`
- Tau: `0.005`
- Min effective bits: `256`
- Dim mode: `selected_finald4`
- Threshold: `0.12121212482452393` from `calibration_random_eer`
- Objective: `0.0`

## Results

- Final-D4 reference baseline EER: `0.07289326765188835`
- Ternary calibrated final test EER: `0.07504105090311987`
- Final allpairs EER: `0.0904094827586207`
- Final overlap proxy: `0.05897319018840791`
- Corrected FA / new FA / net error change: `457` / `0` / `-272`

## Comparisons

- Ternary diagnostic best: `0.07142857142857142`
- Weighted diagnostic best: `0.06748768472906404`
- ConfidenceWeighted calibrated final: `0.07717569786535304`
- ReliabilityWeighted-v2 final: `0.07520525451559934`

## Stability

- Nested CV mean EER: `0.06190476190476191`
- Nested CV std EER: `0.028412255028907235`
- Bootstrap improvement CI95: `[-0.0032923468583579553, 0.005084071719511282]`
- Bootstrap p_improve: `0.784`

## Security

- security_eval_available: `False`
- unknown_key_eer: `None`
- revocation: `None`
- cross_version_distance: `unavailable`
- stolen_key_eer: `None`

## Answers

1. 本轮是否训练模型：否；`actually_trained=false`。
2. 三值化和 weighted 的关系：三值化是 hard gate，weighted 是 soft/continuous weight；两者都是后处理，不训练模型。
3. selected config 是 `R0_DataHub_Replay` / tau `0.005` / minbits `256` / `selected_finald4` / threshold `0.12121212482452393`。
4. calibration / validation / final test 结果：cal random `0.0`，cal hard `0.0`；val random `0.0`，val hard `0.0`；final `0.07504105090311987`。
5. final test 是否超过 Final-D4 baseline：`False`。
6. effective bits 是否足够：mean `752.733492063492`，p5 `745.0`，invalid `0.0`。
7. 与 ternary diagnostic 0.0714、weighted diagnostic 0.067、weighted calibrated 0.077、reliability weighted 0.075 的对比见上方 Comparisons 和 `results/baseline_comparison.csv`。
8. nested CV 和 bootstrap 是否支持稳定收益：strong_diagnostic `False`。
9. security 是否可用：`False`，mode `unavailable_for_ternary`。
10. 是否可以 deploy：`False`。
11. 如果失败，是否停止 post-hoc repair：`True`。
12. 如果成功，是否进入 ternary security v2：`False`。

## Artifacts

- `results/ternary_ctm_calibrated_decision_report.json`
- `results/selected_frozen_config.json`
- `results/final_test_eval.csv`
- `results/nested_cv_summary.csv`
- `results/bootstrap_ci.json`
- `results/security_eval.json`
- `results/baseline_comparison.csv`
