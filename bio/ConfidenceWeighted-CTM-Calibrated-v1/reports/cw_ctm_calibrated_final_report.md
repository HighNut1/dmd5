# ConfidenceWeighted-CTM-Calibrated-v1 Final Report

## Executive Summary

- 本轮没有训练模型，没有修改 backbone，也没有修改 OFG checkpoint。
- Frozen config: `R0_DataHub_Replay` / `confidence_weighted_hamming` / w_max `0.5` / selected dims `True`。
- Calibration EER: `0.0`；Validation EER: `0.0`；Final test EER: `0.07717569786535304`。
- Minimum pass: `False`；Strong diagnostic: `False`；Deploy candidate: `False`。
- Security mode: `unavailable_for_weighted`。

## Frozen Selection Protocol

- calibration / validation 来自 `fvc2004_current_finetune_train.csv`，按 `global_finger_id` 分组 50/50 切分。
- final test 没有参与 source、w_max 或 threshold 选择。
- threshold 来自 calibration split 的 EER threshold；validation 只用于 frozen config selection。
- nested CV 使用 final test group folds，但只作为 stability diagnostic，不回写最终配置。

## Results

- Selected source: `R0_DataHub_Replay`
- Selected method: `confidence_weighted_hamming`
- Selected w_max: `0.5`
- Selected threshold: `0.04498669505119324`
- Final test AUC: `0.9771201814058957`
- Final allpairs EER: `0.09260057471264367`
- Final overlap proxy: `0.07581493407487822`
- Corrected FA / new FA / net error change: `456` / `0` / `-273`

## Stability

- Nested CV mean EER: `0.06095238095238096`
- Nested CV std EER: `0.023599069892121655`
- Bootstrap improvement CI95: `[-0.011173937494073236, 0.010919334691600576]`
- Bootstrap p_improve: `0.52`

## Baseline Comparison

- Final-D4 reference hard baseline EER: `0.07289326765188835`
- R0 DataHub replay EER: `0.0727224958949097`
- R0 selected weighted diagnostic EER: `0.0722495894909688`
- OFG G2 hard Final-D4 EER: `0.0740952380952381`
- NoBinarization diagnostic best EER: `0.06748768472906404`
- This calibrated final test EER: `0.07717569786535304`

## Security

- confidence-weighted matching uses `|z|`, so hard-binary unknown-key / revocation / cross-version metrics are not inherited.
- security_eval_available: `False`
- unknown_key_eer: `None`
- revocation: `None`
- cross_version_distance: `unavailable`
- stolen_key_eer: `None`

## Answers

1. 本轮是否训练模型：否；`actually_trained=false`。
2. `0.06748768472906404` diagnostic 通过 train calibration / validation 重新选择 frozen config，并只在 final test 上做一次 frozen evaluation；它没有被直接当作可部署结果。
3. 是否存在 final test 调参：否；`final_test_used_for_config_selection=False`。
4. selected config 是 `R0_DataHub_Replay` / `confidence_weighted_hamming` / w_max `0.5` / threshold `0.04498669505119324`。
5. calibration / validation / final test EER 分别是 `0.0` / `0.0` / `0.07717569786535304`。
6. final test 是否仍接近 diagnostic 0.067：`0.07717569786535304` 对比 diagnostic `0.06748768472906404`。
7. 与 R0 hard Final-D4、R0 weighted、OFG hard 的对比见 `results/baseline_comparison.csv`。
8. nested CV 和 bootstrap 是否支持稳定收益：nested mean `0.06095238095238096`，bootstrap p_improve `0.52`，strong_diagnostic `False`。
9. unknown-key / revocation / cross-version security 是否可用：`False`，mode `unavailable_for_weighted`。
10. 是否可以 deploy：`False`。
11. 如果不能 deploy，是否值得 v2：recommend_security_weighted_v2 `False`，recommend_promote_to_v2 `False`。
12. 如果失败，是否转向 Ternary-CTM-Calibrated-v1：`True`；stop reason `calibrated final_test_eer did not beat Final-D4 baseline and nested/bootstrap stability was insufficient`。

## Artifacts

- `results/cw_ctm_calibrated_decision_report.json`
- `results/selected_frozen_config.json`
- `results/final_test_eval.csv`
- `results/nested_cv_summary.csv`
- `results/bootstrap_ci.json`
- `results/security_eval.json`
- `results/baseline_comparison.csv`
