# Week10B Protected Calibration Scan Report

## Scope / Safety
- training_run: False
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- old_directories_modified: False
- protocol: Week9F native 3-fold

## Baseline Replay Gate
- baseline_replay_GAR: 0.203288
- baseline_replay_FAR: 0.022436
- baseline_replay_wrong_key_GAR: 0.000000
- baseline_replay_tolerance_pass: True
- baseline_replay_pass: True

## Calibration Top Rows
| method | holdout GAR | holdout FAR | GAR std | FAR std | diag FAR | wrong-key GAR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| logistic_calibration | 0.226400 | 0.023104 | 0.059050 | 0.020013 | 0.000000 | 0.000000 |
| fold_source_cohort_norm | 0.226400 | 0.023104 | 0.059050 | 0.020013 | 0.017121 | 0.000000 |
| raw_block_ratio | 0.135091 | 0.015091 | 0.103724 | 0.012261 | 0.017121 | 0.000000 |
| tanh_scaling | 0.135091 | 0.015091 | 0.103724 | 0.012261 | 0.017121 | 0.000000 |
| source_zscore | 0.064290 | 0.016026 | 0.083026 | 0.016213 | 0.008974 | 0.000000 |

## Decision
- calibration_main_positive_signal: False
- calibration_auxiliary_signal: False
- best_dev_method: raw_block_ratio
- best_dev_GAR/FAR: 0.135091 / 0.015091
- diagnostic_overfit_warning: False
- allow_week10e_spec: True

## Outputs
- pair_score_inventory rows: 222744
- calibration fold rows: 15
- DB1 final remains diagnostic-only; no DB2 access or freeze claim is made.
