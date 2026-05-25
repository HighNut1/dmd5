# Week9F Identity-Disjoint CV Report

## Scope / Safety
- training_run: True
- training_scope: linear_head_on_frozen_A2_prebinary_z_identity_disjoint_cv
- backbone_training: False
- fold_count: 3
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- old_directories_modified: False
- external_download: False
- deploy_ready_claim: False
- fresh_validation_claim: False

## Training Summary
| head | folds | training | max_steps | mean_final_loss |
| --- | ---: | --- | ---: | ---: |
| C0_SIMHASH_REPLAY | 3 | False | 0 | 0.000000 |
| C1_CV_CONSERVATIVE | 3 | True | 600 | 0.020441 |
| C2_CV_BALANCED | 3 | True | 600 | 0.051950 |
| C3_CV_ANCHOR_BALANCED | 3 | True | 600 | 0.017070 |

## Bit Stability
| head | train_flip_mean | holdout_flip_mean | diag_flip_mean |
| --- | ---: | ---: | ---: |
| C3_CV_ANCHOR_BALANCED | 0.013179 | 0.349664 | 0.366818 |
| C2_CV_BALANCED | 0.008121 | 0.352986 | 0.358568 |
| C1_CV_CONSERVATIVE | 0.022943 | 0.366067 | 0.373277 |
| C0_SIMHASH_REPLAY | 0.407871 | 0.379607 | 0.366345 |

## CV Eval
| head | decoder | sec | holdout_GAR | holdout_FAR | holdout_bal | diag_GAR | diag_FAR | wrong_key | gar_std | far_std |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C2_CV_BALANCED | weighted_majority | 32 | 0.337077 | 0.054621 | 0.358772 | 0.327083 | 0.047656 | 0.000000 | 0.052378 | 0.012112 |
| C3_CV_ANCHOR_BALANCED | weighted_majority | 32 | 0.335449 | 0.065972 | 0.365262 | 0.298512 | 0.051088 | 0.000000 | 0.091004 | 0.004031 |
| C2_CV_BALANCED | majority | 32 | 0.307454 | 0.044471 | 0.368508 | 0.284226 | 0.036892 | 0.000000 | 0.051394 | 0.011572 |
| C3_CV_ANCHOR_BALANCED | majority | 32 | 0.306803 | 0.050614 | 0.371905 | 0.258631 | 0.039410 | 0.000000 | 0.094233 | 0.002083 |
| C1_CV_CONSERVATIVE | weighted_majority | 32 | 0.291504 | 0.056757 | 0.382627 | 0.267262 | 0.036298 | 0.000000 | 0.044406 | 0.014829 |
| C2_CV_BALANCED | erasure_weighted | 32 | 0.265137 | 0.029514 | 0.382189 | 0.222917 | 0.024673 | 0.000000 | 0.038770 | 0.007920 |
| C0_SIMHASH_REPLAY | weighted_majority | 32 | 0.263997 | 0.047409 | 0.391706 | 0.276488 | 0.048444 | 0.000000 | 0.030574 | 0.003226 |
| C1_CV_CONSERVATIVE | majority | 32 | 0.256999 | 0.042869 | 0.392935 | 0.235417 | 0.026723 | 0.000000 | 0.050395 | 0.011604 |
| C3_CV_ANCHOR_BALANCED | erasure_weighted | 32 | 0.243978 | 0.030983 | 0.393503 | 0.205952 | 0.026910 | 0.000000 | 0.075359 | 0.002755 |
| C2_CV_BALANCED | weighted_majority | 48 | 0.232422 | 0.023237 | 0.395408 | 0.189286 | 0.017762 | 0.000000 | 0.044864 | 0.004633 |
| C0_SIMHASH_REPLAY | majority | 32 | 0.227702 | 0.032585 | 0.402442 | 0.241667 | 0.034034 | 0.000000 | 0.029361 | 0.001883 |
| C1_CV_CONSERVATIVE | erasure_weighted | 32 | 0.219564 | 0.036325 | 0.408380 | 0.186310 | 0.019391 | 0.000000 | 0.036764 | 0.012161 |
| C3_CV_ANCHOR_BALANCED | weighted_majority | 48 | 0.218262 | 0.025908 | 0.403823 | 0.172024 | 0.017475 | 0.000000 | 0.084165 | 0.003289 |
| C0_SIMHASH_REPLAY | erasure_weighted | 32 | 0.203288 | 0.022436 | 0.409574 | 0.195536 | 0.026335 | 0.000000 | 0.030133 | 0.006518 |

## Decision
- week9b_best_dev_GAR/FAR: 0.204427 / 0.022874
- week9e_best_holdout_GAR/FAR: 0.186469 / 0.020833
- best_head: C0_SIMHASH_REPLAY
- best_decoder: erasure_weighted
- best_security_bits: 32
- best_cv_holdout_GAR/FAR: 0.203288 / 0.022436
- best_cv_diag_GAR/FAR_diagnostic_only: 0.195536 / 0.026335
- best_trained_head: C2_CV_BALANCED
- best_trained_cv_holdout_GAR/FAR: 0.201660 / 0.016026
- trained_head_improved_over_week9b_at_far_guardrail: False
- linear_head_family_failed_identity_disjoint_cv: True
- candidate_ready_for_privacy_audit: False
- candidate_ready_for_freeze: False
- candidate_ready_for_db2: False
- recommended_next_step: stop_linear_head_only_family_and_move_to_representation_or_data_expansion

## Verification
- py_compile_passed: True
