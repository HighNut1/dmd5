# Week9I Fingerprint-Specific Representation Report

## Scope / Safety
- training_run: True
- training_scope: small_fingerprint_cnn_safe_nonfinal_identity_disjoint_cv
- backbone_training: True
- fold_count: 5
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- old_directories_modified: False
- external_download: False
- deploy_ready_claim: False
- fresh_validation_claim: False

## Training Summary
| model | folds | max_steps | mean_final_loss | checkpoints |
| --- | ---: | ---: | ---: | ---: |
| I1_IDPAIR_SMALLCNN | 5 | 260 | 0.631791 | 5 |
| I2_STABLEDG_SMALLCNN | 5 | 340 | 0.575558 | 5 |

## Embedding Export
- embedding_files: 50
- train_split_embeddings_exported: True
- DB1_final_diagnostic_exports: 10

## Bit Stability
| model | bit_source | train_flip | holdout_flip | diag_flip | holdout_domain_drift |
| --- | --- | ---: | ---: | ---: | ---: |
| I1_IDPAIR_SMALLCNN | SIMHASH_RP768 | 0.226784 | 0.413577 | 0.324805 | 0.285213 |
| I1_IDPAIR_SMALLCNN | WALSH_BINARY768 | 0.225756 | 0.414632 | 0.327808 | 0.281055 |
| I2_STABLEDG_SMALLCNN | SIMHASH_RP768 | 0.208705 | 0.419913 | 0.337468 | 0.255913 |
| I2_STABLEDG_SMALLCNN | WALSH_BINARY768 | 0.207543 | 0.417693 | 0.342700 | 0.251487 |

## CV Eval
| model | bit_source | decoder | sec | holdout_GAR | holdout_FAR | holdout_bal | diag_GAR | diag_FAR | wrong_key | gar_std | far_std |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| I1_IDPAIR_SMALLCNN | WALSH_BINARY768 | weighted_majority | 32 | 0.151138 | 0.050411 | 0.449636 | 0.393750 | 0.145569 | 0.000000 | 0.011452 | 0.011024 |
| I1_IDPAIR_SMALLCNN | SIMHASH_RP768 | weighted_majority | 32 | 0.149766 | 0.052443 | 0.451339 | 0.416964 | 0.159852 | 0.000000 | 0.011524 | 0.014239 |
| I2_STABLEDG_SMALLCNN | WALSH_BINARY768 | weighted_majority | 32 | 0.144880 | 0.041241 | 0.448181 | 0.313393 | 0.095144 | 0.000000 | 0.018872 | 0.013561 |
| I2_STABLEDG_SMALLCNN | SIMHASH_RP768 | weighted_majority | 32 | 0.143072 | 0.041865 | 0.449396 | 0.343393 | 0.112724 | 0.000000 | 0.019893 | 0.013615 |
| I1_IDPAIR_SMALLCNN | WALSH_BINARY768 | majority | 32 | 0.113220 | 0.031617 | 0.459199 | 0.320179 | 0.101851 | 0.000000 | 0.010165 | 0.007454 |
| I1_IDPAIR_SMALLCNN | SIMHASH_RP768 | majority | 32 | 0.113019 | 0.033737 | 0.460359 | 0.337143 | 0.113534 | 0.000000 | 0.009822 | 0.010448 |
| I2_STABLEDG_SMALLCNN | WALSH_BINARY768 | majority | 32 | 0.111412 | 0.026636 | 0.457612 | 0.257857 | 0.065954 | 0.000000 | 0.017454 | 0.010272 |
| I2_STABLEDG_SMALLCNN | SIMHASH_RP768 | majority | 32 | 0.108099 | 0.026460 | 0.459180 | 0.282143 | 0.079062 | 0.000000 | 0.016735 | 0.010515 |
| I1_IDPAIR_SMALLCNN | SIMHASH_RP768 | erasure_weighted | 32 | 0.097657 | 0.030370 | 0.466356 | 0.284286 | 0.094948 | 0.000000 | 0.009523 | 0.009067 |
| I2_STABLEDG_SMALLCNN | WALSH_BINARY768 | erasure_weighted | 32 | 0.095884 | 0.022066 | 0.463091 | 0.207500 | 0.048730 | 0.000000 | 0.016003 | 0.008467 |
| I1_IDPAIR_SMALLCNN | WALSH_BINARY768 | erasure_weighted | 32 | 0.095515 | 0.027810 | 0.466147 | 0.263393 | 0.083726 | 0.000000 | 0.011431 | 0.007260 |
| I2_STABLEDG_SMALLCNN | SIMHASH_RP768 | erasure_weighted | 32 | 0.091968 | 0.021897 | 0.464965 | 0.214107 | 0.055413 | 0.000000 | 0.015800 | 0.008735 |
| I1_IDPAIR_SMALLCNN | SIMHASH_RP768 | weighted_majority | 48 | 0.061580 | 0.013234 | 0.475827 | 0.203036 | 0.050621 | 0.000000 | 0.004574 | 0.005377 |
| I1_IDPAIR_SMALLCNN | WALSH_BINARY768 | weighted_majority | 48 | 0.061178 | 0.011744 | 0.475283 | 0.190893 | 0.044655 | 0.000000 | 0.004405 | 0.003393 |
| I2_STABLEDG_SMALLCNN | WALSH_BINARY768 | weighted_majority | 48 | 0.058902 | 0.009815 | 0.475456 | 0.141607 | 0.026474 | 0.000000 | 0.009034 | 0.004211 |
| I2_STABLEDG_SMALLCNN | SIMHASH_RP768 | weighted_majority | 48 | 0.056560 | 0.010145 | 0.476793 | 0.151429 | 0.030689 | 0.000000 | 0.012482 | 0.004805 |

## Decision
- week9b_best_dev_GAR/FAR: 0.204427 / 0.022874
- week9f_best_cv_holdout_GAR/FAR: 0.203288 / 0.022436
- best_model: I2_STABLEDG_SMALLCNN
- best_bit_source: WALSH_BINARY768
- best_decoder: erasure_weighted
- best_security_bits: 32
- best_cv_holdout_GAR/FAR: 0.095884 / 0.022066
- best_cv_diag_GAR/FAR_diagnostic_only: 0.207500 / 0.048730
- best_cv_wrong_key_GAR: 0.000000
- fingerprint_representation_improved_over_week9b_at_far_guardrail: False
- diagnostic_generalization_warning: False
- candidate_ready_for_privacy_audit: False
- candidate_ready_for_freeze: False
- candidate_ready_for_db2: False
- recommended_next_step: analyze_week9i_failure_or_expand_data_before_db2

## Verification
- py_compile_passed: True
