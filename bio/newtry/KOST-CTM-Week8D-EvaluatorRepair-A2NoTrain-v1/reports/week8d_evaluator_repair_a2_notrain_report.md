# Week8D Evaluator Repair + A2 No-Train Baseline Report

## Scope / Safety
- training_run: False
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- old_directories_modified: False
- external_download: False

## Evaluator Repair
- evaluator_reporting_bug_confirmed: True
- path_normalization_bug: True
- diagnosis: Week8C E1/E3/E4/E5 diagnostic score files are header-only because exact path matching missed all DB1 final pairs; the evaluator then reported empty balanced error as 0.0.

| experiment | exact_pairs | normalized_pairs | score_rows | finite_scores | reported_diag_balanced | repaired_diag_balanced | status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| E1 | 0 | 51040 | 0 | 0 | 0.0 | nan | invalid_empty_score_file |
| E3 | 0 | 51040 | 0 | 0 | 0.0 | nan | invalid_empty_score_file |
| E4 | 0 | 51040 | 0 | 0 | 0.0 | nan | invalid_empty_score_file |
| E5 | 0 | 51040 | 0 | 0 | 0.0 | nan | invalid_empty_score_file |

## A2 Source Inventory
- current_inner_images: 240
- db1_inner_images: 144
- db1_final_diagnostic_images: 320
- db1_final_pairs: 51040
- selected_dims_count: 768

## No-Train Eval
| variant | dev_eer | db1_inner_balanced | composite_dev_balanced | diag_eer | diag_balanced | wrong_key_accept | security_smoke |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A2_KOST_FWHT_TANH768_REPAIRED | 0.352861 | 0.252735 | 0.310615 | 0.331090 | 0.340217 | 0.160714 | False |
| A2_WALSH_BINARY768 | 0.344771 | 0.270323 | 0.307261 | 0.320740 | 0.326930 | 0.013889 | False |
| A2_SIMHASH_RP768 | 0.339838 | 0.266303 | 0.302280 | 0.314114 | 0.322200 | 0.009921 | True |

## Binary Code Audit
| variant | split | bit_one_mean | balance_error | corr_sample256 | genuine_ham | impostor_ham | gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A2_KOST_FWHT_TANH768_REPAIRED | current_inner | 0.496452 | 0.090104 | 0.171685 | 0.405672 | 0.496230 | 0.090557 |
| A2_KOST_FWHT_TANH768_REPAIRED | db1_inner | 0.508807 | 0.100279 | 0.158790 | 0.350875 | 0.478539 | 0.127664 |
| A2_WALSH_BINARY768 | current_inner | 0.496452 | 0.090104 | 0.171685 | 0.405672 | 0.496230 | 0.090557 |
| A2_WALSH_BINARY768 | db1_inner | 0.508807 | 0.100279 | 0.158790 | 0.350875 | 0.478539 | 0.127664 |
| A2_SIMHASH_RP768 | current_inner | 0.497309 | 0.088997 | 0.162283 | 0.405683 | 0.496186 | 0.090504 |
| A2_SIMHASH_RP768 | db1_inner | 0.502794 | 0.101789 | 0.162780 | 0.346946 | 0.478037 | 0.131091 |

## Decision
- best_no_train_variant_by_db1_inner_balanced: A2_KOST_FWHT_TANH768_REPAIRED
- best_no_train_db1_inner_balanced: 0.252735
- continue_acp_kost_training_family: False
- continue_a2_secure_template_layer: True
- ready_for_training: False
- ready_for_db2: False
- deploy_ready_claim: False
- fresh_validation_claim: False
- next_step: Implement minimal secure sketch/FEC/hash on top of the best stable A2 binary-code path before any new training.

## Verification
- py_compile_passed: True
