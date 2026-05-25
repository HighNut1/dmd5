# Week9B Stable Bit + Stronger ECC Report

## Scope / Safety
- training_run: False
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- old_directories_modified: False
- external_download: False
- deploy_ready_claim: False

## Stable Bit Selection
| variant | policy | subset | genuine_flip | impostor_flip | balance_error | domain_drift | mean_corr |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A2_WALSH_BINARY768 | stable_topk | 128 | 0.350010 | 0.514734 | 0.036845 | 0.112337 | 0.190323 |
| A2_SIMHASH_RP768 | stable_topk | 128 | 0.352801 | 0.517339 | 0.034220 | 0.096528 | 0.185789 |
| A2_SIMHASH_RP768 | diverse_stable_topk | 128 | 0.356332 | 0.515982 | 0.033875 | 0.097255 | 0.174025 |
| A2_WALSH_BINARY768 | diverse_stable_topk | 128 | 0.358576 | 0.513472 | 0.034790 | 0.112478 | 0.172390 |
| A2_WALSH_BINARY768 | stable_topk | 192 | 0.360860 | 0.511954 | 0.036648 | 0.116247 | 0.180105 |
| A2_SIMHASH_RP768 | stable_topk | 192 | 0.362333 | 0.513510 | 0.037421 | 0.104912 | 0.168755 |
| A2_SIMHASH_RP768 | diverse_stable_topk | 192 | 0.362868 | 0.512244 | 0.037625 | 0.108116 | 0.165910 |
| A2_WALSH_BINARY768 | diverse_stable_topk | 192 | 0.364817 | 0.511287 | 0.034532 | 0.118981 | 0.171485 |

## Strong ECC Tradeoff
- decision guardrail: selected candidate must keep dev_FAR <= Week9A best dev_FAR when possible; higher-GAR weighted rows are diagnostic if they exceed that FAR guardrail
| variant | policy | subset | decoder | sec | rep | dev_GAR | dev_FAR | diag_GAR | diag_FAR | wrong_key | strict |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A2_SIMHASH_RP768 | stable_topk | 768 | weighted_majority | 32 | 24 | 0.236165 | 0.038773 | 0.252679 | 0.045994 | 0.000000 | False |
| A2_WALSH_BINARY768 | stable_topk | 768 | weighted_majority | 32 | 24 | 0.235677 | 0.037403 | 0.251786 | 0.043790 | 0.000000 | False |
| A2_WALSH_BINARY768 | balanced_stable_topk | 768 | weighted_majority | 32 | 24 | 0.228027 | 0.038073 | 0.259821 | 0.042308 | 0.000000 | False |
| A2_WALSH_BINARY768 | diverse_stable_topk | 768 | weighted_majority | 32 | 24 | 0.223958 | 0.034661 | 0.263393 | 0.042708 | 0.000000 | False |
| A2_SIMHASH_RP768 | balanced_stable_topk | 768 | weighted_majority | 32 | 24 | 0.223145 | 0.034296 | 0.259821 | 0.043209 | 0.000000 | False |
| A2_SIMHASH_RP768 | diverse_stable_topk | 768 | weighted_majority | 32 | 24 | 0.222005 | 0.033382 | 0.266964 | 0.043970 | 0.000000 | False |
| A2_WALSH_BINARY768 | stable_topk | 768 | erasure_weighted | 32 | 24 | 0.211426 | 0.027412 | 0.177679 | 0.022236 | 0.000000 | False |
| A2_WALSH_BINARY768 | balanced_stable_topk | 768 | erasure_weighted | 32 | 24 | 0.206055 | 0.026559 | 0.191964 | 0.021875 | 0.000000 | False |
| A2_SIMHASH_RP768 | stable_topk | 768 | erasure_weighted | 32 | 24 | 0.204427 | 0.022874 | 0.186607 | 0.024479 | 0.000000 | False |
| A2_SIMHASH_RP768 | balanced_stable_topk | 768 | erasure_weighted | 32 | 24 | 0.202311 | 0.021930 | 0.173214 | 0.022115 | 0.000000 | False |
| A2_SIMHASH_RP768 | diverse_stable_topk | 768 | erasure_weighted | 32 | 24 | 0.193848 | 0.020194 | 0.182143 | 0.024018 | 0.000000 | False |
| A2_WALSH_BINARY768 | diverse_stable_topk | 768 | erasure_weighted | 32 | 24 | 0.192220 | 0.021808 | 0.191964 | 0.019832 | 0.000000 | False |

## Decision
- week9a_best_dev_GAR/FAR: 0.190430 / 0.023087
- best_variant: A2_SIMHASH_RP768
- best_selection_policy: stable_topk
- best_subset_size: 768
- best_decoder: erasure_weighted
- best_security_bits: 32
- best_dev_GAR/FAR: 0.204427 / 0.022874
- best_diag_GAR/FAR_diagnostic_only: 0.186607 / 0.024479
- best_wrong_key_accept: 0.000000
- improved_over_week9a_at_far_guardrail: True
- any_strict_security_pass: False
- candidate_ready_for_freeze: False
- candidate_ready_for_db2: False
- continue_secure_template_direction: True
- needs_stronger_ecc_or_representation: True
- next_step: Try BCH/Reed-Solomon-style ECC or train for bit stability; do not use DB2 yet.

## Verification
- py_compile_passed: True
