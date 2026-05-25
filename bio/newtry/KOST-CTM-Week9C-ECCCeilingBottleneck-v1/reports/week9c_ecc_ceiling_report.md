# Week9C ECC Ceiling / Representation Bottleneck Report

## Scope / Safety
- training_run: False
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- old_directories_modified: False
- external_download: False
- deploy_ready_claim: False

## Bit Error Distribution
| variant | split | class | mean_errors | p50 | p75 | p95 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| A2_WALSH_BINARY768 | current_inner | genuine | 311.556383 | 324.000000 | 380.000000 | 446.000000 |
| A2_WALSH_BINARY768 | db1_inner | genuine | 269.472222 | 264.000000 | 320.250000 | 406.000000 |
| A2_SIMHASH_RP768 | current_inner | genuine | 311.564184 | 323.000000 | 378.000000 | 449.000000 |
| A2_SIMHASH_RP768 | db1_inner | genuine | 266.454365 | 267.500000 | 320.250000 | 402.000000 |

## Oracle / Ceiling Bounds
| variant | decoder | sec | target_FAR | threshold | dev_GAR | dev_FAR | diag_GAR | diag_FAR | wrong_key | oracle_only |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A2_SIMHASH_RP768 | block_t_error | 32 | 0.023087 | 11 | 0.190430 | 0.023087 | 0.236607 | 0.031550 | 0.000000 | False |
| A2_SIMHASH_RP768 | total_t_error_oracle | 32 | 0.023087 | 224 | 0.188151 | 0.020224 | 0.235714 | 0.030569 | 0.000000 | True |
| A2_SIMHASH_RP768 | total_t_error_oracle | 48 | 0.023087 | 224 | 0.188151 | 0.020224 | 0.235714 | 0.030569 | 0.000000 | True |
| A2_SIMHASH_RP768 | total_t_error_oracle | 64 | 0.023087 | 224 | 0.188151 | 0.020224 | 0.235714 | 0.030569 | 0.000000 | True |
| A2_WALSH_BINARY768 | total_t_error_oracle | 32 | 0.023087 | 224 | 0.187663 | 0.020894 | 0.241964 | 0.027644 | 0.000000 | True |
| A2_WALSH_BINARY768 | total_t_error_oracle | 48 | 0.023087 | 224 | 0.187663 | 0.020894 | 0.241964 | 0.027644 | 0.000000 | True |
| A2_WALSH_BINARY768 | total_t_error_oracle | 64 | 0.023087 | 224 | 0.187663 | 0.020894 | 0.241964 | 0.027644 | 0.000000 | True |
| A2_SIMHASH_RP768 | block_t_error | 48 | 0.023087 | 8 | 0.170410 | 0.019676 | 0.219643 | 0.027224 | 0.000000 | False |
| A2_WALSH_BINARY768 | block_t_error | 48 | 0.023087 | 8 | 0.161621 | 0.019828 | 0.203571 | 0.026222 | 0.000000 | False |
| A2_WALSH_BINARY768 | block_t_error | 32 | 0.023087 | 10 | 0.128906 | 0.009320 | 0.153571 | 0.013401 | 0.000000 | False |
| A2_SIMHASH_RP768 | block_t_error | 64 | 0.023087 | 6 | 0.118978 | 0.007767 | 0.142857 | 0.012700 | 0.000000 | False |
| A2_WALSH_BINARY768 | block_t_error | 64 | 0.023087 | 6 | 0.113444 | 0.006488 | 0.149107 | 0.011538 | 0.000000 | False |
| A2_WALSH_BINARY768 | total_t_error_oracle | 32 | 0.050000 | 252 | 0.264648 | 0.048398 | 0.321429 | 0.061298 | 0.000000 | True |
| A2_WALSH_BINARY768 | total_t_error_oracle | 48 | 0.050000 | 252 | 0.264648 | 0.048398 | 0.321429 | 0.061298 | 0.000000 | True |
| A2_WALSH_BINARY768 | total_t_error_oracle | 64 | 0.050000 | 252 | 0.264648 | 0.048398 | 0.321429 | 0.061298 | 0.000000 | True |
| A2_SIMHASH_RP768 | total_t_error_oracle | 32 | 0.050000 | 252 | 0.264323 | 0.048428 | 0.346429 | 0.063742 | 0.000000 | True |

## Decision
- week9b_best_dev_GAR/FAR: 0.204427 / 0.022874
- best_ceiling_variant: A2_SIMHASH_RP768
- best_ceiling_decoder_family: block_t_error
- best_ceiling_security_bits: 32
- best_ceiling_dev_GAR/FAR_at_week9a_far: 0.190430 / 0.023087
- best_block_ceiling_dev_GAR: 0.190430
- best_total_oracle_dev_GAR: 0.188151
- ceiling_gain_vs_week9b: -0.013997
- representation_bottleneck: True
- ecc_bottleneck: False
- candidate_ready_for_freeze: False
- candidate_ready_for_db2: False
- recommended_next_step: train_or_redesign_binary_representation_for_bit_stability

## Verification
- py_compile_passed: True
