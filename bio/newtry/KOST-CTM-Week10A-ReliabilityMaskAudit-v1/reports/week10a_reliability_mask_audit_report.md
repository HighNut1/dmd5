# Week10A Reliability Mask Audit Report

## Scope / Safety
- training_run: False
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- old_directories_modified: False
- external_download: False
- deploy_ready_claim: False
- fresh_validation_claim: False

## Baseline And Gates
- Week9F baseline GAR/FAR: 0.203288 / 0.022436
- main positive signal: CV holdout GAR > 0.23 at FAR <= 0.023
- auxiliary signal: holdout genuine flip reduction >= 10% without increasing family FAR; not sufficient alone for Week11
- DB1 final secure-template replay: deferred; Week10A does not use diagnostic results for mask selection

## Best FAR-Guarded Rows
| source | model | bit_source | policy | k | sec | decoder | holdout_GAR | holdout_FAR | flip_red | diag_GAR | diag_FAR | wrong_key |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | all_768 | 768 | 32 | erasure_weighted | 0.203288 | 0.022436 | 0.000000 | nan | nan | 0.000000 |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | domain_stable_topk | 768 | 32 | erasure_weighted | 0.186198 | 0.018697 | 0.000000 | nan | nan | 0.000000 |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | balanced_stable_topk | 768 | 32 | erasure_weighted | 0.175944 | 0.020700 | 0.000000 | nan | nan | 0.000000 |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | diverse_stable_topk | 768 | 32 | erasure_weighted | 0.173503 | 0.018429 | 0.000000 | nan | nan | 0.000000 |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | stable_topk | 768 | 32 | erasure_weighted | 0.165690 | 0.016827 | 0.000000 | nan | nan | 0.000000 |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | stable_topk | 512 | 32 | erasure_weighted | 0.115723 | 0.006143 | 0.010904 | nan | nan | 0.000000 |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | balanced_stable_topk | 512 | 32 | erasure_weighted | 0.113607 | 0.008280 | 0.010733 | nan | nan | 0.000000 |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | diverse_stable_topk | 512 | 32 | erasure_weighted | 0.099772 | 0.005075 | -0.006295 | nan | nan | 0.000000 |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | domain_stable_topk | 512 | 32 | erasure_weighted | 0.097005 | 0.003606 | -0.001449 | nan | nan | 0.000000 |
| Week9I | I2_STABLEDG_SMALLCNN | WALSH_BINARY768 | all_768 | 768 | 32 | erasure_weighted | 0.095884 | 0.022066 | 0.000000 | nan | nan | 0.000000 |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | balanced_stable_topk | 384 | 32 | erasure_weighted | 0.090169 | 0.003339 | 0.018278 | nan | nan | 0.000000 |
| Week9I | I2_STABLEDG_SMALLCNN | WALSH_BINARY768 | diverse_stable_topk | 768 | 32 | erasure_weighted | 0.088052 | 0.019916 | 0.000000 | nan | nan | 0.000000 |
| Week9I | I2_STABLEDG_SMALLCNN | WALSH_BINARY768 | domain_stable_topk | 768 | 32 | erasure_weighted | 0.085141 | 0.018391 | 0.000000 | nan | nan | 0.000000 |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | stable_topk | 384 | 32 | erasure_weighted | 0.080729 | 0.003472 | 0.020910 | nan | nan | 0.000000 |

## Highest GAR Rows
| source | model | bit_source | policy | k | sec | decoder | holdout_GAR | holdout_FAR | diagnostic_only |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | all_768 | 768 | 32 | erasure_weighted | 0.203288 | 0.022436 | no |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | domain_stable_topk | 768 | 32 | erasure_weighted | 0.186198 | 0.018697 | no |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | balanced_stable_topk | 768 | 32 | erasure_weighted | 0.175944 | 0.020700 | no |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | diverse_stable_topk | 768 | 32 | erasure_weighted | 0.173503 | 0.018429 | no |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | stable_topk | 768 | 32 | erasure_weighted | 0.165690 | 0.016827 | no |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | stable_topk | 512 | 32 | erasure_weighted | 0.115723 | 0.006143 | no |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | balanced_stable_topk | 512 | 32 | erasure_weighted | 0.113607 | 0.008280 | no |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | diverse_stable_topk | 512 | 32 | erasure_weighted | 0.099772 | 0.005075 | no |
| Week9F | C0_SIMHASH_REPLAY | SIMHASH_RP768 | domain_stable_topk | 512 | 32 | erasure_weighted | 0.097005 | 0.003606 | no |
| Week9I | I2_STABLEDG_SMALLCNN | WALSH_BINARY768 | all_768 | 768 | 32 | erasure_weighted | 0.095884 | 0.022066 | no |

## Decision
- reliability_mask_main_positive_signal: False
- reliability_mask_auxiliary_signal: False
- can_independently_trigger_week11: False
- auxiliary_signal_requires_week10c_or_week10d: False
- best_guard: Week9F / C0_SIMHASH_REPLAY / all_768 / k=768 / erasure_weighted / sec=32
- best_guard_GAR/FAR: 0.203288 / 0.022436
- recommended_next_step: do_not_use_reliability_mask_as_main_lever

## Verification
- py_compile_passed: True
