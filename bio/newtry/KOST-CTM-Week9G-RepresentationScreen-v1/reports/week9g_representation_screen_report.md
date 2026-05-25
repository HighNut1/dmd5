# Week9G Representation Screen Report

## Scope / Safety
- training_run: False
- training_scope: none_existing_week7a_embeddings_only
- backbone_training: False
- fold_count: 3
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- old_directories_modified: False
- external_download: False
- deploy_ready_claim: False
- fresh_validation_claim: False

## Representation Inventory
| representation | current_images | db1_inner_images | db1_final_images |
| --- | ---: | ---: | ---: |
| G0_REPLAY | 240 | 144 | 320 |
| G1_RMDG_BASE | 240 | 144 | 320 |
| G2_RMDG_DG | 240 | 144 | 320 |
| G3_RMDG_ENH | 240 | 144 | 320 |

## Bit Stability
| representation | bit_source | train_flip | holdout_flip | diag_flip |
| --- | --- | ---: | ---: | ---: |
| G1_RMDG_BASE | SIMHASH_RP768 | 0.367836 | 0.333614 | 0.338715 |
| G1_RMDG_BASE | WALSH_BINARY768 | 0.368955 | 0.337677 | 0.337997 |
| G3_RMDG_ENH | SIMHASH_RP768 | 0.365626 | 0.338068 | 0.280438 |
| G3_RMDG_ENH | WALSH_BINARY768 | 0.368735 | 0.341241 | 0.286218 |
| G2_RMDG_DG | WALSH_BINARY768 | 0.372483 | 0.356316 | 0.312608 |
| G2_RMDG_DG | SIMHASH_RP768 | 0.372261 | 0.356985 | 0.313493 |
| G0_REPLAY | SIMHASH_RP768 | 0.410611 | 0.376843 | 0.365385 |
| G0_REPLAY | WALSH_BINARY768 | 0.410076 | 0.378612 | 0.367211 |

## CV Eval
| representation | bit_source | decoder | sec | holdout_GAR | holdout_FAR | holdout_bal | diag_GAR | diag_FAR | wrong_key | gar_std | far_std |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1_RMDG_BASE | SIMHASH_RP768 | weighted_majority | 32 | 0.453125 | 0.175881 | 0.361378 | 0.369643 | 0.054541 | 0.000000 | 0.180713 | 0.131441 |
| G1_RMDG_BASE | WALSH_BINARY768 | weighted_majority | 32 | 0.427246 | 0.158253 | 0.365504 | 0.363690 | 0.052638 | 0.000000 | 0.161226 | 0.108985 |
| G1_RMDG_BASE | SIMHASH_RP768 | majority | 32 | 0.405273 | 0.145967 | 0.370347 | 0.319940 | 0.038769 | 0.000000 | 0.170239 | 0.114551 |
| G1_RMDG_BASE | WALSH_BINARY768 | majority | 32 | 0.382650 | 0.129541 | 0.373445 | 0.310119 | 0.036899 | 0.000000 | 0.159492 | 0.096730 |
| G3_RMDG_ENH | SIMHASH_RP768 | weighted_majority | 32 | 0.361165 | 0.165865 | 0.402350 | 0.605952 | 0.352577 | 0.000000 | 0.100035 | 0.044165 |
| G2_RMDG_DG | SIMHASH_RP768 | weighted_majority | 32 | 0.355306 | 0.160123 | 0.402408 | 0.479167 | 0.226182 | 0.000000 | 0.040579 | 0.038815 |
| G2_RMDG_DG | WALSH_BINARY768 | weighted_majority | 32 | 0.349772 | 0.161859 | 0.406043 | 0.496726 | 0.238929 | 0.000000 | 0.006965 | 0.025225 |
| G3_RMDG_ENH | WALSH_BINARY768 | weighted_majority | 32 | 0.342285 | 0.154915 | 0.406315 | 0.572619 | 0.291934 | 0.000000 | 0.067238 | 0.041875 |
| G1_RMDG_BASE | SIMHASH_RP768 | erasure_weighted | 32 | 0.330078 | 0.108307 | 0.389114 | 0.266369 | 0.030449 | 0.000000 | 0.146718 | 0.083015 |
| G1_RMDG_BASE | WALSH_BINARY768 | erasure_weighted | 32 | 0.310872 | 0.091747 | 0.390437 | 0.249107 | 0.029754 | 0.000000 | 0.124062 | 0.061386 |
| G2_RMDG_DG | WALSH_BINARY768 | majority | 32 | 0.299805 | 0.108574 | 0.404385 | 0.414286 | 0.162133 | 0.000000 | 0.012129 | 0.020309 |
| G3_RMDG_ENH | SIMHASH_RP768 | majority | 32 | 0.298665 | 0.115919 | 0.408627 | 0.513690 | 0.242849 | 0.000000 | 0.083637 | 0.032847 |
| G2_RMDG_DG | SIMHASH_RP768 | majority | 32 | 0.298340 | 0.108974 | 0.405317 | 0.388095 | 0.147102 | 0.000000 | 0.045072 | 0.030604 |
| G3_RMDG_ENH | WALSH_BINARY768 | majority | 32 | 0.282552 | 0.104701 | 0.411074 | 0.480655 | 0.191840 | 0.000000 | 0.049680 | 0.028754 |
| G3_RMDG_ENH | SIMHASH_RP768 | erasure_weighted | 32 | 0.282064 | 0.129808 | 0.423872 | 0.562798 | 0.338321 | 0.000000 | 0.073855 | 0.041891 |
| G0_REPLAY | SIMHASH_RP768 | weighted_majority | 32 | 0.277018 | 0.110710 | 0.416846 | 0.286905 | 0.050621 | 0.000000 | 0.087757 | 0.061238 |

## Decision
- week9b_best_dev_GAR/FAR: 0.204427 / 0.022874
- week9f_best_cv_holdout_GAR/FAR: 0.203288 / 0.022436
- best_representation: G2_RMDG_DG
- best_bit_source: WALSH_BINARY768
- best_decoder: weighted_majority
- best_security_bits: 64
- best_cv_holdout_GAR/FAR: 0.141439 / 0.022837
- best_cv_diag_GAR/FAR_diagnostic_only: 0.199702 / 0.044658
- representation_improved_over_week9b_at_far_guardrail: False
- diagnostic_generalization_warning: False
- candidate_ready_for_privacy_audit: False
- candidate_ready_for_freeze: False
- candidate_ready_for_db2: False
- recommended_next_step: expand_identity_disjoint_data_or_train_fingerprint_specific_representation

## Verification
- py_compile_passed: True
