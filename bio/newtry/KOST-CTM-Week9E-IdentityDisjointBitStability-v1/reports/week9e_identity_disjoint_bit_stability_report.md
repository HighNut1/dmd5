# Week9E Identity-Disjoint Bit-Stability Report

## Scope / Safety
- training_run: True
- training_scope: linear_head_on_frozen_A2_prebinary_z_train_identities_only
- backbone_training: False
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- old_directories_modified: False
- external_download: False
- deploy_ready_claim: False
- fresh_validation_claim: False

## Registered Heads
| head | training | steps | final_loss | checkpoint |
| --- | --- | ---: | ---: | --- |
| G0_SIMHASH_REPLAY | False | 0 | 0.000000 | newtry/KOST-CTM-Week9E-IdentityDisjointBitStability-v1/checkpoints/G0_SIMHASH_REPLAY.npz |
| G1_IDREG_HEAD | True | 800 | 0.178725 | newtry/KOST-CTM-Week9E-IdentityDisjointBitStability-v1/checkpoints/G1_IDREG_HEAD.npz |
| G2_CONSERVATIVE_IDREG_HEAD | True | 800 | 0.051492 | newtry/KOST-CTM-Week9E-IdentityDisjointBitStability-v1/checkpoints/G2_CONSERVATIVE_IDREG_HEAD.npz |
| G3_BALANCED_IDREG_HEAD | True | 800 | 0.112434 | newtry/KOST-CTM-Week9E-IdentityDisjointBitStability-v1/checkpoints/G3_BALANCED_IDREG_HEAD.npz |

## Bit Stability
| head | train_flip | holdout_flip | diag_flip | holdout_impostor_flip | holdout_balance | holdout_domain_drift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G0_SIMHASH_REPLAY | 0.399810 | 0.382895 | 0.361163 | 0.465670 | 0.133934 | 0.182875 |
| G3_BALANCED_IDREG_HEAD | 0.005454 | 0.393334 | 0.326954 | 0.501121 | 0.097050 | 0.194322 |
| G1_IDREG_HEAD | 0.018444 | 0.400573 | 0.323199 | 0.509016 | 0.092403 | 0.170058 |
| G2_CONSERVATIVE_IDREG_HEAD | 0.031649 | 0.402219 | 0.359383 | 0.497538 | 0.090431 | 0.187785 |

## Identity-Disjoint Eval
| head | decoder | sec | holdout_GAR | holdout_FAR | holdout_bal | diag_GAR | diag_FAR | wrong_key | strict_holdout |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| G0_SIMHASH_REPLAY | weighted_majority | 32 | 0.250413 | 0.045037 | 0.397312 | 0.300893 | 0.061859 | 0.000000 | False |
| G3_BALANCED_IDREG_HEAD | weighted_majority | 32 | 0.244637 | 0.036458 | 0.395911 | 0.443750 | 0.087600 | 0.000000 | False |
| G1_IDREG_HEAD | weighted_majority | 32 | 0.238449 | 0.035846 | 0.398698 | 0.458929 | 0.097155 | 0.000000 | False |
| G0_SIMHASH_REPLAY | majority | 32 | 0.221122 | 0.032782 | 0.405830 | 0.246429 | 0.046294 | 0.000000 | False |
| G3_BALANCED_IDREG_HEAD | majority | 32 | 0.220710 | 0.026348 | 0.402819 | 0.412500 | 0.070252 | 0.000000 | False |
| G1_IDREG_HEAD | majority | 32 | 0.215759 | 0.024203 | 0.404222 | 0.415179 | 0.077344 | 0.000000 | False |
| G2_CONSERVATIVE_IDREG_HEAD | weighted_majority | 32 | 0.209158 | 0.027880 | 0.409361 | 0.327679 | 0.048217 | 0.000000 | False |
| G2_CONSERVATIVE_IDREG_HEAD | majority | 32 | 0.186469 | 0.020833 | 0.417182 | 0.291071 | 0.036779 | 0.000000 | False |
| G3_BALANCED_IDREG_HEAD | erasure_weighted | 32 | 0.183581 | 0.018382 | 0.417401 | 0.355357 | 0.055068 | 0.000000 | False |
| G1_IDREG_HEAD | erasure_weighted | 32 | 0.177805 | 0.023284 | 0.422740 | 0.347321 | 0.065044 | 0.000000 | False |
| G2_CONSERVATIVE_IDREG_HEAD | erasure_weighted | 32 | 0.165842 | 0.008885 | 0.421522 | 0.232143 | 0.025521 | 0.000000 | False |
| G0_SIMHASH_REPLAY | erasure_weighted | 32 | 0.159653 | 0.021446 | 0.430896 | 0.199107 | 0.031871 | 0.000000 | False |
| G1_IDREG_HEAD | weighted_majority | 48 | 0.153053 | 0.014706 | 0.430827 | 0.307143 | 0.045954 | 0.000000 | False |
| G3_BALANCED_IDREG_HEAD | weighted_majority | 48 | 0.146452 | 0.011642 | 0.432595 | 0.306250 | 0.036478 | 0.000000 | False |

## Decision
- week9b_best_dev_GAR/FAR: 0.204427 / 0.022874
- week9d_best_dev_GAR/FAR: 0.951497 / 0.018092
- best_head: G2_CONSERVATIVE_IDREG_HEAD
- best_decoder: majority
- best_security_bits: 32
- best_holdout_GAR/FAR: 0.186469 / 0.020833
- best_diag_GAR/FAR_diagnostic_only: 0.291071 / 0.036779
- best_trained_head: G2_CONSERVATIVE_IDREG_HEAD
- best_trained_holdout_GAR/FAR: 0.186469 / 0.020833
- trained_head_improved_over_week9b_at_far_guardrail: False
- diagnostic_generalization_warning: False
- candidate_ready_for_privacy_audit: False
- candidate_ready_for_freeze: False
- candidate_ready_for_db2: False
- recommended_next_step: increase_identity_disjoint_data_or_regularization_before_privacy_audit

## Verification
- py_compile_passed: True
