# Week9D Bit-Stability Head Report

## Scope / Safety
- training_run: True
- training_scope: linear_head_on_frozen_A2_prebinary_z_only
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
| H0_SIMHASH_REPLAY | False | 0 | 0.000000 | newtry/KOST-CTM-Week9D-BitStabilityHead-v1/checkpoints/H0_SIMHASH_REPLAY.npz |
| H1_STABILITY_HEAD | True | 800 | 0.355464 | newtry/KOST-CTM-Week9D-BitStabilityHead-v1/checkpoints/H1_STABILITY_HEAD.npz |
| H2_BALANCED_STABILITY_HEAD | True | 800 | 0.278291 | newtry/KOST-CTM-Week9D-BitStabilityHead-v1/checkpoints/H2_BALANCED_STABILITY_HEAD.npz |
| H3_STRONG_STABILITY_HEAD | True | 800 | 0.410985 | newtry/KOST-CTM-Week9D-BitStabilityHead-v1/checkpoints/H3_STRONG_STABILITY_HEAD.npz |

## Bit Stability
| head | dev_genuine_flip | dev_impostor_flip | diag_genuine_flip | balance_error | domain_drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| H3_STRONG_STABILITY_HEAD | 0.046861 | 0.502529 | 0.295079 | 0.093713 | 0.239661 |
| H2_BALANCED_STABILITY_HEAD | 0.049069 | 0.521773 | 0.313940 | 0.115604 | 0.120983 |
| H1_STABILITY_HEAD | 0.065704 | 0.491590 | 0.302752 | 0.103210 | 0.235869 |
| H0_SIMHASH_REPLAY | 0.400864 | 0.490773 | 0.369059 | 0.039005 | 0.175982 |

## Secure Template Eval
| head | decoder | sec | dev_GAR | dev_FAR | dev_balanced | diag_GAR | diag_FAR | wrong_key | strict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| H2_BALANCED_STABILITY_HEAD | weighted_majority | 32 | 0.957194 | 0.096735 | 0.069770 | 0.500893 | 0.135777 | 0.000000 | False |
| H2_BALANCED_STABILITY_HEAD | erasure_weighted | 32 | 0.954102 | 0.089486 | 0.067692 | 0.432143 | 0.117849 | 0.000000 | False |
| H1_STABILITY_HEAD | weighted_majority | 32 | 0.953776 | 0.102948 | 0.074586 | 0.510714 | 0.151623 | 0.000000 | False |
| H1_STABILITY_HEAD | erasure_weighted | 32 | 0.952311 | 0.027565 | 0.037627 | 0.433929 | 0.125721 | 0.000000 | False |
| H3_STRONG_STABILITY_HEAD | erasure_weighted | 48 | 0.951497 | 0.018092 | 0.033297 | 0.313393 | 0.091326 | 0.000000 | True |
| H3_STRONG_STABILITY_HEAD | erasure_weighted | 32 | 0.949056 | 0.098867 | 0.074905 | 0.489286 | 0.158894 | 0.000000 | False |
| H2_BALANCED_STABILITY_HEAD | erasure_weighted | 48 | 0.947754 | 0.074044 | 0.063145 | 0.271429 | 0.056751 | 0.000000 | False |
| H1_STABILITY_HEAD | weighted_majority | 48 | 0.945638 | 0.080227 | 0.067294 | 0.364286 | 0.084235 | 0.000000 | False |
| H1_STABILITY_HEAD | erasure_weighted | 48 | 0.943848 | 0.011726 | 0.033939 | 0.276786 | 0.063001 | 0.000000 | True |
| H3_STRONG_STABILITY_HEAD | erasure_weighted | 64 | 0.941406 | 0.012000 | 0.035297 | 0.243750 | 0.060296 | 0.000000 | True |
| H2_BALANCED_STABILITY_HEAD | erasure_weighted | 64 | 0.940755 | 0.006762 | 0.033003 | 0.176786 | 0.029407 | 0.000000 | True |
| H1_STABILITY_HEAD | erasure_weighted | 64 | 0.934896 | 0.008315 | 0.036710 | 0.172321 | 0.032332 | 0.000000 | True |
| H1_STABILITY_HEAD | weighted_majority | 64 | 0.921387 | 0.073739 | 0.076176 | 0.233929 | 0.046875 | 0.000000 | False |
| H3_STRONG_STABILITY_HEAD | weighted_majority | 32 | 0.921387 | 0.108492 | 0.093552 | 0.563393 | 0.183153 | 0.000000 | False |

## Decision
- week9b_best_dev_GAR/FAR: 0.204427 / 0.022874
- best_head: H3_STRONG_STABILITY_HEAD
- best_decoder: erasure_weighted
- best_security_bits: 48
- best_dev_GAR/FAR: 0.951497 / 0.018092
- best_diag_GAR/FAR_diagnostic_only: 0.313393 / 0.091326
- best_trained_head: H3_STRONG_STABILITY_HEAD
- best_trained_dev_GAR/FAR: 0.951497 / 0.018092
- trained_head_improved_over_week9b_at_far_guardrail: True
- diagnostic_generalization_warning: True
- any_strict_security_pass: True
- candidate_ready_for_freeze: False
- candidate_ready_for_db2: False
- recommended_next_step: fix_identity_disjoint_generalization_gap_before_privacy_audit_or_db2

## Verification
- py_compile_passed: True
