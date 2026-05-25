# Final Method Lock

This document freezes the submission-version method. It is a protocol record, not a new experiment.

## Frozen Method

| Field | Locked value |
| --- | --- |
| method_name | KOST-KG-H2-zNorm-T11 |
| base_candidate | H2_hadamard_q8_m768 |
| final_candidate | H2_KG_shuffle_q8 |
| score_variant | z_norm |
| threshold_protocol | T11_znorm_imp_far_0p010 |
| threshold | -2.097459635896624 |
| target_far | 0.01 |
| cohort_source | calibration+validation only |
| storage_wrapper | key_gated_shuffle_sign |
| q_bits | 8 |
| transform | hadamard |
| M | 768 |

## Canonical Current-Protocol Metrics

| Metric | Locked value |
| --- | --- |
| reference_EER | 0.0642036125 |
| allpairs | 0.090158046 |
| final_FAR | 0.0725779967 |
| final_FRR | 0.0714285714 |
| balanced | 0.0720032841 |
| unknown_pass | True |
| stolen_sub7 | True |
| revocation_pass | True |
| leakage_improved | True |
| no_key_NN_top1 | 0.033333 |
| threshold_transfer_pass | True |

## Claim Status

- current_protocol_success: true
- paper_ready: true
- deploy_claim_ready: false
- fresh_validation_required: true

## Lock Rules

| Rule | Locked value |
| --- | --- |
| no_new_candidate | True |
| no_new_score_variant | True |
| no_new_threshold_protocol | True |
| no_threshold_change | True |
| no_z_norm_change | True |
| no_cohort_change | True |
| no_final_test_tuning | True |

No new candidate, score variant, threshold protocol, threshold value, z_norm cohort, or final-test tuning is permitted under this freeze.
