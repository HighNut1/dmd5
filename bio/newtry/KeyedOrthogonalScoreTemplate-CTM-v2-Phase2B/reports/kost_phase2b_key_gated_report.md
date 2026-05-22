# KOST-CTM Phase2B Key-Gated Storage Report

KOST Phase2B is diagnostic/frozen because previous final-reference results have been observed. Any formal deploy claim requires later frozen confirm or fresh held-out protocol.

## Frozen Registry

| candidate | base | wrapper | dropout_rate | q_bits | frozen |
| --- | --- | --- | --- | --- | --- |
| H2_v1_reference | H2_hadamard_q8_m768 | none_reference | 0 | 8 | True |
| H3_v1_reference | H3_hadamard_q6_m768 | none_reference | 0 | 6 | True |
| B2_v1_reference | B2_block32_orthogonal_q6_m768 | none_reference | 0 | 6 | True |
| H2_KG_shuffle_q8 | H2_hadamard_q8_m768 | key_gated_shuffle_sign | 0 | 8 | True |
| H3_KG_shuffle_q6 | H3_hadamard_q6_m768 | key_gated_shuffle_sign | 0 | 6 | True |
| B2_KG_shuffle_q6 | B2_block32_orthogonal_q6_m768 | key_gated_shuffle_sign | 0 | 6 | True |
| H2_KG_drop10_q8 | H2_hadamard_q8_m768 | key_gated_shuffle_sign | 0.1 | 8 | True |
| H3_KG_drop10_q6 | H3_hadamard_q6_m768 | key_gated_shuffle_sign | 0.1 | 6 | True |
| B2_KG_drop10_q6 | B2_block32_orthogonal_q6_m768 | key_gated_shuffle_sign | 0.1 | 6 | True |

## Key-Gated Storage Selftest

- correct unwrap MAE: `0.0`
- wrong unwrap MAE: `49.368699359893796`
- direct stored-order NN: `0.03333333333333333`
- correct canonical NN: `1.0`
- selftest pass: `True`

## Correct-Key Equivalence

| candidate | v1_EER | KG_EER | EER_diff | score_MAE | allpairs_diff | equivalence_pass |
| --- | --- | --- | --- | --- | --- | --- |
| H2_KG_shuffle_q8 | 0.0642036 | 0.0642036 | 0 | 7.04904e-19 | 0 | True |
| H3_KG_shuffle_q6 | 0.0655172 | 0.0655172 | 0 | 4.93432e-19 | 0 | True |
| B2_KG_shuffle_q6 | 0.0651888 | 0.0651888 | 0 | 1.23358e-18 | 0 | True |
| H2_KG_drop10_q8 | 0.0642036 | 0.0714286 | 0.00722496 | 0.00348659 | 0.00032071 | False |
| H3_KG_drop10_q6 | 0.0655172 | 0.0714286 | 0.00591133 | 0.00348659 | -0.000397681 | False |
| B2_KG_drop10_q6 | 0.0651888 | 0.0714286 | 0.00623974 | 0.00348659 | -0.00108015 | False |

## Unknown-Key Evaluation

| candidate | wrong_user_key | wrong_version_key | wrong_component_key | no_key_stored_order | strict_reject_FAR | key_check_fail_rate | unknown_key_pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H2_KG_shuffle_q8 | 0.513957 | 0.513957 | 0.543957 | 0.485714 | 0 | 1 | True |
| H3_KG_shuffle_q6 | 0.495156 | 0.495156 | 0.525156 | 0.462069 | 0 | 1 | True |
| B2_KG_shuffle_q6 | 0.494253 | 0.494253 | 0.524253 | 0.504351 | 0 | 1 | True |
| H2_KG_drop10_q8 | 0.510509 | 0.510509 | 0.540509 | 0.509524 | 0 | 1 | True |
| H3_KG_drop10_q6 | 0.471429 | 0.471429 | 0.501429 | 0.494417 | 0 | 1 | True |
| B2_KG_drop10_q6 | 0.480788 | 0.480788 | 0.510788 | 0.495238 | 0 | 1 | True |

## Leakage Evaluation

| candidate | v1_NN_top1 | KG_no_key_NN_top1 | KG_wrong_key_NN_top1 | soft_only_NN | ternary_only_NN | active_only_NN | leakage_improved | leakage_flag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H2_KG_shuffle_q8 | 1 | 0.0333333 | 0.025 | 0.0291667 | 0.0291667 | 0.0333333 | True | no_key_leakage_improved_with_key_invertibility_risk |
| H3_KG_shuffle_q6 | 1 | 0.0333333 | 0.05 | 0.0375 | 0.0333333 | 0.025 | True | no_key_leakage_improved_with_key_invertibility_risk |
| B2_KG_shuffle_q6 | 1 | 0.0208333 | 0.0166667 | 0.0291667 | 0.0291667 | 0.0333333 | True | no_key_leakage_improved_with_key_invertibility_risk |
| H2_KG_drop10_q8 | 1 | 0.0458333 | 0.0375 | 0.0416667 | 0.0291667 | 0.0416667 | True | no_key_leakage_improved_with_key_invertibility_risk |
| H3_KG_drop10_q6 | 1 | 0.025 | 0.0208333 | 0.0375 | 0.025 | 0.0333333 | True | no_key_leakage_improved_with_key_invertibility_risk |
| B2_KG_drop10_q6 | 1 | 0.0375 | 0.0291667 | 0.0291667 | 0.025 | 0.0291667 | True | no_key_leakage_improved_with_key_invertibility_risk |

## Stolen-Key / Revocation

| candidate | stolen_key_EER | stolen_key_sub7_pass | revocation | revocation_pass | linkability_EER |
| --- | --- | --- | --- | --- | --- |
| H2_KG_shuffle_q8 | 0.0642036 | True | 0.584914 | True | 0.529167 |
| H3_KG_shuffle_q6 | 0.0655172 | True | 0.58997 | True | 0.529167 |
| B2_KG_shuffle_q6 | 0.0651888 | True | 0.569153 | True | 0.533333 |
| H2_KG_drop10_q8 | 0.0714286 | False | 0.569914 | True | 0.544167 |
| H3_KG_drop10_q6 | 0.0714286 | False | 0.57497 | True | 0.544167 |
| B2_KG_drop10_q6 | 0.0714286 | False | 0.554153 | True | 0.548333 |

## Threshold Transfer

| candidate | dev_threshold | final_optimal_threshold | FAR_at_dev | FRR_at_dev | balanced_error | threshold_transfer_pass |
| --- | --- | --- | --- | --- | --- | --- |
| H2_KG_shuffle_q8 | -3.88938 | -1.41613 | 0.000328407 | 0.961905 | 0.31642 | False |
| H3_KG_shuffle_q6 | -3.9042 | -1.4046 | 0.000164204 | 0.961905 | 0.316256 | False |
| B2_KG_shuffle_q6 | -3.87701 | -1.40982 | 0.000328407 | 0.961905 | 0.318719 | False |
| H2_KG_drop10_q8 | -3.87078 | -1.36395 | 0.000328407 | 0.961905 | 0.481117 | False |
| H3_KG_drop10_q6 | -3.88583 | -1.36696 | 0.000328407 | 0.961905 | 0.481117 | False |
| B2_KG_drop10_q6 | -3.85841 | -1.35973 | 0.000328407 | 0.961905 | 0.481117 | False |

## Dropout Ablation

| candidate | dropout | EER | allpairs | unknown | leakage | revocation | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H2_KG_drop10_q8 | 0.1 | 0.0714286 | 0.0904788 | 0 | 0.0458333 | 0.569914 | diagnostic_only_pre_registered_drop10 |
| H3_KG_drop10_q6 | 0.1 | 0.0714286 | 0.0904788 | 0 | 0.025 | 0.57497 | diagnostic_only_pre_registered_drop10 |
| B2_KG_drop10_q6 | 0.1 | 0.0714286 | 0.0904788 | 0 | 0.0375 | 0.554153 | diagnostic_only_pre_registered_drop10 |

## Decision

- key_gated_success: `True`
- phase2b_partial_success: `True`
- phase2b_strong_success: `False`
- best_candidate: `H2_KG_shuffle_q8`
- remaining_blocker: `threshold transfer remains unresolved`
- recommended_next_phase: A. Proceed to Phase2C threshold refinement.
