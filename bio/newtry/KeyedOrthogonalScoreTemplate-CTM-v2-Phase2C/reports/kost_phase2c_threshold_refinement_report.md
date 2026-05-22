# KOST-CTM Phase2C Threshold Refinement Report

KOST Phase2C is diagnostic/frozen because previous final-reference results have been observed. Any formal deploy claim requires later frozen single-candidate confirm or fresh held-out protocol.

## Score Replay

| candidate | EER | allpairs | dev_threshold | final_opt_threshold | FAR_at_dev | FRR_at_dev | balanced | replay_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H2_KG_shuffle_q8 | 0.0642036 | 0.090158 | -3.88938 | -1.41613 | 0.000328407 | 0.961905 | 0.31642 | True |
| H3_KG_shuffle_q6 | 0.0655172 | 0.0908764 | -3.9042 | -1.4046 | 0.000164204 | 0.961905 | 0.316256 | True |
| B2_KG_shuffle_q6 | 0.0651888 | 0.0915589 | -3.87701 | -1.40982 | 0.000328407 | 0.961905 | 0.318719 | True |

## Split Shift

| candidate | dev_genuine_p95 | final_genuine_p95_ref | dev_impostor_p1 | final_impostor_p1_ref | threshold_gap | diagnosis |
| --- | --- | --- | --- | --- | --- | --- |
| H2_KG_shuffle_q8 | -4.44453 | -1.1418 | -1.13043 | -2.31811 | -2.47326 | dev_split_too_easy_for_genuine_tail; impostor-tail thresholds are a plausible frozen alternative |
| H3_KG_shuffle_q6 | -4.44475 | -1.13798 | -1.13201 | -2.31374 | -2.4996 | dev_split_too_easy_for_genuine_tail; impostor-tail thresholds are a plausible frozen alternative |
| B2_KG_shuffle_q6 | -4.44187 | -1.13501 | -1.12821 | -2.32769 | -2.46719 | dev_split_too_easy_for_genuine_tail; impostor-tail thresholds are a plausible frozen alternative |

## Protocol Registry

- primary protocol: `T4_dev_imp_far_0p010`
- diagnostic protocols: `15`
- registry before eval: `true`

## Primary Protocol Reference

| candidate | score_variant | threshold_protocol | threshold | final_far | final_frr | final_balanced_error | final_far_frr_gap | threshold_transfer_pass | primary_protocol |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H2_KG_shuffle_q8 | raw | T4_dev_imp_far_0p010 | -1.13043 | 0.0968801 | 0.052381 | 0.0746305 | 0.0444992 | False | True |
| H3_KG_shuffle_q6 | raw | T4_dev_imp_far_0p010 | -1.13201 | 0.0967159 | 0.052381 | 0.0745484 | 0.044335 | False | True |
| B2_KG_shuffle_q6 | raw | T4_dev_imp_far_0p010 | -1.12821 | 0.0963875 | 0.052381 | 0.0743842 | 0.0440066 | False | True |

## Passing Diagnostic Protocols

| candidate | score_variant | threshold_protocol | threshold | final_far | final_frr | final_balanced_error | final_far_frr_gap | threshold_transfer_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H2_KG_shuffle_q8 | z_norm | T11_znorm_imp_far_0p010 | -2.09746 | 0.072578 | 0.0714286 | 0.0720033 | 0.00114943 | True |
| H3_KG_shuffle_q6 | z_norm | T11_znorm_imp_far_0p010 | -2.09813 | 0.072578 | 0.0714286 | 0.0720033 | 0.00114943 | True |
| B2_KG_shuffle_q6 | z_norm | T11_znorm_imp_far_0p010 | -2.09758 | 0.0729064 | 0.0714286 | 0.0721675 | 0.00147783 | True |
| H3_KG_shuffle_q6 | raw | T1_dev_imp_far_0p001 | -1.42469 | 0.063711 | 0.0809524 | 0.0723317 | 0.0172414 | True |
| H3_KG_shuffle_q6 | raw | T2_dev_imp_far_0p002 | -1.34677 | 0.0737274 | 0.0714286 | 0.072578 | 0.00229885 | True |
| H2_KG_shuffle_q8 | raw | T2_dev_imp_far_0p002 | -1.34538 | 0.0738916 | 0.0714286 | 0.0726601 | 0.00246305 | True |
| B2_KG_shuffle_q6 | raw | T2_dev_imp_far_0p002 | -1.34146 | 0.0738916 | 0.0714286 | 0.0726601 | 0.00246305 | True |
| H2_KG_shuffle_q8 | raw | T1_dev_imp_far_0p001 | -1.42386 | 0.063711 | 0.0857143 | 0.0747126 | 0.0220033 | True |
| B2_KG_shuffle_q6 | raw | T1_dev_imp_far_0p001 | -1.42034 | 0.0642036 | 0.0857143 | 0.0749589 | 0.0215107 | True |

## Impostor Tail Thresholds

| candidate | protocol | threshold | target_far | dev_far | dev_frr | cal_val_gap |
| --- | --- | --- | --- | --- | --- | --- |
| H2_KG_shuffle_q8 | T1_dev_imp_far_0p001 | -1.42386 | 0.001 | 0.00100051 | 0 | 0.000309017 |
| H2_KG_shuffle_q8 | T2_dev_imp_far_0p002 | -1.34538 | 0.002 | 0.00200101 | 0 | 0.000283688 |
| H2_KG_shuffle_q8 | T3_dev_imp_far_0p005 | -1.23227 | 0.005 | 0.005 | 0 | 0.00206687 |
| H2_KG_shuffle_q8 | T4_dev_imp_far_0p010 | -1.13043 | 0.01 | 0.01 | 0 | 0.00411348 |
| H3_KG_shuffle_q6 | T1_dev_imp_far_0p001 | -1.42469 | 0.001 | 0.00100051 | 0 | 0.00026849 |
| H3_KG_shuffle_q6 | T2_dev_imp_far_0p002 | -1.34677 | 0.002 | 0.00200101 | 0 | 0.000303951 |
| H3_KG_shuffle_q6 | T3_dev_imp_far_0p005 | -1.23266 | 0.005 | 0.005 | 0 | 0.00215805 |
| H3_KG_shuffle_q6 | T4_dev_imp_far_0p010 | -1.13201 | 0.01 | 0.01 | 0 | 0.00416413 |
| B2_KG_shuffle_q6 | T1_dev_imp_far_0p001 | -1.42034 | 0.001 | 0.00100051 | 0 | 0.000227964 |
| B2_KG_shuffle_q6 | T2_dev_imp_far_0p002 | -1.34146 | 0.002 | 0.00200101 | 0 | 0.000334347 |
| B2_KG_shuffle_q6 | T3_dev_imp_far_0p005 | -1.22978 | 0.005 | 0.005 | 0 | 0.00225937 |
| B2_KG_shuffle_q6 | T4_dev_imp_far_0p010 | -1.12821 | 0.01 | 0.01 | 0 | 0.00409321 |

## Normalization

- cohort norm source: `calibration_validation_only`; final fit used: `False`
- quality norm source: `calibration_validation_only`; effective parameters: `2`; unstable: `False`

## Security Recheck

| candidate | score_variant | threshold_protocol | unknown_key_pass | stolen_key_sub7_pass | revocation_pass | leakage_improved | allpairs_guardrail_pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H2_KG_shuffle_q8 | raw | T4_dev_imp_far_0p010 | True | True | True | True | True |
| H2_KG_shuffle_q8 | z_norm | T11_znorm_imp_far_0p010 | True | True | True | True | True |
| H3_KG_shuffle_q6 | raw | T4_dev_imp_far_0p010 | True | True | True | True | True |
| H3_KG_shuffle_q6 | z_norm | T11_znorm_imp_far_0p010 | True | True | True | True | True |
| B2_KG_shuffle_q6 | raw | T4_dev_imp_far_0p010 | True | True | True | True | True |
| B2_KG_shuffle_q6 | z_norm | T11_znorm_imp_far_0p010 | True | True | True | True | True |

## Decision

- phase2c_primary_success: `False`
- phase2c_diagnostic_success: `True`
- best_protocol: `{'candidate': 'H2_KG_shuffle_q8', 'score_variant': 'z_norm', 'threshold_protocol': 'T11_znorm_imp_far_0p010', 'threshold': -2.097459635896624, 'final_balanced_error': 0.0720032840722496, 'final_far': 0.0725779967159277, 'final_frr': 0.0714285714285714, 'threshold_transfer_pass': True}`
- can_claim_deploy_ready_now: `False`
- recommended_next_phase: B. Diagnostic threshold protocol succeeds; freeze it and confirm, no deploy claim yet.
