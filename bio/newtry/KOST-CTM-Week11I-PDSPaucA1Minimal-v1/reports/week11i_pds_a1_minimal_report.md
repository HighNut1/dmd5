# Week11I PDS-A1 Minimal Training Report

## Scope / Safety
- training_run: True
- training_scope: PDS-A1 minimal decoder-aware head only
- PDS-A1 is not R1b continuation and not R2/R3/R4.
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- diagnostic_db1_final_used_for_decision: False
- candidate_selection_uses_dev_only: True
- allow_pds_a2_auxiliary_spec: False
- allow_r2_pre_registration: False

## Candidate
- holdout GAR/FAR: 0.369466 / 0.150107
- DB1 final diagnostic GAR/FAR: 0.288690 / 0.078232
- wrong-key GAR: 0.000000
- primary no-key GAR: 0.000000
- impostor flip: 0.288163
- genuine flip reduction vs R0: 0.329053
- effective rank proxy: 17.333683
- mean abs offdiag bit corr: 0.291733
- block accept delta vs R0: 0.127671
- chunk distance < 0.20 rate: 0.527903
- post-train holdout surrogate ECE: 0.042270
- surrogate_calibration_degraded: False

## Gate Decision
- pds_a1_signal_grade: fail
- full_gate_fail_reasons: `["FAR_above_0.03", "impostor_flip_below_0.45", "effective_rank_below_24", "bit_corr_above_0.22", "worst_fold_FAR_above_0.05", "block_accept_delta_above_0.02"]`
- mechanism_gate_fail_reasons: `["FAR_reduction_vs_R1bB_below_40pct", "FAR_reduction_vs_R1bA_below_60pct", "impostor_flip_below_0.43", "block_accept_delta_above_0.05", "chunk_lt_0.20_rate_above_0.04"]`
- recommended_next_action: PDS_A1_failure_attribution_or_paper_pack

## XBM Audit
| fold | memory size | score max | stores logits | stores bits/templates/helper |
| ---: | ---: | ---: | --- | --- |
| 0 | 8192 | 1.812909 | False | False |
| 1 | 8192 | 1.677452 | False | False |
| 2 | 8192 | 2.185347 | False | False |

## Training Log
| fold | step | loss | L_pd_bce | L_pAUC | L_xbm | lambda_same | L_same |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 1.799200 | 1.076852 | 0.999531 | 0.977384 | 0.020000 | 0.401455 |
| 0 | 200 | 0.017722 | 0.005027 | 0.000107 | 0.000039 | 0.020000 | 0.087692 |
| 0 | 600 | 0.009412 | 0.002176 | 0.000013 | 0.000009 | 0.200000 | 0.010831 |
| 0 | 1000 | 0.010732 | 0.002482 | 0.000016 | 0.000013 | 0.450000 | 0.007392 |
| 1 | 1 | 2.348016 | 1.431517 | 1.280122 | 1.251550 | 0.020000 | 0.414460 |
| 1 | 200 | 0.023774 | 0.006988 | 0.000214 | 0.000272 | 0.020000 | 0.102965 |
| 1 | 600 | 0.010738 | 0.001941 | 0.000008 | 0.000007 | 0.200000 | 0.014030 |
| 1 | 1000 | 0.010908 | 0.001728 | 0.000008 | 0.000005 | 0.450000 | 0.008069 |
| 2 | 1 | 2.036557 | 1.230281 | 1.121014 | 1.096069 | 0.020000 | 0.407830 |
| 2 | 200 | 0.029377 | 0.009705 | 0.000254 | 0.000240 | 0.020000 | 0.121812 |
| 2 | 600 | 0.012581 | 0.002375 | 0.000014 | 0.000017 | 0.200000 | 0.011752 |
| 2 | 1000 | 0.012935 | 0.002318 | 0.000013 | 0.000012 | 0.450000 | 0.007193 |

- PDS-A2, R2/R3/R4, DB2, joint decoder design, new ECC, teacher branch, helper metadata, raw bits, protected templates, and DB1-final selection were not run.
- DB1 final appears only in diagnostic fields and does not affect gates.
