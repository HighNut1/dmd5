# Week11D R1 Replay + R1b-A Report

## Scope / Safety
- training_run: True
- run scope: R1 replay hard gate + R1b-A Impostor-Guarded only
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- diagnostic_db1_final_used_for_decision: False
- candidate_selection_uses_dev_only: True
- execute_r1b_b_in_this_run: False
- allow_r2_pre_registration: False

## Baseline Comparison
- R0 GAR/FAR: 0.203288 / 0.022436
- R1 replay GAR/FAR: 0.455078 / 0.191506
- R1 replay impostor flip: 0.411964
- R1 replay effective rank: 47.522720
- R1 replay block accept delta vs R0: 0.169071

## R1b-A Candidate
- holdout GAR/FAR: 0.468099 / 0.209135
- DB1 final diagnostic GAR/FAR: 0.578869 / 0.198070
- wrong-key GAR: 0.000000
- primary no-key GAR: 0.000000
- genuine flip reduction vs R0: 0.243529
- impostor flip: 0.385218
- effective rank proxy: 47.337742
- mean abs offdiag bit corr: 0.200228
- impostor block accept delta vs R0: 0.186699
- worst-fold FAR: 0.265931

## Gate Decision
- r1ba_signal_grade: fail
- full_gate_fail_reasons: `["FAR_above_0.023", "impostor_flip_below_0.45", "block_accept_delta_above_0.02", "worst_fold_FAR_above_0.05"]`
- provisional_gate_fail_reasons: `["FAR_reduction_vs_R1_below_50pct", "impostor_flip_below_0.44"]`
- allow_confirmatory_seed: False
- recommend_week11e_r1b_b_plan: False

## Sampler Audit
| fold | margin | hard limited anchors | quota violations | max endpoint share |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.420000 | 0 | 0 | 0.134766 |
| 1 | 0.420000 | 0 | 0 | 0.126953 |
| 2 | 0.420000 | 0 | 0 | 0.122070 |

## Training Log
| fold | step | loss | L_same | L_imp_rand | L_imp_hard | L_var | L_cov |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 0.390047 | 0.401177 | 0.000170 | 0.000138 | 0.140145 | 0.000171 |
| 0 | 200 | 0.096108 | 0.017557 | 0.006160 | 0.006464 | 0.000423 | 0.107966 |
| 0 | 400 | 0.082522 | 0.009318 | 0.005703 | 0.005779 | 0.000394 | 0.108962 |
| 0 | 800 | 0.078663 | 0.007764 | 0.005239 | 0.006515 | 0.000399 | 0.109140 |
| 1 | 1 | 0.396222 | 0.413853 | 0.000034 | 0.000038 | 0.137709 | 0.000200 |
| 1 | 200 | 0.096020 | 0.020002 | 0.003289 | 0.008341 | 0.000057 | 0.134855 |
| 1 | 400 | 0.082198 | 0.011275 | 0.003892 | 0.006773 | 0.000054 | 0.135936 |
| 1 | 800 | 0.076356 | 0.008641 | 0.003499 | 0.006560 | 0.000055 | 0.136127 |
| 2 | 1 | 0.392336 | 0.406673 | 0.000080 | 0.000083 | 0.133017 | 0.000209 |
| 2 | 200 | 0.091653 | 0.014837 | 0.004668 | 0.006842 | 0.000197 | 0.098863 |
| 2 | 400 | 0.078995 | 0.009042 | 0.004145 | 0.005959 | 0.000195 | 0.100465 |
| 2 | 800 | 0.074827 | 0.007725 | 0.004829 | 0.005490 | 0.000193 | 0.100634 |

- R1b-B, A+B, block-level surrogate, R2/R3/R4, teacher branch, DB2, and DB1-final selection were not run.
- DB1 final appears only in diagnostic fields and does not affect gates.
