# Week11G R1b-B Geometry-Locked Diagnostic Execution Report

## Scope / Safety
- training_run: True
- training_scope: R1b-B Geometry-Locked head only
- backbone_training: False
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- diagnostic_db1_final_used_for_decision: False
- candidate_selection_uses_dev_only: True
- allow_r2_pre_registration: False
- allow_block_level_surrogate: False
- allow_chunk_loss: False
- allow_protected_domain_hard_sampler: False

## Baseline Comparison
- R0 GAR/FAR: 0.203288 / 0.022436
- R1 replay GAR/FAR: 0.455078 / 0.191506
- R1b-A replay GAR/FAR: 0.468099 / 0.209135

## R1b-B Candidate
- holdout GAR/FAR: 0.354980 / 0.142762
- DB1 final diagnostic GAR/FAR: 0.523214 / 0.161558
- wrong-key GAR: 0.000000
- primary no-key GAR: 0.000000
- genuine flip reduction vs R0: 0.165310
- impostor flip: 0.411895
- effective rank proxy: 55.807899
- mean abs offdiag bit corr: 0.163226
- impostor block accept delta vs R0: 0.120326
- impostor block accept delta vs R1b-A: -0.066373
- worst-fold FAR: 0.149203
- pairwise geometry drift reduced vs R1b-A: True

## Gate Decision
- r1bb_signal_grade: fail
- mechanism_signal_strength: none
- mechanism_signal_weak_reason: 
- full_gate_fail_reasons: `["FAR_above_required", "impostor_flip_below_required", "worst_fold_FAR_above_required", "block_accept_delta_above_full_gate"]`
- mechanism_gate_fail_reasons: `["FAR_reduction_vs_R1bA_below_required", "impostor_flip_below_required"]`
- allow_confirmatory_seed: False
- recommend_r1bc_block_chunk_spec: False
- recommend_stop_head_side_line: True

## Relation Cache
| fold | source | fallback | reason | margin |
| ---: | --- | --- | --- | ---: |
| 0 | R0_C0_logits | False |  | 0.420000 |
| 1 | R0_C0_logits | False |  | 0.420000 |
| 2 | R0_C0_logits | False |  | 0.420000 |

## Training Log
| fold | step | lambda_same | loss | L_same | L_imp_rand | L_RKD_distance | L_geom |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 0.050000 | 0.050068 | 0.400325 | 0.000079 | 0.005209 | 0.006842 |
| 0 | 200 | 0.050000 | 0.016826 | 0.217632 | 0.000235 | 0.001352 | 0.001101 |
| 0 | 400 | 0.250000 | 0.038489 | 0.103872 | 0.001695 | 0.004693 | 0.005261 |
| 0 | 800 | 0.700000 | 0.043781 | 0.040346 | 0.004959 | 0.005832 | 0.002045 |
| 1 | 1 | 0.050000 | 0.047229 | 0.410322 | 0.000040 | 0.003843 | 0.004327 |
| 1 | 200 | 0.050000 | 0.019009 | 0.250472 | 0.001693 | 0.001482 | 0.000197 |
| 1 | 400 | 0.250000 | 0.032643 | 0.100042 | 0.000426 | 0.003619 | 0.001086 |
| 1 | 800 | 0.700000 | 0.019000 | 0.008276 | 0.001687 | 0.006069 | 0.003505 |
| 2 | 1 | 0.050000 | 0.048498 | 0.405778 | 0.000021 | 0.004243 | 0.005512 |
| 2 | 200 | 0.050000 | 0.019239 | 0.239837 | 0.001882 | 0.001458 | 0.001053 |
| 2 | 400 | 0.250000 | 0.025683 | 0.067427 | 0.001719 | 0.003532 | 0.001862 |
| 2 | 800 | 0.700000 | 0.029954 | 0.020382 | 0.004525 | 0.006914 | 0.003522 |

- A+B, confirmatory seed, block-level surrogate, chunk loss, protected-domain hard sampler, R2/R3/R4, teacher branch, DB2, and DB1-final selection were not run.
- DB1 final appears only in diagnostic fields and does not affect gates.
- block_chunk_spec_requires_new_review: True
