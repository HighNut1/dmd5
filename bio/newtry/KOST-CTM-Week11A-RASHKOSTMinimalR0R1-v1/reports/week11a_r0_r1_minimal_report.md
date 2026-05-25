# Week11A R0/R1 Minimal Report

## Scope / Safety
- training_run: True
- backbone_training: False
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- old_directories_modified: False
- device: cuda
- cpu_fallback_used: False
- protocol: Week9F native 3-fold; DB1 final diagnostic-only

## R0 Replay
- GAR/FAR: 0.203288 / 0.022436
- wrong-key GAR: 0.000000
- primary no-key GAR: 0.000000
- r0_replay_pass: True

## R1 Minimal
- steps: 800
- head: LayerNorm(1024) -> Linear(1024,1024) -> GELU -> Dropout(0.05) -> Linear(1024,768)
- losses: L_same, L_imp, L_ent, L_q, L_A2
- source-balanced sampler: data hygiene only
- forbidden: `["source_consistency_loss", "DANN/domain adversarial loss", "teacher loss", "ranking auxiliary", "local ridge/orientation branch", "dynamic stored mask", "helper metadata", "calibration module", "hard-negative mining as training bias", "DB1 final tuning"]`
- holdout GAR/FAR: 0.455078 / 0.191506
- DB1 final diagnostic GAR/FAR: 0.554762 / 0.175594
- wrong-key GAR: 0.000000
- primary no-key GAR: 0.000000
- holdout genuine flip relative reduction: 0.182734
- fold GAR std: 0.089964
- fold FAR std: 0.064299

## Gate Decision
- r1_signal_grade: fail
- allow_week11b_r2: False
- allow_week11b_r3_r4: False
- teacher_guided_branch_enabled: False

## Fold Rows
| fold | R1 GAR | R1 FAR | wrong-key GAR | genuine flip current | genuine flip db1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.341172 | 0.145833 | 0.000000 | 0.355712 | 0.272786 |
| 1 | 0.560231 | 0.261029 | 0.000000 | 0.271709 | 0.244001 |
| 2 | 0.471451 | 0.110417 | 0.000000 | 0.311773 | 0.273724 |

## Training Log Checkpoints
| fold | step | loss | L_same | L_imp | L_q | L_A2 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 0.574269 | 0.444093 | 0.002932 | 0.126133 | 0.996269 |
| 0 | 200 | 0.127613 | 0.005216 | 0.048938 | 0.000074 | 0.431085 |
| 0 | 400 | 0.119406 | 0.003732 | 0.050005 | 0.000041 | 0.357215 |
| 0 | 800 | 0.106762 | 0.003368 | 0.043905 | 0.000045 | 0.298685 |
| 1 | 1 | 0.578146 | 0.452432 | 0.001501 | 0.132354 | 0.995629 |
| 1 | 200 | 0.118209 | 0.004764 | 0.046493 | 0.000105 | 0.421988 |
| 1 | 400 | 0.105909 | 0.002643 | 0.043476 | 0.000053 | 0.353963 |
| 1 | 800 | 0.095681 | 0.002182 | 0.039692 | 0.000038 | 0.296334 |
| 2 | 1 | 0.576412 | 0.447665 | 0.002118 | 0.128510 | 1.006094 |
| 2 | 200 | 0.127255 | 0.004046 | 0.049297 | 0.000076 | 0.439308 |
| 2 | 400 | 0.116220 | 0.002678 | 0.047626 | 0.000044 | 0.363375 |
| 2 | 800 | 0.109008 | 0.002072 | 0.046927 | 0.000041 | 0.307307 |

- DB1 final is diagnostic-only; no DB2 access, freeze claim, or DB2-ready claim is made.
