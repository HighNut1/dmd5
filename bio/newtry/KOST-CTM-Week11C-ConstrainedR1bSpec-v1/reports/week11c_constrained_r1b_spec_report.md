# Week11C Constrained R1b Spec Report

## Scope / Safety
- training_run: False
- spec_freeze_only: True
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- diagnostic_db1_final_used_for_decision: False
- candidate_selection_uses_dev_only: True
- R2/R3/R4 are not unlocked.

## Lineage
- R0 GAR/FAR: 0.203288 / 0.022436
- Week11A R1 GAR/FAR: 0.455078 / 0.191506
- Week11B dominant failure mode: mixed
- Week11B active modes: `["bit_collapse", "hard_negative_concentration", "a2_geometry_drift", "block_level_mismatch", "training_eval_objective_mismatch"]`

## Frozen Candidates
- R1b-A Impostor-Guarded: first-line repair.
- R1b-B Geometry-Preserved: conditional second-line / mechanism diagnostic only.
- A+B: disabled for first-pass.
- block-level surrogate: disabled for first-pass.

## Execution Permissions
- allow_week11d_r1_replay: True
- allow_week11d_r1b_a: True
- allow_week11d_r1b_b: conditional_after_R1b_A
- allow_week11d_a_plus_b: False
- allow_block_level_surrogate: False
- allow_r2_r3_r4: False

## Gate Summary
- Full gate: GAR >= 0.23, FAR <= 0.023, wrong/no-key = 0, genuine flip reduction >= 10%, impostor flip >= 0.45, effective rank >= 24, bit corr <= 0.22, block accept-rate delta <= +0.02, worst-fold FAR <= 0.05.
- Provisional gate: FAR reduction vs R1 >= 50%, GAR >= R0, impostor flip >= 0.44, effective rank >= 22, wrong/no-key not degraded.

## Notes
- Week11B false-accept pairs are diagnostic-only and must not be used as R1b training data.
- Hard pools and teacher caches must be train-fold only.
- DB1 final may appear only as diagnostic-only replay in later execution reports.
