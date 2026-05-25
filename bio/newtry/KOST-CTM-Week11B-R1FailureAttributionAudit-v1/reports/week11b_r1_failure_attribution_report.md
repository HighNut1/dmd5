# Week11B R1 Failure Attribution Report

## Scope / Safety
- training_run: False
- candidate_pass: False
- r1_signal_grade: fail
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- diagnostic_db1_final_used_for_decision: False
- allow_week11b_r2: False
- allow_week11b_r3_r4: False
- no R2/R3/R4, teacher branch, helper metadata, or DB2 gate is unlocked.

## Rebuild Sanity
- rebuilt R0 GAR/FAR: 0.203288 / 0.022436
- rebuilt R1 GAR/FAR: 0.455078 / 0.191506
- rebuild_tolerance_pass: True

## Failure Decision
- far_explosion_confirmed: True
- dominant_failure_mode: mixed
- active_failure_modes: `["bit_collapse", "hard_negative_concentration", "a2_geometry_drift", "block_level_mismatch", "training_eval_objective_mismatch"]`
- training_eval_objective_mismatch: True
- same_loss_overdominance: True
- hard_negative_concentration: True
- bit_collapse_or_high_correlation: True
- a2_geometry_drift: True
- block_level_mismatch: True
- source_shortcut_amplification: True
- fold_instability: True

## Evidence Highlights
- R1 false accepts: 1434
- R0 reject -> R1 accept impostors: 1304
- Week10C hard-negative overlap share: 1.000000
- top5 false-accept endpoint share: 0.700837
- R0/R1 impostor flip mean: 0.466940 / 0.410581
- R0/R1 bit corr mean abs offdiag: 0.203189 / 0.258312
- R0/R1 effective rank proxy: 28.472369 / 17.003802
- impostor block accept-rate delta: 0.169071
- impostor block score mean delta: 0.070792
- new false-accept soft-Hamming delta: -0.178258
- L_same relative drop mean: 0.994321

## R1b Scope
- allow_r1b_design: True
- allowed_changes: `["stronger L_imp or safer impostor sampling", "pairwise A2 geometry preserve", "bit entropy / effective-rank regularization", "block-level FAR-aware surrogate"]`
- forbidden_changes: `["R2/R3/R4", "teacher branch", "DB2", "DB1 final selection", "full RASH-KOST", "local ridge branch", "source consistency loss", "ranking auxiliary", "dynamic stored mask", "helper metadata"]`
- recommended_next_action: R1_fix_plan
