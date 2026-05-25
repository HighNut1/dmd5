# Week11F R1b-B Geometry-Locked Diagnostic Spec Report

## Scope / Safety
- training_run: False
- spec_only: True
- candidate: R1b-B_Geometry_Locked_Stable_Code
- method_short_name: GL-R1b
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- diagnostic_db1_final_used_for_decision: False
- candidate_selection_uses_dev_only: True
- allow_r2_r3_r4: False
- allow_block_level_surrogate: False
- allow_chunk_loss: False
- allow_protected_domain_hard_sampler: False

## Lineage
- R0 baseline GAR/FAR: 0.203287760417 / 0.022435897436
- R1b-A failed GAR/FAR: 0.468098958333 / 0.209134615385
- Week11E dominant failure layer: mixed
- pairwise_geometry_drift_active: True
- chunk_level_collapse: True
- broad_block_shift: True
- prekey_hard_pool_misses_protected_risk: True

## GL-R1b Fixed Spec
- input/head: frozen A2 1024D + same Week11A StableHead
- init: from scratch; no warm-start from failed R1/R1b-A
- train/eval binary: tanh(3.0 * logits) / sign(logits)
- budget: 800 steps per fold; seed = 20260524 + fold
- optimizer: AdamW, lr 2e-4, weight_decay 0.01, grad_clip 1.0

## Loss Schedule
- formula: `L_B = lambda_same(t) * L_same + 0.80 L_imp_rand + 0.50 L_RKD_distance + 0.20 L_RKD_angle + 0.80 L_geom_imp_asymmetric + 0.03 L_q + 0.05 L_bal`
- same loss schedule: lambda_same(t), with no extra outer same-loss multiplier
- geometry distance form: `L_geom_imp = mean_imp max(0, d_R0(i,j) - d_R1b(i,j) - delta)^2`
- geometry similarity form: `L_geom_imp = mean_imp max(0, sim_R1b(i,j) - sim_R0(i,j) - delta)^2`
- delta: 0.02

## Gates
- full gate GAR/FAR: >= 0.23 / <= 0.023
- full gate impostor flip: >= 0.45
- full gate effective rank proxy: >= 24.0
- full gate mean abs offdiag bit corr: <= 0.22
- mechanism-positive FAR reduction vs R1b-A: >= 0.5
- mechanism-positive effective rank proxy: >= 22.0

## Decision
- week11f_pass: True
- allow_week11g_r1bb_execution: True
- recommended_next_phase: Week11G_R1bB_Geometry_Locked_Diagnostic_Execution
- R1b-B is a mechanism diagnostic only; it does not unlock R2/R3/R4.
- Chunk/block/protected-domain mechanisms remain diagnostic-only and are not part of R1b-B v1 training.
