# Week10E RASH-KOST Feasibility Spec Report

## Scope / Safety
- training_run: False
- checkpoint_written: False
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- old_directories_modified: False
- Week10E passing permits only Week11A R0/R1-minimal.

## Lineage
- baseline: Week9F C0 replay GAR/FAR = 0.203288 / 0.022436
- Week10B calibration main/aux signal: False / False
- Week10C structural flags: domain=True, hard_negative=True, tail=True
- teacher_guided_branch_enabled: False

## Hard Gates
- r0_replay_ready: True (0.203288 / 0.022436)
- wrong_key_GAR: 0.000000
- primary_no_key_GAR: 0.000000
- a2_anchor_ready: True
- pair_sampler_ready: True
- security_evaluator_ready: True
- proxy_frontend_ready: True
- week10e_pass: True

## R1 Registry Summary
- R1 input: frozen A2 1024D prebinary z.
- R1 head: LayerNorm -> Linear -> GELU -> Dropout(0.05) -> Linear(768).
- R1 losses: L_same, L_imp, L_ent, L_q, L_A2.
- Source-balanced sampler is data hygiene only, not a loss, and must not change holdout or selection.
- Source consistency, teacher loss, ranking auxiliary, local branch, stored mask, and helper metadata are forbidden in R1.

## Pair / Proxy Smoke
- sampler folds audited: 3
- proxy sample rows: 6
- proxy_frontend_claims_usefulness: False
- proxy_frontend_allows_R3: False
- default_zero_key_smoke_GAR diagnostic-only: 0.000000
- default_zero_key_smoke_affects_R1_A_B_C_gate: False

## Decision
- allow_week11a_r0_r1: True
- allow_week11b_r2_r3_r4: False
- No training, freeze, DB2-ready, deploy-ready, or fresh-validation claim is made.
