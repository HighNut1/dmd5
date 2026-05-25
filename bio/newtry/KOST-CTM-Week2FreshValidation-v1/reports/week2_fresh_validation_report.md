# KOST-CTM Week2FreshValidation-v1 Report

## A. Manual Gate

- manual_gate_pass: true
- reason: manual gate passed
- permission_to_run_fresh_validation: true
- fresh_eval_allowed: true

## B. Fresh Dataset Audit

- dataset path: data/processed/FVC2002/DB1_A
- image count: 800
- estimated fingers: 100
- parser confidence: high
- audit pass: true

## C. Fresh Split

- split policy: finger-disjoint calibration/validation/final
- calibration images: 240
- validation images: 240
- final images: 320
- split hash: a80f9bafd90c851f96ea18126259943a3b6956c65f385dd107d3c13c7901f679
- written before eval: True

## D. Embedding Export

- status: completed
- H1 embeddings: not run
- G2 embeddings: newtry/KOST-CTM-Week2FreshValidation-v1/embeddings/fvc2002_db1_g2_embeddings.npz
- no H1 substitution for G2: True
- raw G2 oracle exact replay claimed: False
- training run: false

## E. Pair Tables

- status: completed
- final_test_used_for_threshold: False

## F. Required Evaluation Rows

| method | fresh EER | allpairs | threshold FAR | threshold FRR | balanced | notes |
| --- | --- | --- | --- | --- | --- | --- |
| H1_FinalD4_baseline | None | None | NA | NA | NA | blocked_by_h1_old_protocol_replay_gate; H1 baseline unavailable, final KOST lane still evaluated |
| G2_score_oracle | 0.12678428342490844 | 0.12678428342490844 | 0.12678285256410257 | 0.12678571428571428 | 0.12678428342490844 | raw G2 oracle old-protocol exact replay remains caveated; not the final method acceptance lane. |
| KOST_v1_H2_hadamard_q8 | 0.12678428342490844 | 0.12678428342490844 | 0.12678285256410257 | 0.12678571428571428 | 0.12678428342490844 | KOST v1 is expected to preserve score geometry but may leak or fail unknown-key strict rejection. |
| KOST_KG_H2_zNorm_T11_final | 0.12410285027472528 | 0.12410285027472528 | 0.017007211538461537 | 0.5142857142857142 | 0.2656464629120879 |  |

## G. Final Method Security

- unknown-key pass: True
- stolen sub7: False
- revocation pass: False
- leakage improved: False

## H. Bootstrap / Subgroup Stability

- balanced CI95: [0.2514647533574031, 0.28009222293463204]
- FAR CI95: [0.015877783117091142, 0.01820840511197468]
- FRR CI95: [0.48614834673815904, 0.5430346051464063]
- subgroup warnings: 0

## I. Fresh Decision

- primary_success: False
- secondary_success_evaluable: False
- secondary_success: False
- failure: True
- manuscript implication: Fresh validation did not pass the pre-registered success criteria; report this as a failed fresh validation and keep the current-protocol result as diagnostic.
- recommended manuscript update: Report fresh validation result exactly, including failures; do not claim deploy-ready.
- deploy claim allowed: false

## J. Safety

- old directories modified: false
- new candidates/protocols added: false
- final/fresh test used for tuning: false
- training run: false
- matcher/evaluator run before manual gate: false
- H1 substituted for G2: false
- G2 raw oracle exact equivalence claimed: false
- post-hoc tuning: false
