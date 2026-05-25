# KOST-CTM Week2D Method-Specific Exporter Acceptance Gate Report

## A. Raw G2 Oracle Caveat

- raw G2 oracle exact replay pass: False
- raw G2 oracle gate remains failed: True
- expected/actual EER: [0.06683087027914614, 0.06666666666666667]
- expected/actual allpairs: [0.09102011494252873, 0.0908764367816092]
- caveat: Raw G2 oracle exact replay remains failed/caveated and is not used as the acceptance gate for the final KOST-KG-H2-zNorm-T11 method lane.

## B. H1 Old Protocol Replay

- h1_replay_pass: False
- expected EER: 0.07242364532019703
- actual EER: 0.07569786535303777
- expected allpairs: 0.09170258620689656
- actual allpairs: 0.09181034482758621
- blocking scope: H1 fresh baseline only; does not block final KOST validation

## C. KOST-KG Old Protocol Replay

- h2_kost_replay_pass: True
- kg_correct_key_equivalence_pass: True
- phase2d_final_metric_match: True
- kost_kg_replay_pass: True

## D. zNorm/T11 Old Protocol Replay

- score variant: z_norm
- threshold protocol: T11_znorm_imp_far_0p010
- threshold: -2.097459635896624
- threshold match: True
- threshold transfer pass: True
- znorm_t11_replay_pass: True

## E. Method-Specific Gate

- method: KOST-KG-H2-zNorm-T11
- final_kost_lane_replay_pass: True
- h1_fresh_baseline_available: False
- raw_g2_oracle_exact_replay_claimed: False
- full_validation_allowed: True
- reason: final KOST method lane replay passed; raw G2 oracle remains caveated

## F. Week2D Decision

- full_validation_allowed: True
- full_validation_blocked: False
- raw_g2_oracle_gate_caveated: True
- deploy_claim_allowed: False
- recommended_next: Run --continue-if-method-gate-allowed to export fresh G2 embeddings and evaluate the frozen final method.

## G. Continue Fresh Validation

| method | fresh EER | allpairs | FAR@threshold | FRR@threshold | balanced | notes |
| --- | --- | --- | --- | --- | --- | --- |
| H1_FinalD4_baseline | None | None | NA | NA | NA | blocked_by_h1_old_protocol_replay_gate; H1 baseline unavailable, final KOST lane still evaluated |
| G2_score_oracle | 0.12678428342490844 | 0.12678428342490844 | 0.12678285256410257 | 0.12678571428571428 | 0.12678428342490844 | raw G2 oracle old-protocol exact replay remains caveated; not the final method acceptance lane. |
| KOST_v1_H2_hadamard_q8 | 0.12678428342490844 | 0.12678428342490844 | 0.12678285256410257 | 0.12678571428571428 | 0.12678428342490844 | KOST v1 is expected to preserve score geometry but may leak or fail unknown-key strict rejection. |
| KOST_KG_H2_zNorm_T11_final | 0.12410285027472528 | 0.12410285027472528 | 0.017007211538461537 | 0.5142857142857142 | 0.2656464629120879 |  |

## H. Safety

- old directories modified: false
- split changed: false
- new candidates/protocols added: false
- final/fresh test used for tuning: false
- training run: false
- H1 substituted for G2: false
- raw G2 oracle exact replay claimed: false
- post-hoc tuning: false
