# Week7A RMDG Upstream Smoke Report

## 1. Resource Audit
- current raw images: true (3360)
- DB1 split manifest: newtry/KOST-CTM-Week2FreshValidation-v1/results/fresh_split_manifest.csv
- DB1 final excluded from training: true
- DB2 accessed: false
- auxiliary/local/multiview resources: init=Auxiliary-Enhanced-Global-Representation/v1/checkpoints/A2_local_guided_global_epoch1.5.pth, multiview=true
- true selected dims source: newtry/KOST-CTM-Week4A-UpstreamRescueAudit-v1/results/selected_dim_sets/top768_calibration_reliability.json
- blocking_issue: false

## 2. Manual Gate
- local external backbone weights: false
- local minutiae proxy labels: false
- local sourceafis teacher: false
- any network download: false
- groups skipped by gate: G4_rmdg_minu_proxy, G5_teacher_distill_large

## 3. Data Manifest / Inner Split
- current_train/current_inner_val: 960 / 240
- db1_inner_train/db1_inner_val: 336 / 144
- db1_final_diagnostic: 320
- seed: 20260523
- finger-disjoint: true

## 4. Architecture
- selected init: Auxiliary-Enhanced-Global-Representation/v1/checkpoints/A2_local_guided_global_epoch1.5.pth
- global branch: ResNet34-compatible shared backbone
- local branch: repo multiview patch generator available; fixed 5-crop fallback used for smoke implementation
- enhancement aux: enabled for G3 only
- proxy head: G4 only; skipped unless pseudo labels available and gate permits
- domain head: MixStyle + CORAL + optional small GRL domain classifier for G2/G3
- prebinary shape: [B,1024]
- KOST-compatible: true

## 5. Pre-Registered Groups
G0_replay, G1_rmdg_base, G2_rmdg_dg, G3_rmdg_enh, G4_rmdg_minu_proxy, G5_teacher_distill_large

## 6. Smoke Training Summary
| group | status | steps | final_loss | grad_ok | checkpoint |
| --- | --- | --- | --- | --- | --- |
| G0_replay | no_train_replay | 0 | nan | True | checkpoints/G0_replay/last.pth |
| G1_rmdg_base | trained | 2000 | 0.007306 | True | checkpoints/G1_rmdg_base/last.pth |
| G2_rmdg_dg | trained | 2000 | 1.269757 | True | checkpoints/G2_rmdg_dg/last.pth |
| G3_rmdg_enh | trained | 2000 | 2.056371 | True | checkpoints/G3_rmdg_enh/last.pth |
| G4_rmdg_minu_proxy | skipped_unavailable | 0 | nan | False |  |
| G5_teacher_distill_large | skipped_unavailable | 0 | nan | False |  |

## 7. Dev Eval
| group | current_inner_balanced | db1_inner_balanced | composite_inner_dev_balanced | stability |
| --- | --- | --- | --- | --- |
| G0_replay | 0.368495 | 0.252735 | 0.310615 | 0.134161 |
| G1_rmdg_base | 0.279662 | 0.217590 | 0.248626 | 0.215473 |
| G2_rmdg_dg | 0.417948 | 0.295722 | 0.356835 | 0.028457 |
| G3_rmdg_enh | 0.372322 | 0.324893 | 0.348608 | 0.382224 |
| G4_rmdg_minu_proxy | nan | nan | nan | nan |
| G5_teacher_distill_large | nan | nan | nan | nan |

## 8. DB1 Final Diagnostic Eval
| group | db1_diag_eer | db1_diag_balanced | diagnostic_only |
| --- | --- | --- | --- |
| G0_replay | 0.331090 | 0.340217 | True |
| G1_rmdg_base | 0.251965 | 0.259813 | True |
| G2_rmdg_dg | 0.345544 | 0.344766 | True |
| G3_rmdg_enh | 0.336603 | 0.356281 | True |
| G4_rmdg_minu_proxy | nan | nan | True |
| G5_teacher_distill_large | nan | nan | True |

## 9. Security Smoke
- KG applicable groups: G1_rmdg_base, G2_rmdg_dg, G3_rmdg_enh
- local token deploy export disabled: true
- no-key proxy: not feasible in smoke

## 10. Week7A Decision
- positive_smoke_signal: true
- candidate_for_week7b_pilot: ['G1_rmdg_base']
- no_signal: false
- DB1 final used for selection: false
- recommended_next: Week7B pilot on development-selected RMDG groups only; DB2 confirm still requires separate manual gate

## 11. Week7B Pilot Proposal
See week7b_plan/week7b_pilot_plan.md.

## 12. Safety
- old directories modified: false
- training run: true
- DB2 accessed/evaluated: false
- DB1 final used for training: false
- unregistered group added: false
- external download performed: false
- deploy-ready claim: false
