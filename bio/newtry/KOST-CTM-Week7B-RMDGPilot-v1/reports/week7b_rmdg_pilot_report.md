# Week7B RMDG Pilot Report

## 1. Resource Audit
- Week7A G1 checkpoint: newtry/KOST-CTM-Week7A-RMDGUpstream-v1/checkpoints/G1_rmdg_base/last.pth
- historical absolute anchor found: true
- current raw images: true (3360)
- DB1 inner splits: 336 / 144
- true selected dims: newtry/KOST-CTM-Week4A-UpstreamRescueAudit-v1/results/selected_dim_sets/top768_calibration_reliability.json
- DB2 accessed: false
- blocking_issue: false

## 2. Absolute Anchor Replay Audit
- anchor_name: P1_legacy_absolute_anchor_replay
- replay_success: true
- anchor_dev_metric: 0.108646
- anchor_db1_diag_metric: 0.122997
- notes: Historical anchor has DB1 official-dev/final scores, not current_inner scores; it is used only for absolute progress audit.

## 3. Label Quality Audit
- current label quality: true
- db1 label quality: true
- arcface_enabled: true
- notes: Labels are development-only; DB1 final labels are not used for training.

## 4. Multiview Attach Audit
- repo multiview: true
- deterministic: false
- attach_success: false
- P3 enabled: false
- notes: module imports but exposes no callable patch generator symbols

## 5. Pre-Registered Groups
P0_week7a_g1_replay, P1_legacy_absolute_anchor_replay, P2_g1_base_resume, P3_g1_multiview_resume, P4_g1_mixstyle_only_resume, P5_g1_enh_warmstart

## 6. Train Summary
| group | status | total_steps | best_loss | grad_ok | checkpoint |
| --- | --- | --- | --- | --- | --- |
| P0_week7a_g1_replay | no_train_replay | 0 | nan | True | checkpoints/P0_week7a_g1_replay/best.pth |
| P1_legacy_absolute_anchor_replay | no_train_anchor_replay | 0 | nan | True |  |
| P2_g1_base_resume | early_stopped_loss_proxy | 5000 | 0.004871 | True | checkpoints/P2_g1_base_resume/best.pth |
| P3_g1_multiview_resume | skipped_unavailable | 0 | nan | False |  |
| P4_g1_mixstyle_only_resume | early_stopped_loss_proxy | 3000 | 0.094519 | True | checkpoints/P4_g1_mixstyle_only_resume/best.pth |
| P5_g1_enh_warmstart | early_stopped_loss_proxy | 8000 | 0.002931 | True | checkpoints/P5_g1_enh_warmstart/best.pth |

## 7. Dev Eval
| group | current_inner_balanced | db1_inner_balanced | composite_inner_dev_balanced | stability |
| --- | --- | --- | --- | --- |
| P0_week7a_g1_replay | 0.279662 | 0.217590 | 0.248626 | 0.215473 |
| P1_legacy_absolute_anchor_replay | nan | 0.108646 | 0.108646 | nan |
| P2_g1_base_resume | 0.288356 | 0.212593 | 0.250474 | 0.289462 |
| P3_g1_multiview_resume | nan | nan | nan | nan |
| P4_g1_mixstyle_only_resume | 0.324207 | 0.243508 | 0.283857 | 0.257373 |
| P5_g1_enh_warmstart | 0.307401 | 0.219071 | 0.263236 | 0.267827 |

## 8. DB1 Final Diagnostic Eval
| group | db1_diag_eer | db1_diag_balanced | diagnostic_only |
| --- | --- | --- | --- |
| P0_week7a_g1_replay | 0.251965 | 0.259813 | True |
| P1_legacy_absolute_anchor_replay | 0.124103 | 0.122997 | True |
| P2_g1_base_resume | 0.267106 | 0.280742 | True |
| P3_g1_multiview_resume | nan | nan | True |
| P4_g1_mixstyle_only_resume | 0.279325 | 0.282396 | True |
| P5_g1_enh_warmstart | 0.270534 | 0.276014 | True |

## 9. Security Smoke
- KG applicable / pass groups: P0_week7a_g1_replay, P1_legacy_absolute_anchor_replay, P2_g1_base_resume, P4_g1_mixstyle_only_resume, P5_g1_enh_warmstart
- single-vector export only: true

## 10. Candidate Selection
- dev_selected_group: 
- pilot_positive: false
- absolute_progress: False
- DB1 final used for selection: false
- candidate_ready_for_freeze_package: false
- reason: No P2-P5 group met dev-only positive pilot criteria vs P0.

## 11. Freeze Package
- freeze package written: false
- path: freeze_package/no_candidate_frozen_for_db2.json
- DB2 touched: false
- manual gate required: true

## 12. Decision
- recommended_next: stop RMDG current family and pivot to data-centric synthetic augmentation or failure-aware paper
- stop_or_continue: stop_current_family
- ccfb_ready: false

## 13. Safety
- old directories modified: false
- training run: true
- DB2 accessed/evaluated: false
- DB1 final used for training: false
- unregistered group added: false
- external download performed: false
- deploy-ready claim: false
