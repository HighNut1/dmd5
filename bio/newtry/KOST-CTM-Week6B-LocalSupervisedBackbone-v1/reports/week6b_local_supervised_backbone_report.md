# Week6B Local-Supervised Backbone Report

## 1. Resource Audit
- missing required: []
- read only: True
- DB2 accessed: False

## 2. Candidate Registry
- registry before training: True
- candidates: B0_no_train_aux_global_replay, B1_global_supervised_1k, B2_local_global_1k, B3_domain_balanced_1k, B4_active_overlap_aux_1k

## 3. Data Manifest
- current images: 960
- DB1 cal/val images: 480
- DB1 final excluded: True
- DB2 excluded: True
- train classes: 80

## 4. Model Init / Architecture
- selected init: Auxiliary-Enhanced-Global-Representation/v1/checkpoints/A1_global_only_constrained_epoch1.5.pth
- load success: True
- architecture: ResNet34-compatible global branch with optional fixed-5-crop lightweight local encoder
- prebinary shape: [B,1024]
- KOST-compatible: True

## 5. Training
| candidate | steps | final_loss | grad_ok | checkpoint | status |
| --- | --- | --- | --- | --- | --- |
| B0_no_train_aux_global_replay | 0 | nan | True | checkpoints/B0_no_train_aux_global_replay/last.pth | no_train_replay |
| B1_global_supervised_1k | 1000 | 0.011537 | True | checkpoints/B1_global_supervised_1k/last.pth | trained |
| B2_local_global_1k | 1000 | 0.026826 | True | checkpoints/B2_local_global_1k/last.pth | trained |
| B3_domain_balanced_1k | 1000 | 0.007498 | True | checkpoints/B3_domain_balanced_1k/last.pth | trained |
| B4_active_overlap_aux_1k | 1000 | 0.021294 | True | checkpoints/B4_active_overlap_aux_1k/last.pth | trained |

## 6. KOST Adapter
- H2 hadamard q8 m768 style key-gated adapter applied after export.
- Thresholds and normalization use DB1 calibration+validation only.

## 7. Dev Eval
| candidate | dev_eer | dev_balanced | dev_far | dev_frr | stability |
| --- | --- | --- | --- | --- | --- |
| B0_no_train_aux_global_replay | 0.255949 | 0.256373 | 0.259770 | 0.252976 | 0.107865 |
| B1_global_supervised_1k | 0.017855 | 0.017971 | 0.018085 | 0.017857 | 0.030839 |
| B2_local_global_1k | 0.022516 | 0.023672 | 0.021749 | 0.025595 | 0.118660 |
| B3_domain_balanced_1k | 0.054167 | 0.055466 | 0.053790 | 0.057143 | 0.024738 |
| B4_active_overlap_aux_1k | 0.021427 | 0.021329 | 0.021228 | 0.021429 | 0.021647 |

## 8. DB1 Diagnostic Eval
| candidate | db1_diag_eer | db1_diag_balanced | improvement_vs_C0 | diagnostic_only |
| --- | --- | --- | --- | --- |
| B0_no_train_aux_global_replay | 0.320394 | 0.321905 | -0.196291 | True |
| B1_global_supervised_1k | 0.229466 | 0.227098 | -0.105363 | True |
| B2_local_global_1k | 0.218700 | 0.221431 | -0.094597 | True |
| B3_domain_balanced_1k | 0.242853 | 0.255689 | -0.118750 | True |
| B4_active_overlap_aux_1k | 0.229466 | 0.235491 | -0.105363 | True |

## 9. Security Smoke
| candidate | unknown-key | KG applicable | leakage proxy | revocation caveat |
| --- | --- | --- | --- | --- |
| B0_no_train_aux_global_replay | caution | True | not_formal; protected score only smoke | new key/salt required; not a formal unlinkability proof |
| B1_global_supervised_1k | pass | True | not_formal; protected score only smoke | new key/salt required; not a formal unlinkability proof |
| B2_local_global_1k | pass | True | not_formal; protected score only smoke | new key/salt required; not a formal unlinkability proof |
| B3_domain_balanced_1k | pass | True | not_formal; protected score only smoke | new key/salt required; not a formal unlinkability proof |
| B4_active_overlap_aux_1k | pass | True | not_formal; protected score only smoke | new key/salt required; not a formal unlinkability proof |

## 10. Candidate Selection
- dev selected candidate: B1_global_supervised_1k
- DB1 final used for selection: False
- candidate ready for DB2 freeze: False
- reason: no candidate met dev improvement, stability, security, and diagnostic-support criteria

## 11. DB2 Freeze Package
- frozen candidate: None
- DB2 untouched: True
- manual gate required: True

## 12. Decision
- recommended next: Improve architecture or longer pre-registered dev training; no DB2
- CCF-B implication: not CCF-B ready

## 13. Safety
- old directories modified: false
- training run: True
- DB2 accessed/evaluated: false
- DB1 final used for training: false
- unregistered candidate added: false
- deploy claim: false
