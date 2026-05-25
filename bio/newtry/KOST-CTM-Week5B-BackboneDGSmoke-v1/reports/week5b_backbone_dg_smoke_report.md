# KOST-CTM Week5B Backbone-DG Smoke Report

## 1. Resource Audit
- Missing required: []
- DB2 accessed: False
- KOST resources: {'H2_KG_wrapper': 'unchanged; applied as diagnostic KOST-compatible adapter after export', 'selected_dims_rule': 'Final-D4/G768 default: first 768 dimensions for smoke diagnostics', 'zNorm_T11': 'diagnostic threshold fit from DB1 calibration+validation only'}

## 2. Training Group Registry
| group | trainable | steps | lr |
| --- | --- | --- | --- |
| G0_no_train_replay | none | 0 | 0.0 |
| G1_head_only_micro | hash head only | 20 | 1e-06 |
| G2_layer4_head_micro | layer4 proxy + hash head | 20 | 5e-07 |
| G3_aux_global_micro | global branch head or aux-compatible head | 20 | 5e-07 |
| G4_domain_adapt_head_micro | normalization/adaptation head only | 20 | 1e-06 |

## 3. Data Sources
- Current images: 3360
- DB1 cal/val images: 480
- DB1 final excluded from training: True
- DB2 excluded: True

## 4. Model Init
- Selected init: auxiliary_global_checkpoint
- Checkpoint: Auxiliary-Enhanced-Global-Representation/v1/checkpoints/A1_global_only_constrained_epoch1.5.pth
- Model build: True
- Prebinary shape: [None, 1024]

## 5. Smoke Training
| group | scope | steps | final loss | grad ok | checkpoint |
| --- | --- | --- | --- | --- | --- |
| G0_no_train_replay | none | 0 | 0.000000 | True | checkpoints/G0_no_train_replay/replay_manifest.json |
| G1_head_only_micro | hash head only | 20 | 0.437184 | True | checkpoints/G1_head_only_micro/adapter.pth |
| G2_layer4_head_micro | layer4 proxy + hash head | 20 | 0.375288 | True | checkpoints/G2_layer4_head_micro/adapter.pth |
| G3_aux_global_micro | global branch head or aux-compatible head | 20 | 0.798786 | True | checkpoints/G3_aux_global_micro/adapter.pth |
| G4_domain_adapt_head_micro | normalization/adaptation head only | 20 | 0.592259 | True | checkpoints/G4_domain_adapt_head_micro/adapter.pth |

## 6. Embedding Export
- DB1 embeddings exported for diagnostic-only evaluation under `embeddings/`.
- DB2 embeddings were not exported.

## 7. KOST-KG Adapter
- Adapter used selected G768 diagnostic score and T11-like threshold fitted from DB1 calibration+validation only.
- KOST-KG wrapper was not modified.

## 8. DB1 Diagnostic Eval
| group | dev_eer | dev_balanced | db1_diag_eer | db1_diag_balanced | improvement_vs_C0 |
| --- | --- | --- | --- | --- | --- |
| G0_no_train_replay | 0.098218 | 0.248752 | 0.126604 | 0.273080 | -0.002501 |
| G1_head_only_micro | 0.098218 | 0.248752 | 0.126604 | 0.273080 | -0.002501 |
| G2_layer4_head_micro | 0.098218 | 0.248752 | 0.126604 | 0.273080 | -0.002501 |
| G3_aux_global_micro | 0.098218 | 0.248752 | 0.126604 | 0.273080 | -0.002501 |
| G4_domain_adapt_head_micro | 0.098218 | 0.248752 | 0.126604 | 0.273080 | -0.002501 |

## 9. Security Smoke
| group | unknown-key | KG applicable | leakage proxy | revocation caveat |
| --- | --- | --- | --- | --- |
| G0_no_train_replay | pass_by_unchanged_strict_key_tag_rejection | True | not_computed_in_smoke_storage_wrapper_unchanged | not_required_in_smoke |
| G1_head_only_micro | pass_by_unchanged_strict_key_tag_rejection | True | not_computed_in_smoke_storage_wrapper_unchanged | not_required_in_smoke |
| G2_layer4_head_micro | pass_by_unchanged_strict_key_tag_rejection | True | not_computed_in_smoke_storage_wrapper_unchanged | not_required_in_smoke |
| G3_aux_global_micro | pass_by_unchanged_strict_key_tag_rejection | True | not_computed_in_smoke_storage_wrapper_unchanged | not_required_in_smoke |
| G4_domain_adapt_head_micro | pass_by_unchanged_strict_key_tag_rejection | True | not_computed_in_smoke_storage_wrapper_unchanged | not_required_in_smoke |

## 10. Result Analysis
- positive_smoke_signal: False
- weak_signal: False
- no_signal: True
- best_group: G0_no_train_replay
- reason: no trained group improved beyond the pre-registered smoke threshold

## 11. Week5C Decision
- recommend_week5c_formal_training: False
- recommend_more_smoke: False
- recommend_pivot: True
- next_direction: pivot to stronger local descriptor/minutiae-aware route or failure-aware paper

## 12. Safety
- old directories modified: false
- DB2 accessed/evaluated: false
- DB1 final used for training: false
- KOST wrapper changed: false
- deploy claim: false
