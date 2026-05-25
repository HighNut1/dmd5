# KOST-CTM Week5B2 Adapter Effect Audit Report

## 1. Resource Audit
- Missing required: []
- DB2 accessed: False

## 2. Checkpoint Delta
| group | checkpoint_exists | param_delta_norm | changed_tensors | checkpoint_effect_pass |
| --- | --- | --- | --- | --- |
| G1_head_only_micro | True | 0.00027281 | 2 | True |
| G2_layer4_head_micro | True | 0.00081198 | 4 | True |
| G3_aux_global_micro | True | 0.00012811 | 2 | True |
| G4_domain_adapt_head_micro | True | 0.00029350 | 2 | True |

## 3. Embedding Delta
| group | prebinary_MAE_vs_G0 | selected_MAE_vs_G0 | sign_flip_selected | embedding_effect_pass |
| --- | --- | --- | --- | --- |
| G1_head_only_micro | 0.00000000 | 0.00000000 | 0.00000163 | True |
| G2_layer4_head_micro | 0.00000002 | 0.00000002 | 0.00000000 | False |
| G3_aux_global_micro | 0.00000000 | 0.00000000 | 0.00000000 | False |
| G4_domain_adapt_head_micro | 0.00000624 | 0.00000617 | 0.00000488 | True |

## 4. Export Routing
- group checkpoints loaded correctly: True
- npz metadata correct: True
- all groups alias G0: False
- export_routing_pass: True

## 5. KOST Score Delta
| group | score_MAE_vs_G0 | threshold_diff | EER_diff | score_effect_pass |
| --- | --- | --- | --- | --- |
| G1_head_only_micro | 0.00000001 | 0.00000000 | 0.00000000 | False |
| G2_layer4_head_micro | 0.00000002 | 0.00000000 | 0.00000000 | False |
| G3_aux_global_micro | 0.00000000 | 0.00000000 | 0.00000000 | False |
| G4_domain_adapt_head_micro | 0.00000358 | -0.00000644 | 0.00000000 | True |

## 6. Eval Routing
- score file hashes unique: True
- eval rows use correct files: True
- eval_routing_pass: True

## 7. Synthetic Perturbation
- perturbation changed scores: True
- perturbation changed metrics: True
- evaluator_sensitivity_pass: True

## 8. Decision
- pipeline_wiring_bug: False
- true_no_signal: True
- training_too_small_or_ineffective: True
- evaluator_bug: False
- recommended_next: Week5B adapter reached the pipeline but the effect was too small; pivot to stronger local descriptor/minutiae route or a more substantive pre-registered architecture, not another tiny adapter smoke.
