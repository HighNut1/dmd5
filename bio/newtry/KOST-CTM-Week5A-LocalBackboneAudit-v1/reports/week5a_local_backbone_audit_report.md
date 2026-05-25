# Week5A Local/Region/Backbone Audit Report

## 1. Resource Audit
- DB2 accessed: `false`
- Read-only audit: `true`

## 2. Existing Branch Inventory
- Branches found: `28`
- Train scripts: `23`
- Eval scripts: `27`
- Checkpoints: `866`
- Reports: `84`

## 3. RAB Audit
- Code available: `True`
- Best prior result: `0.06592775041050902`
- Stability issue: `True`
- KOST integration feasibility: medium: region tokens can be wrapped per token, but storage/security cost and variance are high
- Recommendation: Do not revive RAB-KOST as primary Week5B path unless paired with new robust backbone/local descriptor.

## 4. Auxiliary Global Audit
- Aux local branch: `True`
- Checkpoints: `35`
- Feature/token outputs: `36`
- Recommendation: Most practical Week5B prototype path if smoke forward/export can be made deterministic; prior local EER is weak but code/checkpoints exist.

## 5. Multiview Patch Audit
- Patch generator: `True`
- Fusion/train script: `True`
- Recommendation: Use as patch view/data pipeline reference, not as selected architecture until exporter and metrics are rebuilt.

## 6. Backbone Training Audit
- Reusable training scripts: `9`
- Domain robustness feasibility: feasible as a future pre-registered training phase on current+DB1 diagnostic data only
- Recommendation: Backbone-DG-KOST is the most technically honest next training route if project continues beyond audit.

## 7. Feature-map Hook Feasibility
- H1 hook feasible: `False`
- G2 hook feasible: `False`
- Auxiliary hook feasible: `True`
- Recommended layer: `auxiliary local branch output or explicitly exported RAB/aux token, not ad hoc H1/G2 layer hook`
- Token shape: `unknown until Week5B smoke export`

## 8. Checkpoint Availability
- Checkpoints found: `762`

## 9. Result Quality
| branch | best_eer | cv_std | status | failure_reason |
| --- | --- | --- | --- | --- |
| RAB-CTM | 0.06592775041050902 |  | diagnostic_not_deploy | security/performance guardrails not jointly satisfied; keep as diagnostic and improve region alignment/reliability. |
| RAB-CTM-v0_6 | 0.05904761904761905 | 0.031780140406597296 | stopped_high_variance | nested CV variance is too high |
| RAB-Align-v1 | 0.07047619047619047 | 0.028674417556808753 | alignment_not_successful | best alignment still has high cross-fold variance |
| Auxiliary-Enhanced-Global-Representation | 0.11382004310344826 |  | prototype_with_checkpoint | local branch nontrivial but EER remains high |
| BQCT-Guided-Margin-Retrain-v1 |  |  | retrain_resource_available | requires detailed retrain/fresh protocol; not a current fresh success |
| BQCT-Guided-Margin-Retrain-v2 |  |  | retrain_resource_available | requires detailed retrain/fresh protocol; not a current fresh success |
| BQCT-Guided-Margin-Retrain-v3 |  |  | retrain_resource_available | requires detailed retrain/fresh protocol; not a current fresh success |
| CTM-Aware-Binary-Retrain-v1 |  |  | retrain_resource_available | requires detailed retrain/fresh protocol; not a current fresh success |

## 10. KOST Integration
| option | KOST-compatible | security risk | storage cost | complexity |
| --- | --- | --- | --- | --- |
| AuxLocal-KOST | True | medium: token leakage/storage multiplier | medium-high | medium |
| RAB-KOST-v2 | True | high: region quorum and storage surface | high | medium-high |
| Backbone-DG-KOST | True | medium: same wrapper after better upstream vector | low-medium | high |
| FeatureMap-KOST | True | medium-high: hook/projection uncertainty | medium-high | high |
| Minutiae/LocalDescriptor-KOST | True | medium: descriptor privacy and matching metadata | medium-high | high |
| FailureAwarePaper | False | low | none | low |

## 11. Architecture Ranking
| option | rank | reason | expected benefit | risk |
| --- | --- | --- | --- | --- |
| Backbone-DG-KOST | 1 | Week4A/4B show score/block rescue is weak; a stronger upstream representation is needed while KOST-KG can remain the protection layer. | highest chance to improve DB1 separation before DB2 confirm | requires new pre-registered training; must protect DB2 from leakage |
| AuxLocal-KOST | 2 | Existing aux local branch, patch generator, checkpoints, and diagnostics exist; useful as a Week5B smoke/prototype path. | medium if retrained/reworked; existing local EER is weak | prior local gate EER remains high; token leakage audit needed |
| FeatureMap-KOST | 3 | Conceptually good but no trusted hook/export contract yet. | unknown | preprocessing/projection mismatch |
| Minutiae/LocalDescriptor-KOST | 4 | Likely better domain robustness but current repo resources are not established. | high long-term | largest implementation cost |
| RAB-KOST-v2 | 5 | RAB has diagnostic EER gains but high variance/new FA/security gaps. | low-medium | known instability |
| Stop technical development and write failure-aware paper | 6 | Scientifically honest fallback if time is constrained. | paper salvage, not performance rescue | venue ceiling lower |

## 12. Recommended Week5B Plan
- Selected direction: `Backbone-DG-KOST`
- Plan path: `plans/week5b_selected_architecture_plan.md`
- Codex prompt draft: `plans/week5b_codex_prompt_draft.txt`
