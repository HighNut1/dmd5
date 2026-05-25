# Week11E R1b-A Failure Localization Audit Report

## Scope / Safety
- training_run: False
- checkpoint_written: False
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- diagnostic_db1_final_used_for_decision: False
- candidate_selection_uses_dev_only: True
- R1b-A remains fail; R1b-B/R2/R3/R4 are not unlocked.

## Decoder Mechanism
- SECURITY_BITS: 32
- BIT_DIM: 768
- rep_count: 24
- decoder: erasure_weighted
- accept rule: all 32 weighted-majority logical blocks must pass.

## Failure Flags
- dominant_r1ba_failure_layer: mixed
- effective_rank_definition_consistent: True
- early_collapse_flag: True
- margin_too_lenient: True
- hard_pool_misses_failure_pairs: True
- prekey_hard_pool_misses_protected_risk: True
- chunk_level_collapse: True
- broad_block_shift: True
- local_bit_collapse: True
- pairwise_geometry_drift_active: True
- fold_tail_concentration: True

## Key Numbers
- hard_pool_exact_pair_overlap_rate: 0.240589
- hard_pool_identity_pair_overlap_rate: 1.000000
- hard_pool_endpoint_identity_overlap_rate: 1.000000
- max_early_same_to_hard_weighted_ratio: 4400.495681
- R1bA chunk lt0.20 rate: 0.105244
- R0 chunk lt0.20 rate: 0.005044

## Decision
- recommend_r1b_b_diagnostic_spec: True
- recommend_r1ba_revision_spec: True
- recommend_block_level_surrogate_spec: False
- recommended_next_action: R1bB_diagnostic_spec
- allow_r1b_b_execution: False
