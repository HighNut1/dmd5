# Auxiliary Global Audit

- aux_local_branch: `True`
- patch_generator: `True`
- checkpoints: `35`
- feature_token_outputs: `36`
- best_local_gate_eer: `0.11382004310344826`
- best_local_ctm_eer: `0.15589080459770116`
- KOST_minimal_path: `reuse aux local branch/exporter, produce global+local continuous vectors, then KOST-KG per pooled token or pooled protected vector`
- recommendation: `Most practical Week5B prototype path if smoke forward/export can be made deterministic; prior local EER is weak but code/checkpoints exist.`
