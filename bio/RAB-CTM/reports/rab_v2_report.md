# RAB-v2 Report

RAB-v2 adds a reliability branch trained against block consistency/separation/balance proxy targets, then evaluates block-only, global+block-average, and global+reliability+quorum fusion.

- Best RAB-v2 row: {'fusion_type': 'global+block_average', 'alpha': 0.7, 'K': 0, 'max_drop': 0, 'w_max': 0.0, 'eer': 0.07963875205254517, 'auc': 0.9745320197044334, 'threshold': 0.2589620351791382, 'far_at_eer': 0.07832512315270936, 'frr_at_eer': 0.080952380952381, 'genuine_mean': 0.16114982962608337, 'genuine_std': 0.06478219479322433, 'impostor_mean': 0.4530908465385437, 'impostor_std': 0.11632431298494339, 'gap': 0.2919410169124603, 'num_genuine': 210, 'num_impostor': 6090, 'FA_count': 477, 'FR_count': 17, 'base_FA_count': 457, 'base_FR_count': 15, 'corrected_FA_count': 21, 'corrected_FR_count': 0, 'new_FA_count': 41, 'new_FR_count': 2, 'version': 'RAB-v2', 'stolen_key_eer': 0.07963875205254517, 'unknown_key_eer': nan, 'revocation': nan, 'beats_FinalD4_reference': False}
- Final-D4 reference EER: 0.07289326765188835
- Reliability collapse proxy: see `results/rab_v2_reliability_eval.csv`

Guardrail security is evaluated by RAB-v3 sub-key protection rather than this fusion-only table.
