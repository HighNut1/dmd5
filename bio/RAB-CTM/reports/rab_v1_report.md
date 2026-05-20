# RAB-v1 Report

RAB-v1 trains a shared 16x64-bit local binary head on frozen ResNet34 feature maps. Block-wise CTM is evaluated with random and stable-bit block-local selection at 32 bits per block.

- Best RAB-v1 fusion row: {'version': 'RAB-v1', 'variant': 'head_only', 'fusion_type': 'global+block_stable-bit', 'alpha': 0.7, 'eer': 0.07963875205254517, 'auc': 0.9745320197044334, 'threshold': 0.2589620351791382, 'far_at_eer': 0.07832512315270936, 'frr_at_eer': 0.080952380952381, 'genuine_mean': 0.16114982962608337, 'genuine_std': 0.06478219479322433, 'impostor_mean': 0.4530908465385437, 'impostor_std': 0.11632431298494339, 'gap': 0.2919410169124603, 'num_genuine': 210, 'num_impostor': 6090, 'FA_count': 477, 'FR_count': 17, 'base_FA_count': 457, 'base_FR_count': 15, 'corrected_FA_count': 21, 'corrected_FR_count': 0, 'new_FA_count': 41, 'new_FR_count': 2, 'beats_FinalD4_reference': False}
- Final-D4 reference EER: 0.07289326765188835
- Recomputed static global EER used for pair-level fusion: 0.07323481116584563

The checkpoint files are written in `checkpoints/rab_v1_head_only_best.pth` and `checkpoints/rab_v1_layer4_best.pth`; code caches are under `cache/`.
