# Region Alignment Diagnosis

RAB-v0.5 rebuilt block scores from the existing global 1024-bit template and found that contiguous blocks have complementary errors, but these are not true spatially aligned learned regions.

Best diagnostic blocks by EER:
- block 7: EER=0.10164203612479474, corrected_FA=133, new_FA=305
- block 3: EER=0.10574712643678164, corrected_FA=142, new_FA=277
- block 5: EER=0.10886699507389164, corrected_FA=147, new_FA=320
- block 15: EER=0.11247947454844005, corrected_FA=108, new_FA=412
- block 9: EER=0.11412151067323484, corrected_FA=127, new_FA=364

Conclusions:
- recommend_region_alignment: True
- recommend_soft_region_attention: True
- recommend_core_point_alignment: True
- recommend_fixed_grid_continue: False

The failure mode is consistent with fixed-grid or contiguous-bit regions being useful as diagnostics but too unstable as trainable local templates. A next RAB-v1.5 should align regions before training the block head.
