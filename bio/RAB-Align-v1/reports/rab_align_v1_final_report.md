# RAB-Align-v1 Final Report

## Why RAB-Align-v1

RAB-v0.6 showed a strong score-level signal, but it was fold-specific: the mean EER looked good while the fold variance, new false accepts, and bootstrap interval were not stable. RAB-Align-v1 tests whether the fixed 4x4 hard grid is causing block semantic drift, and whether foreground alignment, fixed shifts, multi-grid probes, or soft pooling make the region signal more stable.

## v0.6 Instability

- Previous v0.6 mean/std: 0.05904761904761905 / 0.031780140406597296
- Previous issue: 4/5 folds beat baseline, but variance stayed high and new_FA exceeded corrected_FA.
- Baseline Final-D4 EER: 0.07289326765188835

## Block 7

Block 7 was useful in several folds but not stable: v0.6 marked `block7_stable=false`, and this round treats block 7 as one candidate region rather than a fixed answer.

## Alignment Variants

Available variants: ['original_hard_grid', 'foreground_centered_grid', 'shifted_4x4_grid_dx-8_dy0', 'shifted_4x4_grid_dx8_dy0', 'shifted_4x4_grid_dx0_dy-8', 'shifted_4x4_grid_dx0_dy8', 'soft_region_pooling_probe', 'multi_grid_ensemble']

The image-level variants were rebuilt through the existing hash model when resources allowed. Multi-grid and soft-region variants are explicit score-space probes derived from real embeddings or previous block scores, not claimed as trained region-token models.

## Nested CV Result

- Best alignment variant: original_hard_grid
- Best alignment CV mean/std: 0.07047619047619047 / 0.028674417556808753
- Original hard-grid CV mean/std: 0.07047619047619047 / 0.028674417556808753
- Folds beating baseline: 4
- Mean corrected_FA/new_FA: 2.2 / 2.6

## Bootstrap

- 95% CI: [-0.0051765188834154985, 0.024893267651888328]
- p_improve: 0.838
- statistically stable: False

## Decision

- alignment_success: False
- strong_alignment_success: False
- recommend_rab_v1_5: False
- recommend_rab_v4_nct: False
- stop_rab_score_fusion: False

## Why Not RAB-v4 NCT

RAB-v4 remains false. This round is a region alignment diagnostic; keyed protection and NCT would add complexity before the block semantics are stable.

## Final Summary

best_alignment_variant: original_hard_grid
best_alignment_cv_mean: 0.07047619047619047
best_alignment_cv_std: 0.028674417556808753
alignment_success: False
strong_alignment_success: False
recommend_rab_v1_5: False
recommend_rab_v4_nct: False
stop_rab_score_fusion: False
stop_reason: best alignment still has high cross-fold variance
