# RAB-v0.6 Stable Region Fusion Final Report

## Why v0.6

RAB-v0.5 proved that calibrated region fusion can beat Final-D4 on one group-holdout split, but its 5-fold CV mean did not beat the baseline and variance was still high. RAB-v0.6 tests whether the block-7 signal is stable, whether a more stable subset exists, and whether conservative/margin-gated fusion improves only ambiguous pairs.

## v0.5 Problem

- Protocol A test EER: 0.06904761904761905
- 5-fold CV mean: 0.07476190476190477
- Main issue: one split looked strong, but cross-fold generalization was unstable.

## Block 7 Stability

- block7_stable: False
- block7 fold wins: 4
- block7 fold mean/std EER: 0.05428571626543999 / 0.03744686394929886
- best stable regions: [7, 9, 10]
- more stable than [7]: True

## Nested CV

- nested_cv_mean_eer: 0.05904761904761905
- nested_cv_std_eer: 0.031780140406597296
- num_folds_beating_baseline: 4
- best/worst fold EER: 0.002380952380952381 / 0.09761904761904762
- selected fusion frequency: {'global_plus_FA_penalized_region': 5}
- selected region frequency: {'5': 1, '7': 2, '1': 2, '3': 2, '10': 1}

## FA/FR

- mean_corrected_FA: 1.4
- mean_new_FA: 2.4
- mean_net_error_change: 0.8

## Ambiguous Pair Gating

- recommend margin gate: False
- ambiguous region help: False
- ambiguous net error change: 41
- safe pair harm: False
- safe net error change: 0
- reason: no strong evidence that margin-gated region correction improves ambiguous pairs

## Bootstrap

- mean improvement: -0.0013364532019704447
- 95% CI: [-0.010262725779967188, 0.008949096880131346]
- p_improve: 0.345
- statistically stable: False

## RAB-v1.5 Readiness

- sample_level_block_codes_available: True
- versioned_block_template_possible: True
- unknown_key_eval_possible: False
- revocation_eval_possible: False
- ready_for_rab_v1_5: False

## Why Not RAB-v4 NCT

RAB-v4 remains false in this round. The robust CV mean, stability, and keyed-template readiness do not justify full NCT. If keyed protection is revisited, the next step should be light keyed projection after aligned block templates, not full Neural Chaos Transform.

## Final Summary

continue_candidate: False
strong_diagnostic: False
ready_for_rab_v1_5: False
recommend_region_alignment: True
recommend_reliability_calibration: True
recommend_rab_v1_5_aligned_blocks: False
recommend_rab_v4_nct: False
stop_reason: nested CV variance is too high
