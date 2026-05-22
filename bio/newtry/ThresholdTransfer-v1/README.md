# ThresholdTransfer-v1

This phase tests whether the fixed `MatcherProtocol-v1` System-A score can use
a frozen threshold selected outside final test.

## Fixed Score

```text
score = 0.05 * g2_soft_b10_sel + 0.95 * g2_ternary_t02_sel
```

The fusion weights, components, selected dimensions, and robust normalization
policy are inherited from `OFGG2ScoreFusionCalibrated-v1`.

## Rules

- No model training.
- No checkpoint modification.
- No fusion-weight search.
- No final-test threshold selection for the frozen operating point.
- Final optimal EER and threshold are reported only as references.

## Outputs

- `results/threshold_transfer_report.json`
- `results/threshold_candidates.csv`
- `results/final_frozen_threshold_eval.csv`
- `results/nested_pair_thresholds.csv`
- `reports/threshold_transfer_v1_report.md`
