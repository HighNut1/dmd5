# OFGG2ScoreFusionCalibrated-v1 Report

## Purpose

- Test whether the OFG G2 sub-7 score-level signal can be selected before final test.
- Candidate pool is fixed to `OFGv1_G2_multichannel_epoch001` score views only.
- Calibration and validation use the existing train-derived split from `ConfidenceWeighted-CTM-Calibrated-v1`.
- Final test is not used for component, weight, normalization, or threshold selection.

## Selected Frozen Config

- Candidate: `0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel`
- Kind: `fusion`
- Normalization: `robust`
- Selection rule: `min_validation_eer_then_max_validation_margin_p1_p99_then_max_validation_gap`
- Calibration EER: `0.0`
- Validation EER: `0.0`
- Calibration threshold: `-3.942713499069214`

## Final Test

- Final protocol EER: `0.06683087027914614`
- Final protocol AUC: `0.9773711783564001`
- Final allpairs EER: `0.09102011494252873`
- Sub-7 final EER: `True`
- Deploy candidate: `False`

## Important Caveat

This is score-level performance, not a single hard-binary HashNet checkpoint.
The calibration threshold does not transfer to final test cleanly:

- FAR at calibration threshold: `0.00016420361247947455`
- FRR at calibration threshold: `0.9619047619047619`

So the result is strong evidence that sub-7 separation exists in OFG G2 score
space, but it is not yet a deployable operating point.

## Artifacts

- `run_ofg_g2_score_fusion_calibrated_v1.py`
- `results/selected_frozen_config.json`
- `results/ofg_g2_score_fusion_calibrated_report.json`
- `results/calibrated_fusion_grid.csv`
- `results/final_test_eval.csv`

