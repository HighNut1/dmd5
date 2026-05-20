# RAB-v0.5 Calibrated Region Fusion Final Report

## Why RAB-v0.5

RAB-v0 found a strong `global+best_multi_region` diagnostic EER of 0.06592775041050902, but that result selected regions and alpha on the same test protocol. RAB-v0.5 converts that signal into a calibrated, frozen protocol that separates region selection, config selection, and final testing.

## Previous RAB Round

- Final-D4 baseline EER: 0.07289326765188835
- RAB-v0 diagnostic EER: 0.06592775041050902
- RAB-v1/v2 learned block templates did not beat Final-D4.
- RAB-v3 protected template failed security guardrails, with unknown/revocation far from deploy thresholds.

## Leakage Control

Protocol A uses group holdout by `finger_id`: calibration/validation/test are disjoint finger groups. Cross-split impostor pairs are excluded rather than assigned by pair. Protocol B repeats the same discipline in 5-fold group CV. Region selection and threshold estimation use calibration only; validation selects the config; test evaluates the frozen config once.

## Split Summary

Protocol A counts:
`{'calibration': {'pairs': 2268, 'genuine': 126, 'impostor': 2142}, 'excluded_cross_split': {'pairs': 3528, 'genuine': 0, 'impostor': 3528}, 'validation': {'pairs': 252, 'genuine': 42, 'impostor': 210}, 'test': {'pairs': 252, 'genuine': 42, 'impostor': 210}}`

## Selected Config

`{'fusion_type': 'global_plus_FA_penalized_region', 'region_subset_size': 1, 'selected_regions': [7], 'alpha': 0.5, 'K': 0, 'max_drop': 0, 'w_max': 0.1, 'FA_penalty_lambda': 4.0, 'FR_penalty_lambda': 0.0, 'complexity_lambda': 0.0}`

The selected config was chosen by validation objective, not by test EER.

## Frozen Test Result

- frozen test operating error / test_eer: 0.06904761904761905
- oracle test EER, diagnostic only: 0.06904761904761902
- CV mean/std: 0.07476190476190477 / 0.013265131692556307
- Final-D4 baseline EER: 0.07289326765188835

## FA/FR Movement

- corrected_FA_count: 3
- corrected_FR_count: 1
- new_FA_count: 2
- new_FR_count: 2
- net_error_change: 0

## Security

- security_eval_available: False
- unknown_key_eer: nan
- revocation: nan
- note: pair-level block scores are unkeyed and do not contain key/version templates; unknown-key and revocation must be evaluated after keyed block-score support is added.

## Decision

- deploy_candidate: False
- strong_candidate: False
- diagnostic_candidate: True
- invalid_candidate: False

## Next Step

RAB-v4 NCT is still not recommended. The next useful step is RAB-v1.5 with aligned blocks: core-point or soft-attention region alignment, then reliability calibration on the aligned block scores. Stop reason: diagnostic only: calibrated fusion improves or probes region complementarity, but security guardrail is unavailable or FA/security guardrail is not satisfied

## Final Summary

deploy_candidate: False
diagnostic_candidate: True
recommend_region_alignment: True
recommend_reliability_calibration: True
recommend_rab_v1_5_aligned_blocks: True
recommend_rab_v4_nct: False
stop_reason: diagnostic only: calibrated fusion improves or probes region complementarity, but security guardrail is unavailable or FA/security guardrail is not satisfied
