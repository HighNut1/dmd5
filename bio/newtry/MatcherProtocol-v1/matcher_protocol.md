# MatcherProtocol-v1

## Purpose

`MatcherProtocol-v1` defines a complete protected matching system around the
best score-level signal found in `newtry`:

```text
score = 0.05 * g2_soft_b10_sel + 0.95 * g2_ternary_t02_sel
```

The current best calibrated score-level final EER is
`0.06683087027914614`, but that result is not yet a deployable system because
threshold transfer and security have not been revalidated for the soft/ternary
matcher. This protocol is the frozen interface for those next checks.

## Claim Boundary

This protocol does not claim to invent the original CTM/SSTM style pipeline.
It keeps the existing fingerprint hash and protected-template framing as the
baseline system context, and adds a reliability-aware soft/ternary matcher on
top of the OFG G2 score source.

The new contribution under test is:

- a selected-dimension soft confidence score,
- a selected-dimension ternary valid-bit score,
- a fixed calibrated fusion of those two scores,
- a threshold-transfer and security evaluation protocol for the resulting
  protected matcher.

## Inherited Components

- Fingerprint image preprocessing and identity/pair protocol.
- Existing key/version concept used by the protected matching pipeline.
- Existing selected-dimension protocol, currently `selected_finald4`.
- Existing final protocol split: calibration/development decisions must not use
  final test labels or final test threshold search.

## New System Variants

### System-A: Full Soft/Ternary Score Prototype

System-A is the performance-first prototype. It is allowed to use selected
continuous prebinary confidence values or equivalent soft-score inputs from OFG
G2. It is used to test whether the `0.06683` signal survives as a defined
matcher with frozen threshold selection.

System-A is not deploy-ready until it passes `ScoreSystemSecurity-v1`, because
continuous confidence values may leak more information than hard binary codes.

### System-B: Quantized Confidence / Ternary Protected Variant

System-B is the protected-template-oriented variant. It should not retain raw
continuous prebinary values. It stores:

- ternary signs in `{-1, 0, +1}`,
- a valid-bit mask,
- quantized confidence bins,
- key/version metadata,
- optional inherited sketch or salt fields if the baseline protected pipeline
  requires them.

System-B may have weaker EER than System-A, but it is the candidate for a
security-conscious protected matching system.

## Enrollment

Enrollment input:

- fingerprint image,
- subject/finger identifier,
- matcher system id (`System-A` or `System-B`),
- model id (`OFG_G2` for this protocol),
- selected-dimension id (`selected_finald4`),
- key/version id.

Enrollment steps:

1. Run the image through the frozen OFG G2 source model.
2. Extract the prebinary vector `z`.
3. Select dimensions using the frozen `selected_finald4` index set associated
   with the key/version id.
4. Build the stored template according to the chosen system variant.
5. Store threshold configuration only as a reference to a frozen threshold
   artifact. The threshold must not be estimated from final test.

System-A enrollment template:

- `system_id`
- `model_id`
- `selected_dim_id`
- `key_version_id`
- selected prebinary values or equivalent soft-score inputs
- ternary signs at tau `0.02`
- valid-bit mask
- score-normalization version if used

System-B enrollment template:

- `system_id`
- `model_id`
- `selected_dim_id`
- `key_version_id`
- ternary signs at tau `0.02`
- valid-bit mask
- quantized confidence bins
- optional inherited sketch/salt/protection metadata

## Probe Matching

Probe input:

- probe fingerprint image,
- claimed enrollment/template id,
- key/version id supplied by the matching session,
- frozen matcher threshold id.

Probe steps:

1. Run the probe image through the same frozen OFG G2 source.
2. Extract and select the same dimensions used at enrollment.
3. Generate probe soft values, ternary signs, and valid mask.
4. Compute the soft score component.
5. Compute the ternary score component.
6. Compute the fixed fusion score.
7. Compare the fusion score with the frozen threshold.

Lower distance-like scores mean stronger match. Any implementation that flips
the sign must record that in `score_fusion_spec.json` and in the threshold
artifact.

## Score Components

### Soft Score

The soft score uses selected prebinary confidence values from OFG G2. For the
fixed `g2_soft_b10_sel` component, the intended distance-like form is:

```text
soft_b10_distance = mean((1 - tanh(10 * z_enroll) * tanh(10 * z_probe)) / 2)
```

The mean is taken over the frozen selected dimensions. If the calibrated
artifact uses a robust normalization layer, its parameters must be fitted on
calibration/development data only and saved with the threshold artifact.

### Ternary Score

The ternary score converts each selected value to:

```text
sign(z, tau) = -1 if z < -tau
               0 if abs(z) <= tau
              +1 if z > tau
```

For the fixed `g2_ternary_t02_sel` component, `tau = 0.02`.

Only dimensions where enrollment and probe are both non-zero are compared.
The distance is the mismatch rate over those shared valid dimensions. If there
are no shared valid dimensions, the implementation must emit an invalid-pair
flag and use the documented fallback distance `0.5`.

### Fixed Fusion

The v1 fusion weights are frozen:

```text
fusion_score = 0.05 * g2_soft_b10_sel + 0.95 * g2_ternary_t02_sel
```

No new fusion-weight search is allowed in `ThresholdTransfer-v1`.

## Threshold Freezing

Threshold selection must use calibration/development data only.

Required threshold artifacts:

- calibration threshold,
- validation threshold,
- hard-validation threshold if available,
- nested-fold thresholds if available,
- final optimal threshold for reporting only,
- final frozen-threshold FAR,
- final frozen-threshold FRR,
- final frozen-threshold balanced error,
- threshold transfer gap.

The final test split can be used to report performance under a frozen threshold
and to compute the final optimal EER as a reference. It must not be used to
choose the deployed threshold.

## Security Evaluation

`ScoreSystemSecurity-v1` must evaluate System-A and System-B separately.

Required tasks:

- unknown-key EER,
- stolen-key EER,
- revocation/unlinkability,
- cross-version distance,
- template leakage proxy,
- confidence/mask leakage analysis.

System-A may pass as a performance prototype even if it is not deployable.
System-B is the candidate deploy path if its protected-template leakage is
acceptable and its EER remains competitive with the baseline.

## Success Criteria

Strong success:

- System-A final optimal EER `< 0.07`,
- frozen-threshold balanced error close to final optimal EER,
- final frozen-threshold FAR/FRR not severely imbalanced,
- unknown-key EER `<= 0.001`,
- revocation/unlinkability `>= 0.396`,
- allpairs does not collapse relative to baseline.

Medium success:

- System-A remains sub-7 with a stable threshold,
- security is measurable but not yet complete,
- System-B is close to the Final-D4 baseline.

Failure:

- final optimal EER is sub-7 but frozen-threshold FAR/FRR collapses,
- security cannot be evaluated,
- template leakage is clearly worse than the protected baseline.

In the failure case, `OFGG2ScoreFusionCalibrated-v1` should be reported as a
score-space upper bound and a hard-binary CTM bottleneck analysis, not as a
deployable protected matching system.
