# MatcherProtocol-v1 Decision Report

## Status

- Protocol defined: `True`
- Model training run: `False`
- Checkpoint modified: `False`
- Fusion weights changed: `False`
- Final test used for new selection: `False`

## Purpose

This phase defines the minimum system wrapper for the
`OFGG2ScoreFusionCalibrated-v1` sub-7 score-level signal. The goal is to make
the next experiments answer system questions rather than continue model
guesswork:

1. Is the matcher protocol well defined?
2. Does a frozen threshold transfer to final test?
3. Can the soft/ternary matcher be evaluated as a protected system?

## Defined Systems

### System-A

Full soft/ternary score prototype. It keeps enough selected soft confidence
information to reproduce the best fixed G2 fusion. This is the performance
upper-bound system and is not deploy-ready until security is re-evaluated.

### System-B

Quantized confidence plus ternary protected variant. It stores ternary signs,
valid masks, quantized confidence bins, and key/version metadata instead of raw
continuous confidence values. This is the deploy-oriented path if System-A
shows security risk.

## Frozen Score Rule

```text
score = 0.05 * g2_soft_b10_sel + 0.95 * g2_ternary_t02_sel
```

No new fusion-weight search is allowed in the next phase.

## Required Next Experiment

Run `ThresholdTransfer-v1` with the fixed score rule and report:

- calibration threshold,
- validation threshold,
- hard-validation threshold,
- nested fold thresholds if available,
- final optimal threshold as reference only,
- final frozen-threshold FAR,
- final frozen-threshold FRR,
- final frozen-threshold balanced error,
- threshold transfer gap.

## Security Follow-Up

Run `ScoreSystemSecurity-v1` separately for System-A and System-B:

- unknown-key EER,
- stolen-key EER,
- revocation/unlinkability,
- cross-version distance,
- template leakage proxy,
- confidence/mask leakage analysis.

## Decision

Proceed to `ThresholdTransfer-v1` before any new model training. If frozen
threshold transfer fails, keep `0.06683087027914614` as a score-space upper
bound rather than a protected-system result. If threshold transfer holds, move
to `ScoreSystemSecurity-v1`.
