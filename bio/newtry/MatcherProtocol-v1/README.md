# MatcherProtocol-v1

This folder defines the minimum system protocol needed to turn the
`OFGG2ScoreFusionCalibrated-v1` score-level result into a testable protected
matching system.

## Scope

- No model training.
- No checkpoint changes.
- No fusion-weight search.
- No final-test threshold selection.

The goal is to define the matcher before running the next experiments:

1. `ThresholdTransfer-v1`: freeze threshold from calibration/development only.
2. `ScoreSystemSecurity-v1`: evaluate unknown-key, stolen-key, revocation,
   cross-version, and template leakage behavior.

## System Variants

- `System-A`: full soft/ternary score prototype. This is the performance upper
  bound for the fixed G2 soft/ternary fusion.
- `System-B`: quantized confidence plus ternary protected variant. This is the
  deploy-oriented variant to be finalized after the first security pass.

## Artifacts

- `matcher_protocol.md`
- `enrollment_template_spec.json`
- `probe_matching_spec.json`
- `score_fusion_spec.json`
- `security_task_spec.json`
- `reports/protocol_decision_report.md`
