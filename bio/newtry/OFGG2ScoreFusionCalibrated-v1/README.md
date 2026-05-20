# OFGG2ScoreFusionCalibrated-v1

Goal: test whether the OFG G2 sub-7 score-level signal can be selected with a
frozen calibration/validation rule before touching final test.

Scope:

- This is a score-level verification scheme, not a new backbone checkpoint.
- Candidate pool is fixed to one source: `OFGv1_G2_multichannel_epoch001`.
- Candidates are predeclared G2 distance views and pairwise fusions.
- Normalization parameters are fitted on calibration only.
- Selection uses validation EER first, then validation separation margin.
- Final test is evaluated once after selection.

Why this is separate from `ScoreFusionDiagnostic-v1`:

- `ScoreFusionDiagnostic-v1` selected components and weights directly on final
  protocol distances, so it was diagnostic-only.
- This scheme uses the existing train-derived calibration/validation split from
  `ConfidenceWeighted-CTM-Calibrated-v1` for selection.

