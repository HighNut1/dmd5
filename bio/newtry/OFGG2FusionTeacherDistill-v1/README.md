# OFGG2FusionTeacherDistill-v1

Goal: move the calibrated OFG G2 score-fusion signal into a real
`FingerprintHashNet` checkpoint.

Teacher signal:

- Source: `OFGv1_G2_multichannel_epoch001`
- Selected score fusion from `OFGG2ScoreFusionCalibrated-v1`:
  `0.05*g2_soft_b10_sel + 0.95*g2_ternary_t02_sel`
- Normalization: robust parameters fitted on calibration pairs only.

Training scope:

- Uses DataHub standard PNG train images.
- Uses train-only OFG G2 embeddings as the teacher.
- Uses DataHub R0 replay train embeddings as a preserve/high-confidence guardrail.
- Does not use final test for training or checkpoint selection.

This scheme is still experimental: ternary distance is approximated with a
differentiable gated sign surrogate for the student.

