# ScoreFusionDiagnostic-v1 Report

## Purpose

Check whether a sub-7% signal exists in the current representation pool through score-level fusion.

## Result

- Best single component: `ofg_g2_w2_sel`
- Best single-component EER: `0.06748768472906404`
- Best fusion: `0.60 * ofg_g2_w05_full + 0.40 * ofg_g2_soft_b10_sel`, robust-normalized
- Best fusion EER: `0.06403940886699508`
- Best fusion allpairs EER: `0.09076867816091955`

## Status

This is diagnostic only. Fusion weights/components were selected on the final protocol distances, so this is not a deployable calibrated method.

The important takeaway is that sub-7% signal exists, but it currently comes from OFG/score-level behavior rather than from the real CTM teacher-distilled checkpoint.

