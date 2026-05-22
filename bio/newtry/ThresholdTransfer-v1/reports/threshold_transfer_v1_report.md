# ThresholdTransfer-v1 Report

## Fixed System

- Candidate: `0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel`
- Normalization: `robust` fit on calibration only
- Fusion weights changed: `False`
- Final test used for threshold selection: `False`

## Final Optimal Reference

- Final optimal EER: `0.06683087027914614`
- Final optimal threshold: `-1.4001063108444214`
- Final allpairs EER: `0.09102011494252873`

## Primary Frozen Threshold

- Source: `calibration_random`
- Threshold: `-3.942713499069214`
- Final FAR: `0.00016420361247947455`
- Final FRR: `0.9619047619047619`
- Final balanced error: `0.4810344827586207`
- Threshold gap vs final optimal: `2.5426071882247925`

## Best Allowed Frozen Threshold Diagnostic

- Source: `calibration_random`
- Threshold: `-3.942713499069214`
- Final FAR: `0.00016420361247947455`
- Final FRR: `0.9619047619047619`
- Final balanced error: `0.4810344827586207`

## Decision

- Threshold transfer pass: `False`
- Reason: primary calibration threshold is far from the final optimal threshold and produces a highly imbalanced final operating point

## Next

- Do not claim deploy-ready System-A yet.
- If continuing, run `ScoreSystemSecurity-v1` as a risk audit, but the current frozen-threshold result already shows the operating point is not stable.
