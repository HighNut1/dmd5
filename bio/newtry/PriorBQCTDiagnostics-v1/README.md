# PriorBQCTDiagnostics-v1

Purpose: re-evaluate the strongest historical BQCT-v1 diagnostic checkpoints inside the newtry workspace with the shared frozen Final-D4 evaluator.

This does not train a new model. It checks whether prior low Final-D4 EER checkpoints remain useful under the current unified metrics and guardrails.

Candidates:

- `M2_margin_mid_batch10`: historical Final-D4 EER around `0.072507`, full1024 gate around baseline.
- `M2_margin_mid_batch20`: historical Final-D4 EER around `0.072309`, but full1024 gate worsened.

