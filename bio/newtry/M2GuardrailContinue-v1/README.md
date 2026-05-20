# M2GuardrailContinue-v1

Purpose: continue the historical `M2_margin_mid_batch10` checkpoint for a few very small steps to search between the clean deploy-like batch10 point and the lower-CTM but full1024-worse batch20 point.

Protocol:

- Start checkpoint: `BQCT-Guided-Margin-Retrain-v1/checkpoints/M2_margin_mid_batch10.pth`.
- Training data: canonical FVC2004 train split used by the BQCT-v1 exporter.
- Loss: original `HashLoss` plus prebinary margin loss with the historical M2 settings.
- No selected-bit/final-test tuning.
- Save short continuation checkpoints and evaluate each with `newtry/common/evaluate_embeddings.py`.

