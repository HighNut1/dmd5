# OFGScoreDataHubDistill-v1

Goal: distill the OFG G2 score-level signal into the real `FingerprintHashNet`
while training and exporting on the same DataHub standard PNG domain used by
OFG.

Why this exists:

- `ScoreFusionDiagnostic-v1` found a sub-7 diagnostic component:
  `ofg_g2_w2_sel` EER `0.06748768472906404`.
- `OFGScoreTeacherDistill-v1` trained on the older canonical BMP loader and did
  not absorb enough of that signal; best real-model Final-D4 was still around
  `0.07224`.
- This scheme removes that input-domain mismatch by using
  `DataHub/v1/manifests/splits/fvc2004_current_finetune_train.csv` and
  `fvc2004_current_final_test.csv` directly.

Protocol notes:

- No final-test labels or pairs are used during training.
- Train-only OFG G2 embeddings provide pairwise weighted-distance targets.
- DataHub R0 replay train embeddings provide a preserve/high-confidence guardrail.
- Evaluation uses `newtry/common/evaluate_embeddings.py` with the frozen
  Final-D4-style evaluator.

