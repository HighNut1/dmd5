# HeadMarginDecorr-v1

Lightweight front-end refinement from the aligned `iter2_mix` checkpoint.

The goal is to improve the 1024-d prebinary representation, not to add another post-hoc repair layer.

## Method

- Load aligned Final-D4/R0 checkpoint.
- Freeze the ResNet backbone for the first attempt.
- Train the hash head/classifier with:
  - original hash loss
  - prebinary margin loss
  - soft batch same-user pull
  - soft batch impostor floor
  - soft bit decorrelation
  - high-confidence preservation against the reference checkpoint
- Export train/test prebinary embeddings.
- Evaluate with shared `newtry/common/evaluate_embeddings.py`.

