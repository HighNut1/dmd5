# OFGScoreTeacherDistill-v1

Goal: use the sub-7% OFG G2 diagnostic signal as a train-only pairwise teacher for the real HashNet model.

Teacher:

- OFG G2 multichannel train embeddings: `OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/train_embeddings.npz`
- Target score: confidence-weighted selected Final-D4-style Hamming with `w_max=2.0`
- Training alignment: OFG metadata `original_image_path` -> canonical FVC2004 train image path.

Protocol:

- Train only on canonical FVC2004 train images.
- Do not use final-test labels or final-test scores in training.
- Evaluate exported real-model embeddings with `newtry/common/evaluate_embeddings.py`.

