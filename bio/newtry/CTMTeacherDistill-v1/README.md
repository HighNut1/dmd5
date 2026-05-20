# CTMTeacherDistill-v1

Goal: turn the strong `Joint v1 / J2_layer4_fixed_mask_epoch4` embedding-level proxy signal into a real image-level checkpoint.

Teacher:

- Train-only teacher embeddings: `CTM-Aware Joint Binary Retrain/v1/embeddings/J2_layer4_fixed_mask_epoch4/train_embeddings.npz`
- Baseline preserve embeddings: `BQCT-Guided-Margin-Retrain-v1/embeddings/Z0_no_train_export_no_train/train_embeddings.npz`
- Fixed selected mask: `CTM-Aware Joint Binary Retrain/v1/masks/cycle0_mask.json`

Protocol:

- Initialize from the aligned checkpoint.
- Train only on canonical FVC2004 train images.
- Distill selected-bit teacher soft/z targets while preserving global baseline z and high-confidence signs.
- Evaluate exported train/test embeddings with `newtry/common/evaluate_embeddings.py`.

