# ExternalSupervisedPretrain-v1

External supervised adaptation using DataHub/v1.

## Goal

Test whether supervised FVC2002/FVC2006 data can improve the 1024-d prebinary representation before returning to the frozen FVC2004 final-test protocol.

## Protocol

- Inputs:
  - external supervised train/val manifests from DataHub/v1
  - FVC2004 current fine-tune train manifest
  - FVC2004 current final-test manifest
- Final test remains final-eval only.
- Start from the aligned iter2_mix checkpoint.
- Replace the classifier for external labels during external training.
- Replace the classifier again for FVC2004 global labels during fine-tuning.
- Export FVC2004 train/test prebinary embeddings and evaluate with `newtry/common/evaluate_embeddings.py`.

