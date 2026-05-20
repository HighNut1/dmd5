# External Data Audit Report

This audit used local file discovery, real image reads, sha256/md5 hashes, pixel hashes, perceptual hashes, filename/path identity parsing, and small-sample prior debug only. No model training, no external downloads, no full orientation prior cache generation, and no source data edits were performed.

## Discovery

- FVC2002: found
- FVC2006: found
- NIST14: found

## Dataset Inventory and Identity

| dataset | images | readable | corrupt | subjects | fingers | supervised ready | ssl ready | prior feasible | role |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| FVC2002 | 3381 | 3381 | 0 | 210 | 210 | True | True | True | cross_database_validation,external_pretrain_ssl,external_pretrain_supervised,orientation_quality_pretrain,robustness_pretrain |
| FVC2004core | 800 | 800 | 0 | 100 | 100 | True | True | True | final_eval_forbidden,orientation_quality_pretrain |
| FVC2004enhance | 3360 | 3360 | 0 | 70 | 70 | True | True | True | current_protocol_finetune,final_eval_forbidden,orientation_quality_pretrain,robustness_pretrain |
| FVC2004merge | 800 | 0 | 800 | 0 | 0 | False | False | False | not_recommended_until_label_fixed |
| FVC2006 | 4548 | 4548 | 0 | 140 | 140 | True | True | True | cross_database_validation,external_pretrain_ssl,external_pretrain_supervised,orientation_quality_pretrain,robustness_pretrain |
| NIST14 | 8181 | 8172 | 9 | 0 | 0 | False | True | True | external_pretrain_ssl,not_recommended_until_label_fixed,orientation_quality_pretrain,robustness_pretrain |
| processed_test | 240 | 240 | 0 | 30 | 30 | True | True | True | final_eval_forbidden,orientation_quality_pretrain |
| processed_train | 3360 | 3360 | 0 | 70 | 70 | True | True | True | final_eval_forbidden,orientation_quality_pretrain,robustness_pretrain |
| raw_FVC2004 | 4474 | 0 | 4474 | 0 | 0 | False | False | False | robustness_pretrain |
| raw_FVC2004merge | 800 | 0 | 800 | 0 | 0 | False | False | False | not_recommended_until_label_fixed |

## Leakage

- Current FVC2004 test exact duplicates found anywhere in scanned candidates: True
- Current FVC2004 test near duplicates found anywhere in scanned candidates: True
- New external exact duplicates with FVC2004 test: 0
- New external near duplicates with FVC2004 test: 0
- External data safe for pretraining after excluding reserved FVC2004 protocol data: True

## Supervised vs SSL Use

- Suitable supervised external pretrain candidates: FVC2002, FVC2006
- Suitable SSL/prior pretrain candidates: FVC2002, FVC2006, NIST14
- NIST14 is treated cautiously: the observed files have sequential record ids, not reliable finger/impression labels, so it is SSL/prior only unless separate metadata is found.

## Orientation Prior Guidance

- Small-sample prior feasibility panels were generated with at most 20 images per dataset.
- Offline augmented/enhanced images must get their own orientation/quality priors. Do not reuse an original image prior for `_augN` or enhanced variants unless a later pixel-level alignment proof is added.
- Risk summary: {'FVC2002': 'medium', 'FVC2004core': 'low', 'FVC2004enhance': 'high', 'FVC2004merge': 'low', 'FVC2006': 'medium', 'NIST14': 'medium', 'processed_test': 'low', 'processed_train': 'high', 'raw_FVC2004': 'medium', 'raw_FVC2004merge': 'low'}

## Decision

For OFG-HashNet/RidgePrior-HashNet protocol safety, keep current FVC2004 Final-D4/R0 test isolated. Use current FVC2004 train only for current protocol fine-tuning or baseline continuation. After manual license checks, FVC2002 and FVC2006 are the first supervised external pretraining choices if no dataset-specific leakage rows contradict them. NIST14 should be used for SSL/prior pretraining only under the currently observed labels.

## Recommended Next Experiment

After manual license check, run SSL/pretraining on safe external manifests, then supervised pretrain on FVC2002/FVC2006 if labels remain parseable, and fine-tune/evaluate only through the current FVC2004 Final-D4/R0 protocol.

## Manifests

- fvc2004_current_train_manifest: 3360
- fvc2004_current_test_manifest: 240
- external_pretrain_manifest: 16101
- external_ssl_manifest: 16101
- external_supervised_manifest: 7047
- external_validation_manifest: 781
- excluded_or_unsafe_manifest: 10243
