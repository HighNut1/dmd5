# DataHub v1 Report

DataHub/v1 is a data engineering layer only. No model training, no external downloads, no source-data moves, and no source-data edits were performed.

## Inputs

- Used datasets: FVC2004 current protocol data, FVC2002, FVC2006, NIST14, plus excluded duplicate/unreadable FVC2004-related folders for bookkeeping.
- Previous audit files loaded: 13
- Missing previous audit files: 0
- Fallback scan used: False
- Manual license check is required because no license/usage metadata was found in the scanned dataset roots.

## Dataset Roles

- FVC2004 current train: `FVC2004enhance/train`, used only for current Final-D4/R0 fine-tune. It contains `_orig` plus offline `_augN` images.
- FVC2004 final test: `FVC2004core/test`, used only for final evaluation and forbidden from all training/pretraining.
- FVC2002: external supervised pretrain, external SSL pretrain, orientation/quality pretrain, and cross-database validation.
- FVC2006: external supervised pretrain, external SSL pretrain, orientation/quality pretrain, and cross-database validation.
- NIST14: external SSL/prior/robustness pretrain only. It is excluded from supervised verification because only sequential record ids were observed.
- `processed_test` is a reserved duplicate of FVC2004 test; `processed_train` is a duplicate of FVC2004enhance/train; both are excluded from training manifests.
- FVC2004merge/raw_FVC2004/raw_FVC2004merge are excluded when unreadable or label-unusable.

## Counts

| dataset | rows seen | standard images | supervised | SSL | fingers | imp min/mean/max | excluded |
|---|---:|---:|---:|---:|---:|---:|---:|
| FVC2002 | 3381 | 3381 | 3381 | 3381 | 210 | 8/8.00/8 | 0 |
| FVC2004core | 560 | 0 | 0 | 0 | 0 | 0/0.00/0 | 560 |
| FVC2004merge | 800 | 0 | 0 | 0 | 0 | 0/0.00/0 | 800 |
| FVC2004test | 240 | 240 | 240 | 0 | 30 | 8/8.00/8 | 0 |
| FVC2004train | 3360 | 3360 | 3360 | 0 | 70 | 8/8.00/8 | 0 |
| FVC2006 | 4548 | 4548 | 4548 | 4548 | 140 | 12/12.00/12 | 0 |
| NIST14 | 8181 | 8172 | 0 | 8172 | 0 | 0/0.00/0 | 9 |
| processed_test | 240 | 0 | 0 | 0 | 0 | 0/0.00/0 | 240 |
| processed_train | 3360 | 0 | 0 | 0 | 0 | 0/0.00/0 | 3360 |
| raw_FVC2004 | 4474 | 0 | 0 | 0 | 0 | 0/0.00/0 | 4474 |
| raw_FVC2004merge | 800 | 0 | 0 | 0 | 0 | 0/0.00/0 | 800 |

## Preprocessing

- Each usable source image was read as grayscale.
- FVC2004 protocol images already at 224x224 were preserved without crop to avoid changing the current protocol pixel geometry.
- External images used optional foreground crop, aspect-ratio preserving resize, and centered padding to 224x224.
- Standard images were saved as PNG under `processed/*_224/`.
- No random augmentation was applied while creating standard images.

## Priors

- Priors were generated from `standard_image_path`, not from the original source image.
- Each prior `.npz` contains `ori_sin`, `ori_cos`, `quality`, `foreground`, and `metadata`.
- Every augmented, derived, or external image receives its own prior file.
- No original-image prior was reused for `_augN`, enhanced, or feature-derived images.
- FVC2004enhance/processed_train prior risk is high because offline geometric augmentation changes ridge orientation alignment; DataHub avoids this by generating prior from the final 224x224 standard image for each augmented sample.

## Augmentation

- 本轮未实际生成增强图，只定义增强策略。
- Safe supervised policy: brightness/contrast, mild Gaussian noise, mild blur, and optional small rotation only when prior is recomputed after augmentation.
- SSL policy: crop, contrast, blur, noise, small rotation, and cutout.
- If OFG prior is enabled with future augmentation, the prior must be regenerated from each augmented image or jointly transformed with the image.
- Elastic transform is not recommended in v1 unless augmentation-specific prior recomputation is added.

## Splits

- External supervised train/val uses FVC2002 and FVC2006 only, grouped by `global_finger_id` so one finger cannot appear in both train and validation.
- NIST14 enters only the external SSL/prior split.
- FVC2004 current train is written to `fvc2004_current_finetune_train.csv`.
- FVC2004 current test is written to `fvc2004_current_final_test.csv` and remains final-evaluation only.
- Split leakage free: True

## Leakage Controls

- FVC2004 test paths are excluded from external supervised/SSL manifests.
- `processed_test` duplicate paths are kept in excluded/reserved manifests only.
- Previous exact/near duplicate audit found no new external FVC2002/FVC2006/NIST14 duplicates against FVC2004 test.
- DataHub split leakage check confirms no FVC2004 final-test identity overlap with fine-tune train and no external train/val finger overlap.

## Adapters

- `adapters/standard_rgb_dataset.py` returns `image_tensor, label, metadata` for RawBinary/CTM/Final-D4 style experiments.
- `adapters/ofg_prior_dataset.py` returns `image_tensor, ori_sin, ori_cos, quality, label, metadata` for OFG-HashNet.
- `adapters/ssl_pair_dataset.py` returns `view1, view2, metadata` for SSL pretraining and disables prior by default for augmented views.
- These adapters are generated only inside DataHub/v1 and can be imported by adding `/root/autodl-tmp/cui/bio/DataHub/v1/adapters` to `PYTHONPATH`.

## Manifest Counts

- datahub_master_manifest.csv: 29944
- excluded_or_unsafe_manifest.csv: 10243
- external_orientation_quality_pretrain_manifest.csv: 16101
- external_ssl_pretrain_manifest.csv: 16101
- external_supervised_pretrain_manifest.csv: 7929
- external_validation_manifest.csv: 992
- fvc2004_current_test_manifest.csv: 240
- fvc2004_current_train_manifest.csv: 3360

## Validation

- Validation passed: True
- Standard images written: 19701
- Prior files written: 19701
- Adapter smoke tests passed: True

## Recommended Next Experiments

Experiment A: OFG-v1 clean ablation
- Use `manifests/splits/fvc2004_current_finetune_train.csv` with `ofg_prior_dataset`.
- Final evaluation uses `manifests/splits/fvc2004_current_final_test.csv`.
- Do not use external data. Purpose: isolate whether OFG prior injection itself helps.

Experiment B: External supervised pretrain
- Use FVC2002 + FVC2006 from `manifests/splits/external_supervised_train_split.csv`.
- Pretrain backbone/hash head, then fine-tune on FVC2004 current train and final-evaluate on FVC2004 current test.

Experiment C: NIST14 SSL/prior pretrain
- Use `manifests/splits/external_ssl_train_split.csv` without identity labels.
- Run SSL/prior pretraining, then return to FVC2004 fine-tune/eval.
