# Experiment-Data Compatibility Audit

## 结论

- DataHub/v1 ready: `True`
- R0 DataHub replay passed: `True`
- OFG-v1 clean ablation ready: `True`
- External supervised pretrain ready: `True`
- External SSL pretrain ready: `True`
- FVC2004 final test leakage free: `True`
- Recommended next step: Run OFG-v1 clean ablation first.

## DataHub 输入

- DataHub root: `/root/autodl-tmp/cui/bio/DataHub/v1`
- decision json found: `True`
- required manifests found: `True`
- adapters found: `True`
- DataHub validation_passed: `True`
- DataHub split_leakage_free: `True`
- DataHub final_eval_isolated: `True`

## Manifest Profile

| manifest | images | readable images | readable priors | datasets | fingers | labels | num_classes needed | final eval forbidden |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| fvc2004_current_finetune_train | 3360 | 3360 | 3360 | `{"FVC2004train": 3360}` | 70 | 70 | 310 | 0 |
| fvc2004_current_final_test | 240 | 240 | 240 | `{"FVC2004test": 240}` | 30 | 30 | 240 | 240 |
| external_supervised_train_split | 6937 | 6937 | 6937 | `{"FVC2002": 2989, "FVC2006": 3948}` | 305 | 305 | 450 | 0 |
| external_supervised_val_split | 992 | 992 | 992 | `{"FVC2002": 392, "FVC2006": 600}` | 45 | 45 | 433 | 0 |
| external_ssl_train_split | 16101 | 16101 | 16101 | `{"FVC2002": 3381, "FVC2006": 4548, "NIST14": 8172}` | 350 | 350 | 450 | 0 |
| external_supervised_pretrain_manifest | 7929 | 7929 | 7929 | `{"FVC2002": 3381, "FVC2006": 4548}` | 350 | 350 | 450 | 0 |
| external_ssl_pretrain_manifest | 16101 | 16101 | 16101 | `{"FVC2002": 3381, "FVC2006": 4548, "NIST14": 8172}` | 350 | 350 | 450 | 0 |
| excluded_or_unsafe_manifest | 10243 | 0 | 0 | `{"FVC2004core": 560, "FVC2004merge": 800, "NIST14": 9, "processed_test": 240, "processed_train": 3360, "raw_FVC2004": 4474, "raw_FVC2004merge": 800}` | 0 | 0 | 0 | 10243 |

关键检查：
- `fvc2004_current_finetune_train` 应为 3360 张，供当前 FVC2004 protocol fine-tune 使用。
- `fvc2004_current_final_test` 应为 240 张，只用于 Final-D4/R0 final evaluation。
- `external_supervised_train/val` 只应包含 FVC2002/FVC2006。
- `external_ssl_train` 可以包含 FVC2002/FVC2006/NIST14。
- NIST14 不进入 supervised split，因为本轮只能解析顺序 record id，不能可靠解析 finger/impression。

## Label Space

- External supervised combined images: `7929`
- External supervised datasets: `['FVC2002', 'FVC2006']`
- External supervised unique fingers/classes: `350`
- 如果直接使用 `global_label_int`，classifier `num_classes` 至少需要 `450`。
- 更稳妥的做法是在训练 split 内建立 local remap；因为按 finger 分组划分 train/val 后，单个 split 的 label 不一定连续。

## Adapter Smoke Test

- overall passed: `True`
- `standard_rgb_dataset`: 已检查 FVC2004 current train 与 external supervised train，返回 `image_tensor, label, metadata`。
- `ofg_prior_dataset`: 已检查 FVC2004 current train/test，返回 image + ori_sin/ori_cos/quality + label + metadata，prior 无 NaN/Inf。
- `ssl_pair_dataset`: 已检查 external SSL train，并抽到 NIST14 样本；默认禁用 prior，避免增强视图与 prior 错位。

## Leakage Recheck

- FVC2004 final test in external train: `False`
- FVC2004 final test in external val: `False`
- FVC2004 final test in external SSL: `False`
- leakage free: `True`

## R0 DataHub Replay

本步骤只做前向推理和评估，不训练模型。使用 DataHub/v1 的 FVC2004 standard images 导出 R0 embeddings，再复算 full1024 与 frozen Final-D4 指标。

- checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- train embeddings: `/root/autodl-tmp/cui/bio/DataHub/v1_experiment_readiness/cache/r0_datahub_replay/train_embeddings.npz`
- test embeddings: `/root/autodl-tmp/cui/bio/DataHub/v1_experiment_readiness/cache/r0_datahub_replay/test_embeddings.npz`
- DataHub frozen D4 EER: `0.0727224958949097`
- DataHub full1024 EER: `0.07816091954022988`
- DataHub allpairs EER: `0.0927801724137931`
- DataHub overlap proxy: `0.056689453124999956`
- replay pass: `True`

通过条件中最硬的一条是 `abs(datahub_r0_frozen_d4_eer - 0.0727224958949097) <= 0.002`。如果该项失败，OFG training 必须阻塞，因为 DataHub standard image pipeline 已经让旧 baseline 发生不可接受漂移。

## Existing Experiment Code Scan

- high risk findings: `721`
- medium risk findings: `57`
- low risk findings: `3`

主要风险类型：
- `CTM-Net-v1` / `hardcoded_filename_identity_parser` / `high`: Use manifest subject_id/local_finger_id/global_finger_id instead.
- `CTM-Net-v1` / `hardcoded_fvc2004_processed_path` / `high`: Replace path constants with DataHub manifest/config arguments.
- `CTM-chaotic` / `hardcoded_filename_identity_parser` / `high`: Use manifest subject_id/local_finger_id/global_finger_id instead.
- `RawBinary-Backbone-TailImprove` / `hardcoded_filename_identity_parser` / `high`: Use manifest subject_id/local_finger_id/global_finger_id instead.
- `RawBinary-Backbone-TailImprove` / `hardcoded_fvc2004_processed_path` / `high`: Replace path constants with DataHub manifest/config arguments.
- `models` / `hardcoded_filename_identity_parser` / `high`: Use manifest subject_id/local_finger_id/global_finger_id instead.
- `models` / `hardcoded_fvc2004_processed_path` / `high`: Replace path constants with DataHub manifest/config arguments.
- `models` / `hardcoded_num_classes` / `high`: Infer num_classes from manifest labels or global_label_map.
- `CTM-Net-v1` / `hardcoded_dataset_class` / `medium`: Swap to DataHub adapters or wrap existing code around manifest rows.
- `CTM-chaotic` / `label_start_assumption` / `medium`: Use global_label_int or build an explicit split-local remap.
- `OFG-HashNet-v1` / `missing_experiment_dir` / `medium`: Create or point the audit to the intended experiment directory before integration.
- `RawBinary-Backbone-TailImprove` / `hardcoded_dataset_class` / `medium`: Swap to DataHub adapters or wrap existing code around manifest rows.
- `RawBinary-Backbone-TailImprove` / `label_start_assumption` / `medium`: Use global_label_int or build an explicit split-local remap.
- `models` / `imagenet_normalize` / `low`: Retain for ResNet34/RawBinary/CTM unless a new backbone policy is introduced.

旧实验接 DataHub 时最需要处理的是硬编码路径、`num_classes=70/100`、FVC 文件名 parser，以及默认从 `data/processed/train/test` 取数据的假设。ImageNet Normalize 与 224x224 本身和 DataHub adapter 是兼容的。

## Experiment Compatibility Matrix

| experiment | manifest | adapter | images | fingers | num_classes | ready | action |
|---|---|---|---:|---:|---:|---|---|
| current_final_d4_eval | `manifests/splits/fvc2004_current_final_test.csv` | `standard_rgb_dataset` | 240 | 30 | 240 | `True` | ready |
| current_fvc2004_finetune | `manifests/splits/fvc2004_current_finetune_train.csv` | `standard_rgb_dataset or ofg_prior_dataset` | 3360 | 70 | 310 | `True` | ready |
| ofg_v1_clean_ablation | `fvc2004_current_finetune_train + fvc2004_current_final_test` | `ofg_prior_dataset` | 3600 | 100 | 310 | `True` | ready |
| external_supervised_pretrain | `external_supervised_train_split + external_supervised_val_split` | `standard_rgb_dataset or ofg_prior_dataset` | 7929 | 350 | 450 | `True` | Use computed num_classes/remap; final-test leakage is clear. |
| external_ssl_pretrain | `external_ssl_train_split.csv` | `ssl_pair_dataset` | 16101 | 350 | 0 | `True` | ready; prior is disabled for augmented SSL views |
| nist14_supervised | `none` | `none` | 0 | 0 | 0 | `False` | forbidden: NIST14 identity/finger metadata is not reliable in this audit. |
| old_rawbinary_experiment_with_datahub | `fvc2004_current_finetune_train or external_supervised_train_split` | `standard_rgb_dataset` | 3360 | 70 | 310 | `False` | Resolve hardcoded path/num_classes/parser findings before old-code integration. |
| old_ctm_eval_with_datahub | `fvc2004_current_final_test.csv` | `standard_rgb_dataset or exported embeddings npz` | 240 | 30 | 0 | `False` | R0 replay must pass; old CTM configs also contain hardcoded paths/config assumptions. |

## Answers

1. 新增数据后，各类实验可以从数据层使用 DataHub；是否能直接运行旧代码取决于硬编码路径/label 修改是否完成。
2. RawBinary/ResNet34/hash head 使用 `standard_rgb_dataset`；OFG-HashNet 使用 `ofg_prior_dataset`；SSL 使用 `ssl_pair_dataset`。
3. 当前 FVC2004 fine-tune 使用 `fvc2004_current_finetune_train.csv`；final eval 使用 `fvc2004_current_final_test.csv`。
4. External supervised pretrain 使用 `external_supervised_train_split.csv` 和 `external_supervised_val_split.csv`，数据只来自 FVC2002/FVC2006。
5. External SSL/prior pretrain 使用 `external_ssl_train_split.csv`，可包含 NIST14，但不依赖 label。
6. NIST14 禁止 supervised，因为当前没有可靠 finger/impression identity。
7. FVC2004 final test 未进入 external train/val/SSL manifest，且 DataHub 已将 final eval 隔离。
8. R0 replay 是否对齐由上面的 metrics 和 pass 字段决定；失败则不能启动 OFG-v1。
9. 若 replay 通过，下一步先跑 OFG-v1 clean ablation；若失败，先定位 DataHub 224 标准化与旧输入 pipeline 的差异。

