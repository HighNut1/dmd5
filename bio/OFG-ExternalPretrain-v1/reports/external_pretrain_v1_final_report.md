# OFG-ExternalPretrain-v1 Final Report

## Executive Summary

- DataHub correctly attached: `True`
- External supervised only FVC2002/FVC2006: `True`
- NIST14 excluded from supervised: `True`
- Label remap passed: `True`
- Dataloader smoke passed: `True`
- R0 replay valid: `True`
- Best experiment/checkpoint: `G3_OFG_Multichannel_External_Pretrain_FVC2004_Finetune` / `finetune_epoch001`
- Best frozen D4 EER: `0.09814449917898195`
- Minimum pass / deploy / strong: `False` / `False` / `False`

## Data And Labels

- External supervised pretrain used only `external_supervised_train_split.csv` and `external_supervised_val_split.csv`.
- FVC2004 final test was used only in replay/final checkpoint evaluation, never in external supervised training.
- CE labels used split-local remaps: external train+val share one map; FVC2004 finetune train uses an independent 70-class map.
- `global_label_int`, `global_finger_id`, `local_finger_id`, and `dataset_name` are preserved as metadata, not CE targets.
- SSL, CTM selected-bit loss, RAB hard-pair, NCT, OFG-v2 attention, and new augmentation generation were not used.

## R0 Replay

- Frozen D4 EER: `0.07266174055829228`
- Full1024 EER: `0.07816091954022988`
- Allpairs EER: `0.0927801724137931`
- Overlap proxy: `0.056689453124999956`

## Checkpoint Results

| group | checkpoint | frozen D4 EER | full1024 EER | allpairs EER | overlap | bit flip | selected flip | new FA | corrected FA | min pass | diagnostic |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| G0_R0_DataHub_Replay | r0_replay | 0.07266174055829228 | 0.07816091954022988 | 0.0927801724137931 | 0.056689453124999956 | 0.0 | 0.0 | 0.0 | 0.0 | `True` | `True` |
| G2_RGB_External_Pretrain_FVC2004_Finetune | finetune_epoch001 | 0.10275041050903119 | 0.11822660098522167 | 0.10448994252873563 | 0.06840820312499996 | 0.19632568359375 | 0.19147135416666666 | 743.94 | 164.76 | `False` | `True` |
| G3_OFG_Multichannel_External_Pretrain_FVC2004_Finetune | finetune_epoch001 | 0.09814449917898195 | 0.09474548440065682 | 0.10021551724137931 | 0.076171875 | 0.18065185546875 | 0.17611762152777777 | 707.25 | 225.53 | `False` | `True` |

## External Pretrain

- `G1_RGB_External_Pretrain` best external checkpoint: `external_epoch001` with val loss `7.957597178797568` and val acc `0.0`.
- `G3_OFG_Multichannel_External_Pretrain_FVC2004_Finetune` best external checkpoint: `external_epoch001` with val loss `7.9506711344565115` and val acc `0.0`.
- `G4_OFG_Dualstream_External_Pretrain_FVC2004_Finetune` was implemented but not run in the default group list.

## Answers

1. DataHub 是否正确接入：`True`。
2. external supervised 数据是否只包含 FVC2002/FVC2006：`True`。
3. NIST14 是否被排除出 supervised：`True`。
4. label remap 是否正确：`True`；external 类数 `350`，FVC2004 类数 `70`。
5. R0 是否复现：`True`。
6. RGB external pretrain 是否有帮助：`False`；G2 best frozen D4 `0.10275041050903119`。
7. OFG multichannel external pretrain 是否有帮助：`True`；G3 best frozen D4 `0.09814449917898195`。
8. OFG dualstream external pretrain 是否有帮助：`not_run`；G4 best frozen D4 `None`。
9. full1024 / Final-D4 / allpairs / overlap 是否改善：best full1024 `0.09474548440065682`，Final-D4 `0.09814449917898195`，allpairs `0.10021551724137931`，overlap `0.076171875`。
10. bit drift 是否受控：bit flip `0.18065185546875`，selected flip `0.17611762152777777`。
11. 是否引入 new_FA：best new_FA `707.25`，corrected_FA `225.53`。
12. 是否建议继续 NIST14 SSL：`False`。
13. 是否建议继续 OFG-v2 attention：`True`。
14. 是否建议停止 OFG 方向：`False`；原因 `Checkpoint-specific security was not run; deploy labels are blocked even if biometric metrics improve.`。
