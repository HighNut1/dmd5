# NoBinarization-Diagnostic-v1 Report

## Executive Summary

- 本轮没有训练模型，只读取已有 embeddings 并做 verification diagnostics。
- Evaluated embeddings: `6`
- Final-D4 selected resources available: `True`
- Best method: `OFGv1_G2_multichannel_epoch001__confidence_weighted_hamming__w2__selected_finald4`
- Best EER: `0.06748768472906404`
- Deploy candidate: `False`
- Recommend next experiment: `Confidence-weighted CTM diagnostic`

## Evaluated Checkpoints

- `R0_DataHub_Replay` from `DataHub/v1_experiment_readiness` / `r0_replay`
- `OFGv1_G2_multichannel_epoch001` from `OFG-HashNet-v1` / `G2_OFG_multichannel/epoch001`
- `OFGv1_G3_dualstream_epoch001` from `OFG-HashNet-v1` / `G3_OFG_dualstream_gate/epoch001`
- `OFGv1_G1_RGB_epoch001` from `OFG-HashNet-v1` / `G1_RGB_train_control/epoch001`
- `ExternalV1_G2_RGB_finetune_epoch001` from `OFG-ExternalPretrain-v1` / `G2_RGB_External_Pretrain_FVC2004_Finetune/finetune_epoch001`
- `ExternalV1_G3_OFG_finetune_epoch001` from `OFG-ExternalPretrain-v1` / `G3_OFG_Multichannel_External_Pretrain_FVC2004_Finetune/finetune_epoch001`

## Best By Representation

| family | method | representation | EER | AUC | allpairs EER | overlap |
|---|---|---|---:|---:|---:|---:|
| hard | R0_DataHub_Replay__hard_binary_sign__selected_finald4 | hard_binary_sign | 0.07520525451559934 | 0.9773563218390805 | 0.09152298850574712 | 0.061197906732559204 |
| soft | OFGv1_G2_multichannel_epoch001__soft_tanh_beta__b50__full1024 | soft_tanh_beta | 0.07372742200328407 | 0.9765196653373993 | 0.09094827586206897 | 0.06135511100292207 |
| continuous | OFGv1_G2_multichannel_epoch001__continuous_raw_cosine__selected_finald4 | continuous_raw_cosine | 0.07536945812807881 | 0.9769739619985927 | 0.08577586206896552 | 0.14412402510643002 |
| weighted | OFGv1_G2_multichannel_epoch001__confidence_weighted_hamming__w2__selected_finald4 | confidence_weighted_hamming | 0.06748768472906404 | 0.9771014152787552 | 0.08922413793103448 | 0.08360084965825076 |
| ternary | OFGv1_G2_multichannel_epoch001__ternary_code__tau0.1__selected_finald4 | ternary_code | 0.07142857142857142 | 0.9765591523965909 | 0.08868534482758621 | 0.08591751456260682 |
| selected_continuous | OFGv1_G2_multichannel_epoch001__continuous_raw_cosine__selected_finald4 | continuous_raw_cosine | 0.07536945812807881 | 0.9769739619985927 | 0.08577586206896552 | 0.14412402510643002 |

## Security Scope

- Continuous representation is not the original binary protected template.
- Soft, continuous, weighted, and ternary results are diagnostic upper bounds only.
- Unknown-key and revocation metrics cannot be inherited from hard binary CTM anchors.
- Checkpoint-specific security would be required before any protected-template deployment claim.

## Answers

1. 本轮没有训练，只做评估诊断；`actually_trained=false`。
2. 评估 checkpoint / embedding 数量：`6`，详见 `embedding_inventory.csv`。
3. hard best `0.07520525451559934`；soft best `0.07372742200328407`；continuous best `0.07536945812807881`；weighted best `0.06748768472906404`；ternary best `0.07142857142857142`。
4. R0 continuous 是否优于 R0 hard binary：`True`；R0 hard `0.07816091954022988`，R0 continuous `0.07602627257799671`。
5. OFG-v1 continuous/soft 是否能弥补 hard sign 失败：`False`；best OFG continuous `0.07536945812807881`。
6. ExternalPretrain continuous/soft 是否能弥补 hard sign 失败：`False`；best external continuous `0.10032840722495895`。
7. Final-D4 selected dims 在 continuous/soft 下是否仍有优势：selected continuous helpful `False`；best selected continuous `0.07536945812807881`。
8. soft / ternary / weighted 哪个最值得继续：soft `False`，ternary `True`，weighted `True`。
9. 如果 continuous 最好，仍不能直接 deploy，因为 continuous/soft 不是原 hard binary protected template，unknown/revocation 不能沿用 binary anchor。
10. 下一步是否建议 Soft-CTM / Ternary-CTM：Soft `False`，Ternary `True`。
11. 如果所有方式都没超过 R0 hard Final-D4，是否建议停止去二值化方向：`False`；stop reason ``。
