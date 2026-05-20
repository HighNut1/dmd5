# StageB-LoaderAlign Report

## 1. 目的

本阶段只做 checkpoint / model loader / extractor / path-order 对齐排查，不训练，不改旧目录，不改 Final-D4。

## 2. 为什么需要 LoaderAlign

StageB-Refine 的 `Z0_load_extract_no_train` 已经证明：即使不训练，只加载 checkpoint 并重新导出 embedding，也可能无法复现 Stage A baseline。
这意味着当前阻塞优先级高于 tail-aware loss，本阶段必须先确定 baseline embedding 的真实来源与导出链路。

## 3. Baseline Embedding Metadata

metadata 文件数量：`2`
metadata 文件：
- `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/meta.json`
- `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/raw_embedding_report.json`

metadata 中恢复出的 checkpoint/source：
- `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
- `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_te_l020_m030_pa05_pb8/v1_protocol_hardmine_te_l020_m030_pa05_pb8_best.pth`

## 4. Checkpoint Candidates

候选总数：`761`
本次实际评估候选数：`8`
优先级规则：metadata 显式 checkpoint 最高优先；其次按 `iter2/mix/hardmine/te_l020/m030/pa05/pb8/lr1e6` 等关键词累计打分。

Top candidates:
- C001 | v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | gate=0.07816091954022988 | frozenD4=0.07289326765188835 | bit_flip=0.0 | status=aligned_strong
- C002 | v1_protocol_hardmine_te_l020_m030_pa05_pb8_best.pth | kc_nct_improve_loader | gate=0.08653530377668309 | frozenD4=0.07700656814449917 | bit_flip=0.030806477864583334 | status=metric_bad
- C003 | best_hashing_model.pth | kc_nct_improve_loader | gate=0.08489326765188834 | frozenD4=0.08735960591133007 | bit_flip=0.04581298828125 | status=metric_bad
- C004 | v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | gate=0.07816091954022988 | frozenD4=0.07289326765188835 | bit_flip=0.0 | status=aligned_strong
- C005 | v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_last.pth | kc_nct_improve_loader | gate=0.07816091954022988 | frozenD4=0.07289326765188835 | bit_flip=0.0 | status=aligned_strong


## 5. Candidate Evaluation

主要 no-train 评估结果：
- C001 | v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | gate=0.07816091954022988 | frozenD4=0.07289326765188835 | bit_flip=0.0 | status=aligned_strong
- C002 | v1_protocol_hardmine_te_l020_m030_pa05_pb8_best.pth | kc_nct_improve_loader | gate=0.08653530377668309 | frozenD4=0.07700656814449917 | bit_flip=0.030806477864583334 | status=metric_bad
- C003 | best_hashing_model.pth | kc_nct_improve_loader | gate=0.08489326765188834 | frozenD4=0.08735960591133007 | bit_flip=0.04581298828125 | status=metric_bad
- C004 | v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | gate=0.07816091954022988 | frozenD4=0.07289326765188835 | bit_flip=0.0 | status=aligned_strong
- C005 | v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_last.pth | kc_nct_improve_loader | gate=0.07816091954022988 | frozenD4=0.07289326765188835 | bit_flip=0.0 | status=aligned_strong
- C006 | v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_last.pth | kc_nct_improve_loader | gate=0.07816091954022988 | frozenD4=None | bit_flip=0.0 | status=partial
- C007 | v1_protocol_hardmine_iter2_sameprefix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | gate=0.0832512315270936 | frozenD4=None | bit_flip=0.03050537109375 | status=partial
- C008 | v1_protocol_hardmine_iter2_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | gate=0.08440065681444991 | frozenD4=None | bit_flip=0.033646647135416666 | status=partial


## 6. Path / Order Alignment

`path_order_issue_found = False`
主评估链路使用 baseline npz 自带 `image_paths` 作为 canonical extraction order，因此可以直接验证 path/order 是否真正对齐。

## 7. Extractor Variant Diagnosis

以下是前若干 extractor variant 结果：
- /root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | rgb_resize224_norm_default | gate=0.07816091954022988 | frozenD4=0.07289326765188835 | bit_flip=0.0
- /root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | grayscale_to_rgb_resize224_norm_default | gate=0.07816091954022988 | frozenD4=0.07289326765188835 | bit_flip=0.0
- /root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | rgb_resize224_no_norm | gate=0.21018062397372742 | frozenD4=0.19903776683087027 | bit_flip=0.3168538411458333
- /root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | grayscale_resize224_no_norm | gate=0.21018062397372742 | frozenD4=0.19903776683087027 | bit_flip=0.3168538411458333
- /root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | center_crop_if_available | gate=0.07816091954022988 | frozenD4=0.07289326765188835 | bit_flip=0.0
- /root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | no_augmentation_eval | gate=0.07816091954022988 | frozenD4=0.07289326765188835 | bit_flip=0.0
- /root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | output_raw_embedding | gate=0.07816091954022988 | frozenD4=0.07289326765188835 | bit_flip=0.0
- /root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | output_post_tanh_if_available | gate=0.07816091954022988 | frozenD4=0.074935960591133 | bit_flip=0.0
- /root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | output_binary_template_if_available | gate=0.07816091954022988 | frozenD4=0.07556978653530379 | bit_flip=0.0
- /root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth | kc_nct_improve_loader | eval_mode_bn_fixed | gate=0.07816091954022988 | frozenD4=0.07289326765188835 | bit_flip=0.0

## 8. Best Aligned Candidate

checkpoint: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth`
loader: `kc_nct_improve_loader`
extractor: `baseline_prebinary_export`
gate EER: `0.07816091954022988`
frozen D4 EER: `0.07289326765188835`
bit_flip_vs_R0: `0.0`


## 9. 下一步建议

本阶段已经证明 baseline embedding 不是不可复现，而是之前使用了错误的 checkpoint 来源。 metadata 直接指向的 iter2_mix checkpoint 可以在 no-train 条件下复现 Stage A baseline。 因此下一步应当回到 StageB-Refine-v2，但先把 checkpoint、extractor output source 和 baseline path order 固定下来。 建议同时补一轮 Embedding-Reproduce-From-Mix，把这条真实来源链路单独固化成可重复脚本。 在完成这一步之前，不要再用 best_hashing_model.pth 继续做 tail-aware 训练判断。

## 10. 结论

可以回到 StageB-Refine-v2，但必须固定真实 baseline checkpoint 与 prebinary export 口径后再继续训练。
