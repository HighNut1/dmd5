# Chaos-Binarization-Improve Stage 0 Diagnostics

## 1. 目的

本阶段只做 raw hard-binary diagnostics，不训练模型、不修改 backbone、不改 Final D4，也不向旧目录写入任何文件。

## 2. 数据与冻结基线

- train embedding: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/train_embeddings.npz`
- test embedding: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz`
- train samples / users: `3360` / `70`
- test samples / users: `240` / `30`
- embedding dim: `1024`
- frozen Final D4 full1024 EER: `0.07816091954022988`
- frozen Final D4 large_100 stolen-key EER: `0.07289326765188835`

## 3. Full1024 hard-binary 复现

- observed full1024 EER: `0.07816091954022988`
- target full1024 EER: `0.07816091954022988`
- reproduced: `True`
- frozen protocol genuine / impostor means: `0.2647182047367096` / `0.4708213210105896`

## 4. Pair Tail Analysis

- all-pairs genuine mean / p95: `0.2629057466983795` / `0.39067382812499996`
- all-pairs impostor mean / p5: `0.4685870409011841` / `0.333984375`
- overlap_proxy = genuine_p95 - impostor_p5: `0.056689453124999956`
- tail problem judgment: `impostor_low_tail`

## 5. Per-bit Quality

- test high genuine flip top50 summary: `191(genuine_flip_rate=0.4143), 381(genuine_flip_rate=0.4107), 64(genuine_flip_rate=0.4083), 789(genuine_flip_rate=0.3952), 407(genuine_flip_rate=0.3952), 955(genuine_flip_rate=0.3952), 871(genuine_flip_rate=0.3952), 510(genuine_flip_rate=0.3952)`
- test low impostor diff bottom50 summary: `773(impostor_diff_rate=0.0000), 272(impostor_diff_rate=0.0000), 669(impostor_diff_rate=0.0000), 680(impostor_diff_rate=0.0000), 553(impostor_diff_rate=0.0000), 51(impostor_diff_rate=0.0000), 570(impostor_diff_rate=0.0000), 710(impostor_diff_rate=0.0000)`
- test high near-zero top50 summary: `544(near_zero_ratio_010=0.3417), 64(near_zero_ratio_010=0.3292), 642(near_zero_ratio_010=0.3208), 1007(near_zero_ratio_010=0.3208), 178(near_zero_ratio_010=0.3125), 357(near_zero_ratio_010=0.3125), 407(near_zero_ratio_010=0.3042), 924(near_zero_ratio_010=0.3000)`
- test low quality score bottom50 summary: `433(bit_quality_score=-0.2627), 415(bit_quality_score=-0.2626), 1014(bit_quality_score=-0.2603), 683(bit_quality_score=-0.2521), 773(bit_quality_score=-0.2500), 272(bit_quality_score=-0.2500), 669(bit_quality_score=-0.2500), 680(bit_quality_score=-0.2500)`

## 6. Near-zero Analysis

- test global near_zero_ratio_0.05: `0.09632568359375`
- test global near_zero_ratio_0.10: `0.19082438151041667`
- train global near_zero_ratio_0.10: `0.057785470145089286`
- interpretation: `adaptive threshold / quantization is worth prioritizing`

## 7. D4 Selected-bit Audit

- D4 reconstructed successfully; train-confidence alignment max abs diff = 1.638703017725618e-08
- train genuine-flip alignment max abs diff = 1.3877787807814457e-17

## 8. Hard Pair Analysis

- hardest genuine pair: `015` vs `015`, distance `0.4892578125`, bad bits `700;81;431;461;348;407;420;64;871;305`
- hardest impostor pair: `094` vs `095`, distance `0.1044921875`, bad bits `700;433;415;1014;683;51;272;330;503;553`

## 9. 下一阶段建议

full1024 hard-binary 已按 frozen protocol 复现，因此可以把本轮诊断作为后续训练的可靠起点。 当前 tail 问题判断为 `impostor_low_tail`，其中 overlap_proxy=0.056689。 近零位占比并不小，说明部分 bit 的 sign 在 0 附近不稳定，优先级较高。 高 genuine flip bits 有明显集中现象，说明可以考虑更直接的 tail-aware / pair-aware 约束。 D4 selected bits 虽然更稳定，但对 impostor_diff 的帮助明显不足，说明后续还需要显式拉高类间分离下限。 D4 selected bits 的质量优势率约为 0.998，可作为“当前 D4 是否已避开坏 bit”的参考。 因此后续优先路线建议为 `adaptive_threshold + pair_ranking_loss + impostor_floor_loss`。

## 10. 结论

Stage 0 表明：当前 raw hard-binary 的主要问题仍集中在 tail overlap 与部分坏 bit 上，是否进入 Stage 1 以 `True` 为准。
