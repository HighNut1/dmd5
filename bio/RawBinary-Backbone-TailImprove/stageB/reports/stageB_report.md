# RawBinary-Backbone-TailImprove Stage B Report

## 1. 目的

本阶段在不修改旧目录、不改 Final D4、不引入 key-conditioned protected template 的前提下，实现 raw binary 的 tail-aware loss smoke training。

## 2. Stage A 基线

- full1024 gate EER: 0.07816091954022988
- all-pairs EER: 0.0927801724137931
- overlap_proxy: 0.056689453124999956
- frozen D4 large_100 stolen-key EER: 0.07289326765188835
- unknown-key EER: 0.0
- revocation: 0.4090270671248436

## 3. 方法

- R1_original_smoke: 原始 loss smoke
- T1_genuine_rank: 原始 loss + genuine + rank
- T2_imp_floor: T1 + impostor floor
- T3_nearzero: T2 + near-zero
- T4_hardneg: T3 + hard negative sampling

## 4. 训练情况

- 训练曲线输出: `results/training_curves.csv`
- 每组 checkpoint 输出到 `checkpoints/`
- 每组 embeddings 输出到 `embeddings/`
- skipped_items: []

## 5. Full1024 / Tail 结果

- R0_eval: status=reference, gate=0.07816091954022988, allpairs=0.0927801724137931, overlap=0.056689453124999956, frozenD4=0.07289326765188835, unknown=0.0, revocation=0.4090270671248436
- R1_original_smoke: status=not_candidate, gate=0.12676518883415436, allpairs=0.1355962643678161, overlap=0.091796875, frozenD4=0.12277996715927751, unknown=0.028623973727422, revocation=0.17939366400241852
- T1_genuine_rank: status=not_candidate, gate=0.11970443349753694, allpairs=0.13020833333333334, overlap=0.087890625, frozenD4=0.11336124794745484, unknown=0.024525451559934318, revocation=0.1866888216137886
- T2_imp_floor: status=not_candidate, gate=0.11461412151067324, allpairs=0.13218390804597702, overlap=0.08798828124999991, frozenD4=0.10868308702791461, unknown=0.006397372742200328, revocation=0.18737320959568024
- T3_nearzero: status=not_candidate, gate=0.11477832512315271, allpairs=0.13207614942528736, overlap=0.08793945312499996, frozenD4=0.10880131362889985, unknown=0.007679802955665024, revocation=0.18736217111349107
- T4_hardneg: status=not_candidate, gate=0.12266009852216748, allpairs=0.12869971264367816, overlap=0.08696289062499996, frozenD4=0.11232840722495896, unknown=0.011354679802955665, revocation=0.18622804015874864

## 6. D4 结果

- frozen D4 评估已对每组输出到 `results/frozen_d4_eval.csv`
- recomputed D4 评估已对每组输出到 `results/recomputed_d4_eval.csv`
- unknown / revocation 已纳入 candidate 筛选

## 7. Hard negative 效果

- hard negative 报告输出到 `results/hard_negative_report.csv`
- T4 使用 baseline train embeddings 构建的 top-k nearest negative user pool

## 8. 最佳候选

- best_candidate_available=False
- diagnostic_candidate_available=False
- best_candidate={'generated_utc': '2026-05-06T19:35:45.281295+00:00', 'best_candidate_available': False, 'diagnostic_candidate_available': False, 'best_candidate': None}

## 9. 下一步建议

- recommend_stageC_full_training=False
- recommend_stageB_refine=True
- need_manual_training_fix=False

## 10. 结论

Stage B 成立，建议先继续 refine Stage B。
