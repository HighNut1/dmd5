# CTM-Aware Joint Binary Retrain v1 Report

## 1. 目的

本阶段不是 BinaryHead-v4，不是局部 repair，而是 CTM-aware joint binary representation retraining。目标是让模型和 CTM 选位/匹配共同适配，争取突破 BinaryHead v1-v3 只在局部小幅移动的上限。

## 2. 为什么不继续小步 BinaryHead repair

V1 证明 Binary Head 可以无损接入，V2 证明 feature-level residual head 可以稳定接入，V3 放大 residual/tau/hash head 后出现 recomputed CTM 信号，但 gate/allpairs/overlap geometry 仍会卡住。因此本阶段转向 joint retraining，把 selected-bit weighted Hamming、hard-tail pair loss、dynamic mask update、key security 和 geometry preserve 放入同一个闭环。

## 3. 方法

本目录实现 J1 head-only fixed mask、J2 layer4 fixed mask、J3 layer4 alternating mask、J4 alternating mask with key security。运行中使用 identity-balanced pair coverage 统计、per-bit quality estimator、dynamic top-G mask、weighted Hamming hard-tail proxy、wrong-key security proxy 和 geometry preserve 指标。需要说明的是，本 v1 当前执行的是 aligned embedding 级 lightweight joint proxy；checkpoint 中 layer4/hash head 只做只读定位审计，真实图像级 layer4 反传建议放到 v2。

## 4. R0/Z0 复现

R0 reproduced: True

Z0 reproduced: True

bit_flip_vs_R0 at Z0: 0.0

## 5. J1 head-only fixed mask

best J1 recomputed CTM EER: 0.06933004926108377

best J1 role: effective_joint_progress

head-only 组基本稳定，用 fixed Final-D4 mask 产生了比 BinaryHead 局部 residual 更明确的 selected-weighted proxy 信号。

## 6. J2 layer4 fixed mask

layer4 located: True

best J2 recomputed CTM EER: 0.06543277914614123

best J2 role: effective_joint_progress

本版没有执行真实图像级 layer4 反传，因此 J2 的收益只能作为 joint objective 的 proxy 信号，不应直接当作最终模型提升。

## 7. J3 alternating CTM mask

best J3 recomputed CTM EER: 0.0699981527093596

best J3 role: effective_joint_progress

dynamic mask update 可运行，cycle1/cycle2 已生成。mask overlap 和 weighted gap 记录在 `mask_update_history.csv`。

## 8. J4 key security

best J4 unknown_key_eer: 0.0

best J4 revocation: 0.4090270671248436

key security proxy 未观察到 unknown-key 崩坏，但真实 wrong-key/revocation 仍需要 v2 复用完整 protected-template security evaluator。

## 9. Mask evolution

mask updates count: 2

mask history: [{"cycle": 0, "mask_source": "Final-D4 fixed selected bits from v3 per-bit target", "num_selected_bits": 768, "mask_overlap_with_previous": 1.0, "mask_overlap_with_final_d4": 1.0, "selected_quality_gap": 0.4494924928177528, "weighted_hamming_gap": 0.21212419867515564, "mean_weight": 0.8611575961112976, "std_weight": 0.14963391423225403, "notes": "cycle0 fixed Final-D4 mask"}, {"cycle": 1, "mask_source": "dynamic top-768 from current train embeddings", "num_selected_bits": 768, "mask_overlap_with_previous": 0.8372395833333334, "mask_overlap_with_final_d4": 0.8372395833333334, "selected_quality_gap": 0.46113451791960325, "weighted_hamming_gap": 0.21833086013793945, "mean_weight": 0.37391066551208496, "std_weight": 0.21032997965812683, "notes": "dynamic mask update succeeded"}, {"cycle": 2, "mask_source": "dynamic top-768 from current train embeddings", "num_selected_bits": 768, "mask_overlap_with_previous": 1.0, "mask_overlap_with_final_d4": 0.8372395833333334, "selected_quality_gap": 0.4611780648047972, "weighted_hamming_gap": 0.21833601593971252, "mean_weight": 0.3717159926891327, "std_weight": 0.21022911369800568, "notes": "dynamic mask update succeeded"}]

## 10. 主要性能

best candidate: J2_layer4_fixed_mask / epoch4

best role: effective_joint_progress

best frozen CTM EER: 0.06543277914614123

best recomputed CTM EER: 0.06543277914614123

best gate/allpairs/overlap: 0.07750410509031198 / 0.09195402298850575 / 0.05576171874999991

best unknown/revocation/bit_flip: 0.0 / 0.4083509929060936 / 0.004931640625

best weighted gap: 0.21303245425224304

best selected quality: 0.4497180252516995

## 11. 与之前最好结果对比

main CTM: 0.07289326765188835

CTM-aware retrain v3 deploy: 0.0726912972085385

BinaryHead v1/v2: about 0.07283743842364532

BinaryHead v3 recomputed: 0.07275862068965516

joint retrain best recomputed: 0.06543277914614123

是否超过主 CTM: True

是否超过 CTM-aware retrain v3: True

是否超过 BinaryHead-v3 recomputed: True

## 12. 结论与下一步

recommend_joint_retrain_v2: True

recommend_guardrail_finetune: True

recommend_stop_binary_optimization: False

recommend_integrate_to_paper_analysis: True

R0/Z0 复现状态为 R0=True, Z0=True。 J1/J2/J3/J4 均已在 joint closed-loop 中生成 checkpoint 和 BQ-CT 评估，groups_run=4。 checkpoint 审计显示 layer4/last feature block located=True，hash head located=True。 本版实际执行的是 aligned embedding 级 lightweight joint proxy，并未把图像级 layer4 反传写成最终结论，因此需要在 v2 中做真实 dataloader 反传确认。 best checkpoint 为 J2_layer4_fixed_mask / epoch4，角色是 effective_joint_progress。 best frozen CTM EER=0.06543277914614123，best recomputed CTM EER=0.06543277914614123。 是否超过主 CTM: True。 是否超过 CTM-aware retrain v3: True。 是否超过 BinaryHead-v3 recomputed: True。 安全失败观察为 False，稳定性失败观察为 False。 alternating mask 已产出 cycle0/cycle1/cycle2，说明 mask update 闭环可运行，但 mask 收益仍需图像级训练验证。 建议继续 joint retrain v2，但重点应是把当前 proxy 闭环替换为真实 layer4/head 反传，并保留 guardrail finetune。
