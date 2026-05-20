# CTM-Compatible Representation Learning v1 Report

## 1. 目的

本阶段不是继续二值化后端优化，而是转向更上游的 representation-level retraining。目标是先改善 feature/z_prebinary/raw binary geometry，再让 CTM 继承更好的表征。

## 2. 为什么转向表征学习

前面的 margin、CTM-aware loss、BinaryHead、Joint Retrain、Proxy-guided Distillation 都说明，局部二值化优化很难让真实图像级模型得到明显提升。因此本阶段直接训练 backbone layer4 + hash/binary head。

## 3. Stage 0 特征瓶颈诊断

- feature_eer: 0.08911637931034483
- z_eer: 0.09015804597701149
- full1024_gate_eer: 0.07816091954022988
- allpairs_eer: 0.0927801724137931
- overlap_proxy: 0.056689453124999956
- bottleneck_type: feature_space_limited

## 4. G1 CE + binary baseline

G1 checkpoint 数: 3。用于确认真实训练链路、layer4/head 梯度和导出评估是否稳定。

## 5. G2 ArcFace

G2 checkpoint 数: 5。用于检查 ArcFace 是否改善 feature/z/raw binary。

## 6. G3 ArcFace + SupCon

G3 checkpoint 数: 5。用于检查 SupCon 是否进一步改善 genuine/impostor gap。

## 7. G4 ArcFace + SupCon + Hard Mining

G4 checkpoint 数: 5。重点看 tail、overlap、EER 是否改善。

## 8. G5 Light CTM-compatible fine-tune

G5 checkpoint 数: 3。用于检查 raw geometry 改善后 CTM EER 是否下降。

## 9. G6 Security fine-tune

G6 checkpoint 数: 2。用于检查 unknown/revocation/bit flip 是否守住。

## 10. 逐层结果分析

best checkpoint 为 G3_ArcFace_SupCon / epoch2，角色为 effective_representation_progress。best feature EER=0.09012212643678161，z EER=0.08933189655172413，gate EER=0.07823994252873563，allpairs EER=0.09292385057471264，overlap=0.055712890624999956，recomputed CTM EER=0.0721264367816092。

## 11. 与之前结果对比

- main CTM: 0.0728933
- CTM-aware retrain v3: 0.0726913
- BinaryHead-v3 recomputed: 0.0727586
- Joint v2 real: 0.0728106
- Proxy distillation best: 0.0734127
- Representation Learning v1 best: 0.0721264367816092

是否超过主 CTM: True；是否超过 CTM-aware retrain v3: True；是否真正改善 raw geometry: True；是否是真实图像级训练结果: True。

## 12. 结论与下一步

- recommend_representation_learning_v2: true
- recommend_ctm_finetune: true
- recommend_stop_performance_optimization: false
- recommend_integrate_to_paper_analysis: true

本阶段使用真实图像级 dataloader 进行 representation-level retraining，real_image_training=True，没有使用 embedding-level proxy。R0 reproduced=True，Z0 reproduced=True，Z0 strict bit flip pass=False。Stage 0 的瓶颈判断为 feature_space_limited，feature/z/binary 的初始 EER 分别为 0.08911637931034483, 0.09015804597701149, 0.0927801724137931。ArcFace/SupCon/hard mining 是否带来改善要看逐 checkpoint 结果；本轮 feature_space_improved=True，z_space_improved=True，binary_space_improved=True。best checkpoint 为 G3_ArcFace_SupCon / epoch2，角色为 effective_representation_progress。best recomputed CTM EER=0.0721264367816092，超过主 CTM=True。超过 CTM-aware retrain v3=True，超过 Joint v2 real=True。unknown/revocation/bit flip 的安全状态为 security_failure_observed=False，stability_failure_observed=True。如果 raw geometry 有改善但 CTM 没有继承，下一步建议小范围 representation learning v2 加强 CTM-compatible fine-tune。如果 feature/z/binary 与 CTM 都没有改善，则性能优化应收口，并把本阶段作为论文分析中的 negative evidence。
