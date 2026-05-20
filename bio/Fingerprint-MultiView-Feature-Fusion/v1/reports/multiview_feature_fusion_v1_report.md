# Fingerprint Multi-View Feature Fusion v1 Report

## 1. 目的

本阶段不是严格多模态，而是单模态多视角特征级融合。目标是在只有指纹单模态数据的情况下，验证 global full-image branch + local patch branch 是否能比单分支 representation learning 更好，并观察 fused 1024-d z 是否能超过 Representation v1 best CTM EER=0.0721264367816092。

## 2. 方法

Global branch 从 aligned checkpoint 初始化，输入整张指纹图像。Local branch 使用同结构独立 encoder，从同一 aligned checkpoint 复制初始化，输入 5 个局部 patch 并做 mean aggregation。F1 使用 concat fusion MLP，F2-F4 使用 gated fusion，训练损失包含 fused CE、ArcFace、SupCon、binary、balance、branch auxiliary；F3 加 branch diversity，F4 加 light CTM 与 geometry preserve。

## 3. R0/Z0 复现

R0 reproduced=True。Z0 reproduced=True。本阶段训练前用真实 dataloader 和 aligned checkpoint 导出 global Z0，不从旧 representation checkpoint 初始化。

## 4. F0 single-branch baseline

F0 checkpoint 数: 5。该组用于复现单分支 ArcFace+SupCon 方向，fused 等价于 global。

## 5. F1 concat fusion

F1 checkpoint 数: 5。用于检查 concat feature-level fusion 是否优于 global branch。

## 6. F2 gated fusion

F2 checkpoint 数: 5。用于检查 gated fusion 是否优于 concat 和 global。

## 7. F3 gated fusion + diversity

F3 checkpoint 数: 5。用于检查 diversity 是否降低 branch redundancy，local 是否非平凡。

## 8. F4 light CTM fine-tune

F4 checkpoint 数: 3。用于检查 fused binary 是否更适配 CTM，同时守住 geometry。

## 9. Branch complementarity

best checkpoint 为 F2_Gated_Fusion / epoch4。branch cosine mean=0.7170206308364868，fusion gate mean=0.5010478496551514。global/local/fused recomputed CTM EER 分别为 0.07335796387520527, 0.17536945812807883, 0.07341954022988506。fused_improves_over_global=False，local_nontrivial=True。

真实 fusion 组中最低 fused CTM EER 出现在 F2_Gated_Fusion / epoch1，fused CTM EER=0.07237274220032841，global CTM EER=0.07456896551724138，local_nontrivial=True，branch cosine mean=0.7185194492340088，fusion gate mean=0.5010428428649902。该点是否超过 global=True，但 bit flip vs R0=0.38655192057291665，因此不能形成安全候选。

## 10. 与之前结果对比

- main CTM: 0.0728933
- CTM-aware retrain v3: 0.0726913
- Representation v1 best: 0.0721264
- Multi-view fusion best candidate: 0.07341954022988506
- Lowest observed fused CTM in fusion groups: 0.07237274220032841

是否超过 Representation v1: False。是否超过 global 单分支: False。是否形成 strict deploy: False。是否是真实图像级训练结果: True。gate/allpairs/overlap 为 0.07539511494252873, 0.0877514367816092, 0.04697265624999991。unknown/revocation/bit flip 为 0.0, 0.41973933205008507, 0.3865152994791667。

## 11. 结论与下一步

- recommend_multiview_fusion_v2: false
- recommend_guardrail_repair: true
- recommend_stop_fusion_direction: true
- recommend_integrate_to_paper_analysis: true

本阶段使用真实图像级 dataloader 训练，real_image_training=True，每个训练组都从指定 aligned checkpoint 初始化。它是 single-modal multi-view feature fusion，不是真实多模态，因为 global/local 两个视角来自同一张指纹图像。本轮分别导出了并评估了 global、local、fused 三个空间。best checkpoint 是 F2_Gated_Fusion / epoch4，角色为 fusion_no_benefit。真实 fusion 组中最低 fused CTM EER 出现在 F2_Gated_Fusion / epoch1，值为 0.07237274220032841，角色为 unsafe_progress。local branch 的非平凡性为 True，branch cosine mean=0.7170206308364868。fused 是否超过 global 单分支为 False。best fused recomputed CTM EER=0.07341954022988506，超过 Representation v1 best=False。gate/allpairs/overlap 分别为 0.07539511494252873, 0.0877514367816092, 0.04697265624999991，strict_deploy_available=False。unknown/revocation/bit flip 分别为 0.0, 0.41973933205008507, 0.3865152994791667，security_failure_observed=False，stability_failure_observed=True。如果 fused 提升但门禁失败，下一步应优先做 guardrail repair 和更弱 CTM/geometry preserve。本轮 local_nontrivial 说明局部视角并非纯噪声，但 best candidate 没有超过 global，最低 fused CTM 点又出现 bit flip 稳定性失败；因此 fusion v2 不建议直接推进，除非先设计稳定性修复。recommend_multiview_fusion_v2=False，recommend_stop_fusion_direction=True。
