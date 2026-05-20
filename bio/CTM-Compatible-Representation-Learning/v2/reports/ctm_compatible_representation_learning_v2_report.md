# CTM-Compatible Representation Learning v2 Report

## 1. 目的

本阶段不是新方向搜索，而是围绕 v1 G3 ArcFace+SupCon 的有效点做 guardrail repair 和密集验证，目标是在保留 CTM 收益的同时修复 gate/allpairs。

## 2. V1 结果回顾

v1 best 为 G3_ArcFace_SupCon / epoch2，CTM EER=0.0721264367816092，gate=0.07823994252873563，allpairs=0.09292385057471264，overlap=0.055712890624999956。v1 的 unknown/revocation/bit flip 安全，但 gate/allpairs 相对 R0 轻微超标。

## 3. R0/Z0 复现

R0 reproduced=True，Z0 reproduced=True，真实图像级 dataloader=True。

## 4. G1 exact dense

G1 checkpoint 数: 11。用于复现 v1 G3 并密集搜索 epoch1~3 附近的门禁点。

## 5. G2 lower lr

G2 checkpoint 数: 6。用于检查降低 lr 是否减少 gate/allpairs 漂移。

## 6. G3 weak geometry

G3 checkpoint 数: 6。用于检查 geometry preserve 是否修复 allpairs。

## 7. G4 stronger binary/balance

G4 checkpoint 数: 6。用于检查更强二值稳定约束是否修复 gate/allpairs。

## 8. G5 two-stage repair

G5 checkpoint 数: 5。Stage1 先到 epoch2，Stage2 从本 v2 目录内 checkpoint 继续做短程 guardrail repair。

## 9. 主要性能

best checkpoint 为 G5_two_stage_guardrail_repair / repair_epoch1p00，角色为 effective_repair_progress。frozen CTM=0.07249589490968801，recomputed CTM=0.07249589490968801，gate=0.07820043103448275，allpairs=0.09285201149425287，overlap=0.05859375，unknown=0.0，revocation=0.4104040103654067，bit flip=0.007568359375。

## 10. 与 V1 和旧方法对比

- main CTM: 0.0728933
- CTM-aware retrain v3: 0.0726913
- Representation v1 best: 0.0721264367816092
- Representation Learning v2 best: 0.07249589490968801

是否超过 v1: False；是否保留 v1 CTM 收益: False；是否修复 gate/allpairs: True / True；是否形成 strict deploy: False。

## 11. Tradeoff 判断

tradeoff_confirmed=True。如果 gate/allpairs 修复后 CTM 收益回到 main/baseline 附近，则说明 ArcFace+SupCon 的 CTM 收益和 raw binary geometry 存在 Pareto tradeoff。

## 12. 结论与下一步

- recommend_representation_learning_v3_stability: true
- recommend_guardrail_finetune: true
- recommend_stop_performance_optimization: false
- recommend_integrate_to_paper_analysis: true

本阶段围绕 v1 G3 ArcFace+SupCon 做 guardrail repair，real_image_training=True，所有组都从 aligned checkpoint 初始化。R0 reproduced=True，Z0 reproduced=True，Z0 strict bit flip pass=False。v1 best CTM=0.0721264367816092，gate=0.07823994252873563，allpairs=0.09292385057471264。best checkpoint 为 G5_two_stage_guardrail_repair / repair_epoch1p00，角色为 effective_repair_progress。best recomputed CTM EER=0.07249589490968801，ctm_retained_vs_v1=False。gate_repaired_vs_v1=True，allpairs_repaired_vs_v1=True，strict_deploy=False。它超过 main CTM=True，超过 CTM-aware retrain v3=True。是否超过 representation v1=False。unknown/revocation/bit flip 安全状态为 security_failure_observed=False，stability_failure_observed=False。deploy_candidate_available=False，tradeoff_confirmed=True。如果门禁修复后 CTM 收益消失，则说明 ArcFace+SupCon 的 CTM 收益和 raw binary geometry 存在 Pareto tradeoff。下一步建议 representation_learning_v3_stability=True，guardrail_finetune=True。
