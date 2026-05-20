# Auxiliary-Enhanced Global Representation v1 Report

## 1. 目的
本阶段尝试 training-time auxiliary learning：训练时允许 local auxiliary branch、CTM auxiliary head、local-guided hard pair 与 adaptive raw guardrail 参与优化，但部署路径只允许 `z_global -> hard_global -> CTM`。

## 2. 背景
上一轮 fused fusion 虽然可能带来局部指标改善，但 fused output 的 bit flip 很高，不适合作为部署候选。global branch 在 CTM EER 上已经有收益，但 raw gate/allpairs/overlap 尤其 overlap 容易形成 Pareto 限制。

## 3. 方法
global branch 从 aligned checkpoint 初始化，冻结 layer1-layer3，仅训练 layer4、hash head、classifier 与 ArcFace head。local auxiliary branch 接收 center/UL/UR/LL/LR patches，只用于 hard pair selection 和诊断。CTM auxiliary head 从 global feature 产生 selected-bit 辅助监督，不作为候选。A4/A5 使用 adaptive guardrail 调整 `lambda_raw` 和 `lambda_stab`，并且禁止增大 CTM loss。

## 4. R0/Z0 复现
R0 reproduced=True，Z0 reproduced=True。Z0 使用 aligned checkpoint 和真实 dataloader 导出，strict bit flip 只记录不终止。

## 5. A1 global-only constrained baseline
best-CTM epoch1: CTM=0.07245484400656814, gate/allpairs/overlap=0.07825969827586207, 0.09295977011494252, 0.056689453124999956, role=effective_aux_global_progress。best-guarded epoch1: CTM=0.07245484400656814, raw_pass=False。

## 6. A2 local-guided global
best-CTM epoch1: CTM=0.07214696223316913, gate/allpairs/overlap=0.07823994252873563, 0.09292385057471264, 0.05859375, role=effective_aux_global_progress。best-guarded epoch2.5: CTM=0.07401477832512315, raw_pass=True。

## 7. A3 CTM auxiliary head
best-CTM epoch1: CTM=0.07175697865353037, gate/allpairs/overlap=0.07764727011494253, 0.0918462643678161, 0.0576171875, role=effective_aux_global_progress。best-guarded epoch1.5: CTM=0.07214696223316913, raw_pass=True。

## 8. A4 full auxiliary-enhanced global
best-CTM epoch2.5: CTM=0.07235221674876847, gate/allpairs/overlap=0.07851652298850574, 0.09342672413793103, 0.058642578124999956, role=effective_aux_global_progress。best-guarded epoch2.5: CTM=0.07235221674876847, raw_pass=False。

## 9. A5 conservative
best-CTM epoch1: CTM=0.0724343185550082, gate/allpairs/overlap=0.07822018678160919, 0.09288793103448276, 0.05576171874999991, role=effective_aux_global_progress。best-guarded epoch3.5: CTM=0.0727832512315271, raw_pass=True。

## 10. Best global candidate
best=A3_ctm_auxiliary_head / epoch1，role=effective_aux_global_progress，status=diagnostic_only。CTM=0.07175697865353037，gate/allpairs/overlap=0.07764727011494253, 0.0918462643678161, 0.0576171875。unknown/revocation/bit_flip=0.0, 0.40857554972171783, 0.0010213216145833334。

## 11. Auxiliary diagnostic
- A1_global_only_constrained: best=epoch1, CTM=0.07245484400656814, delta_vs_A1=0.0, role=effective_aux_global_progress.
- A2_local_guided_global: best=epoch1, CTM=0.07214696223316913, delta_vs_A1=-0.00030788177339900746, role=effective_aux_global_progress.
- A3_ctm_auxiliary_head: best=epoch1, CTM=0.07175697865353037, delta_vs_A1=-0.0006978653530377715, role=effective_aux_global_progress.
- A4_full_auxiliary_enhanced_global: best=epoch2.5, CTM=0.07235221674876847, delta_vs_A1=-0.00010262725779966453, role=effective_aux_global_progress.
- A5_full_auxiliary_conservative: best=epoch1, CTM=0.0724343185550082, delta_vs_A1=-2.052545155993568e-05, role=effective_aux_global_progress.

## 12. Mechanism analysis
selected-bit before/after: {'r0_selected_genuine_distance': 0.2512710988521576, 'best_selected_genuine_distance': 0.25126567482948303, 'r0_selected_impostor_distance': 0.45361024141311646, 'best_selected_impostor_distance': 0.4535216987133026, 'r0_selected_gap': 0.20233914256095886, 'best_selected_gap': 0.20225602388381958, 'selected_gap_delta': -8.311867713928223e-05, 'selected_bit_gap_improved': False}

pair-tail before/after: {'r0_genuine_p90': 0.36435546875, 'best_genuine_p90': 0.36533203125, 'r0_genuine_p95': 0.39067382812499996, 'best_genuine_p95': 0.3916015625, 'r0_impostor_p10': 0.373046875, 'best_impostor_p10': 0.373046875, 'r0_impostor_p5': 0.333984375, 'best_impostor_p5': 0.333984375, 'r0_overlap': 0.056689453124999956, 'best_overlap': 0.0576171875, 'genuine_tail_lowered': False, 'impostor_floor_raised': False, 'raw_overlap_improved': False, 'ctm_improvement_with_raw_overlap_tradeoff': True}

## 13. 与之前结果对比
- main CTM: 0.07289326765188835
- CTM-aware retrain v3: 0.0726912972085385
- Representation v1 best: 0.0721264367816092
- global audit best: 0.07198275862068965
- global replication best: 0.07120279146141215
- overlap repair best: 0.07124384236453202
- aux global v1 best: 0.07175697865353037

## 14. 结论与下一步
本阶段完成了真实图像级训练，训练 batch 来自真实 fingerprint dataloader，并且每个 checkpoint 的 embedding 都由真实 checkpoint forward 导出。 最终候选选择只检查 global branch 的 `z_global -> hard_global -> CTM`，local branch 和 CTM auxiliary head 只保留为训练辅助与诊断输出。 最佳 global CTM EER 为 0.07175697865353037，Representation v1 best 为 0.0721264367816092，超过情况为 True. 最佳 gate/allpairs/overlap 为 0.07764727011494253, 0.0918462643678161, 0.0576171875，raw guardrails passed=False. 最佳 unknown/revocation/bit flip 为 0.0, 0.40857554972171783, 0.0010213216145833334，security/stability passed=True. local auxiliary helped=True，它只通过 hard-pair selection 影响 global branch，不作为 deploy candidate。 CTM auxiliary helped=True，aux head 的低 EER 若出现也只作为 diagnostic。 adaptive guardrail effective=True，本轮只允许调整 raw/stability 权重，没有增大 CTM loss。 pareto_tradeoff_observed=True，说明是否突破 CTM EER 与 raw overlap 的 tradeoff 要以 raw guardrail 是否同时通过为准。 recommend_promote_to_final_candidate=False，recommend_aux_global_v2=True，recommend_stop_auxiliary_direction=False. 若本轮没有全门禁强候选但 auxiliary 对 global 有实质改善，下一步应做 v2 的更保守 raw geometry 保护；若 auxiliary 相对 A1 没有收益，则应停止该方向并回到 representation v2。
