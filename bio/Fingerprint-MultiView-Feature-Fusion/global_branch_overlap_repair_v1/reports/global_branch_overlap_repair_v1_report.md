# Global Branch Overlap Repair v1 Report

## 1. 目的
本阶段从 CTM 很强但 raw overlap 失败的 global checkpoint 出发，只做 ultra-light overlap repair。候选只允许来自 global branch，不继续 fused fusion，也不把 local/fused 输出作为 deploy candidate。

## 2. 起点复核
- S0_epoch3.5_main_start: CTM=0.07120279146141215, gate=0.07770653735632184, allpairs=0.09195402298850575, overlap=0.05859375, unknown=0.0, revocation=0.41316451504826546, bit_flip=0.002193196614583333.
- S1_epoch2.5_aux_start: CTM=0.07157224958949096, gate=0.07831896551724138, allpairs=0.09306752873563219, overlap=0.05771484374999991, unknown=0.0, revocation=0.41050947457551956, bit_flip=0.0017740885416666667.
- S2_epoch4_aux_start: CTM=0.0712233169129721, gate=0.07845725574712643, allpairs=0.09331896551724138, overlap=0.057666015624999956, unknown=2.052545155993432e-05, revocation=0.4118861109018326, bit_flip=0.0024169921875.

## 3. O1 hash-only light
best-overlap step0: overlap=0.05859375, CTM=0.07120279146141215, role=ctm_preserved_overlap_not_fixed。best-CTM 0.25epoch: CTM=0.07116174055829227, overlap=0.05859375。

## 4. O2 hash-only mid
best-overlap 0.75epoch: overlap=0.057666015624999956, CTM=0.07136699507389163, role=ctm_preserved_overlap_not_fixed。best-CTM step0: CTM=0.07120279146141215, overlap=0.05859375。

## 5. O3 tiny layer4
best-overlap step0: overlap=0.05859375, CTM=0.07120279146141215, role=ctm_preserved_overlap_not_fixed。best-CTM 0.75epoch: CTM=0.07091543513957307, overlap=0.05859375。

## 6. O4/O5 不同起点
best-overlap 0.25epoch: overlap=0.05673828124999991, CTM=0.07124384236453202, role=ctm_preserved_overlap_not_fixed。best-CTM 0.75epoch: CTM=0.07095648604269295, overlap=0.05859375。

## 7. Best candidate
best=O4_start_epoch2p5_overlap_light / 0.25epoch，role=ctm_preserved_overlap_not_fixed，status=diagnostic_only。CTM=0.07124384236453202，gate/allpairs/overlap=0.07829920977011494, 0.09303160919540229, 0.05673828124999991。unknown/revocation/bit_flip=0.0, 0.4103037938475609, 0.0017496744791666667。

## 8. 机制分析
overlap before/after: {'start_group': 'O4_start_epoch2p5_overlap_light', 'repair_group': 'O4_start_epoch2p5_overlap_light', 'start_checkpoint': 'step0', 'repair_checkpoint': '0.25epoch', 'start_overlap': 0.05771484374999991, 'repair_overlap': 0.05673828124999991, 'start_ctm': 0.07157224958949096, 'repair_ctm': 0.07124384236453202, 'start_gate': 0.07831896551724138, 'repair_gate': 0.07829920977011494, 'start_allpairs': 0.09306752873563219, 'repair_allpairs': 0.09303160919540229, 'genuine_p90_before_after': [0.365234375, 0.365234375], 'genuine_p95_before_after': [0.3907226562499999, 0.3907226562499999], 'impostor_p10_before_after': [0.373046875, 0.373046875], 'impostor_p5_before_after': [0.3330078125, 0.333984375], 'overlap_repair_interpretation': 'overlap not fixed; both genuine distances decreased and impostor floor held or increased'}
selected-bit before/after: {'start_selected_genuine_distance': 0.06327625123792262, 'repair_selected_genuine_distance': 0.06322078921255611, 'start_selected_impostor_distance': 0.3526612076114088, 'repair_selected_impostor_distance': 0.35268341414544874, 'start_weighted_gap': 0.28938495637348616, 'repair_weighted_gap': 0.2894626249328926, 'selected_gap_delta': 7.76685594064408e-05}

## 9. 与之前结果对比
- main CTM: 0.07289326765188835
- CTM-aware retrain v3: 0.0726912972085385
- Representation v1 best: 0.0721264367816092
- global replication v2 best: 0.07120279146141215
- overlap repair best: 0.07124384236453202

## 10. 结论
本阶段从 replication v2 的强 CTM global checkpoint 出发，只修 raw overlap，候选只看 global branch。 最佳点为 O4_start_epoch2p5_overlap_light / 0.25epoch，角色是 ctm_preserved_overlap_not_fixed。 最佳 CTM EER 为 0.07124384236453202，Representation v1 best 为 0.0721264367816092，是否超过为 True。 最佳 gate/allpairs/overlap 为 0.07829920977011494, 0.09303160919540229, 0.05673828124999991，raw guardrails passed=False。 最佳 unknown/revocation/bit flip 为 0.0, 0.4103037938475609, 0.0017496744791666667，security/stability passed=True。 overlap_fixed_available=False，strong_overlap_repaired_candidate_available=False。 如果 overlap 修复同时 CTM 保住，则可以提升为最终候选。 如果 CTM 保住但 overlap 仍失败，则说明 CTM-selected-bit 收益与 full1024 raw overlap 存在明显 Pareto tradeoff。 本轮 recommend_promote_to_final_candidate=False。 本轮 recommend_pareto_tradeoff_writeup=True。 fused/local 在本阶段完全不作为候选，避免重复上一轮 fused instability。
