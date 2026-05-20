# Quality-Aware Diverse Multi-Mask CTM v1 Report

## 1. 目的
本阶段不训练模型，不修改 backbone/hash head，也不改变 z_global 或 hard binary，只在 CTM mask、sub-template 距离和 score-level fusion 上做质量感知多掩码验证。

## 2. 背景
前序 representation/global 方向显示 CTM EER 与 raw geometry/overlap 存在 Pareto 边界，因此本轮转向部署层 CTM 构造，希望在 raw binary 不变时降低 stolen-key EER。

## 3. Bit quality estimation
使用 train embeddings 估计 1024 个 bit 的 genuine flip、impostor flip、balance、confidence、near-zero ratio，并纳入 Final-D4 profile reliability。genuine pairs=78960，impostor pairs=200000。

## 4. Mask generation
生成 FinalD4 reconstructed single、random single、random multi、top-quality single、diverse quality-aware multi-mask 以及 stability/discriminability/hybrid objective-specialized masks。所有 mask 均为 bit index list，并保存在 masks/*.json。

## 5. Score fusion
multi-mask 距离采用 mean、train-learned weighted fusion；K>=5 时额外评估 trimmed mean。fusion weight 只使用 train distances 学习。

## 6. Single-mask baseline
FinalD4 reconstructed single best EER=0.07766830870279146；top-quality single best EER=0.07586206896551724。

## 7. Multi-mask CTM results
最佳 multi/random/quality 诊断记录 EER=0.0748768472906404；random multi best EER=0.07602627257799671。当前 best candidate config=DQ1_quality_diverse_K3_G512_lambda0p2，role=quality_aware_success。

## 8. Security and revocation
best unknown-key EER=0.0003284072249589491，revocation=0.22234904766082764，union coverage=0.9736328125，average overlap=0.3509114583333333，security cost=high，guardrails passed=False。

## 9. Error pair complementarity
error_pair_complementarity.csv 记录了相对 B0_FinalD4_single 的 false accept/false reject resolved 与新增错误。该表用于判断 multi-mask 是否真实修正 single-mask 错误 pair。

## 10. Ablation
- random single fixed-seed aggregate: delta=nan, candidate_better=False.
- random multi fixed-seed aggregate: delta=nan, candidate_better=False.
- FinalD4 single vs top-quality single: delta=-0.001806239737274215, candidate_better=True.
- random single vs quality single: delta=-0.001477832512315272, candidate_better=True.
- random multi-mask vs quality-aware multi-mask: delta=-0.0011494252873563149, candidate_better=True.
- quality single vs quality diverse multi-mask: delta=-0.0009852216748768433, candidate_better=True.
- mean vs weighted fusion: delta=-0.0008210180623973717, candidate_better=True.
- mean vs trimmed fusion: delta=0.0019704433497536866, candidate_better=False.
- K=3 vs K=5: delta=-0.0008210180623973717, candidate_better=True.
- G=384 vs G=512: delta=0.0008210180623973717, candidate_better=False.
- G=512 vs G=768: delta=0.00016420361247947157, candidate_better=False.
- unweighted vs quality-weighted: delta=0.0, candidate_better=False.

## 11. Best candidate
best deploy candidate: None，EER=None。
best diagnostic candidate: DQ1_quality_diverse_K3_G512_lambda0p2 / mean / quality_weighted，status=diagnostic_only，role=quality_aware_success，EER=0.07569786535303777。
lowest-EER diagnostic record: DQ2_quality_diverse_K5_G384_lambda0p2 / weighted / unweighted，role=security_risk_improved_eer，EER=0.0748768472906404。

## 12. 与之前结果对比
- main CTM: 0.07289326765188835
- CTM-aware retrain v3: 0.0726912972085385
- Representation v1 best: 0.0721264367816092
- global audit best: 0.07198275862068965
- global replication best: 0.07120279146141215
- overlap repair best: 0.07124384236453202
- aux global v1 best: 0.07175697865353037
- Quality-Aware MultiMask selected candidate: 0.07569786535303777
- Quality-Aware MultiMask lowest diagnostic EER: 0.0748768472906404

## 13. 结论与下一步
本阶段严格未训练模型，也未修改 backbone、hash head、z_global 或 hard binary。 bit quality 已从 train embeddings 中估计，包含 stability、discriminability、balance、confidence 与可用的 Final-D4 reliability。 本轮共生成 26 个 mask config，并在 train 上学习 fusion 参数、在 test 上评估。 最佳记录为 DQ1_quality_diverse_K3_G512_lambda0p2，stolen-key EER=0.07569786535303777。 unknown-key EER=0.0003284072249589491，revocation=0.22234904766082764，security guardrails passed=False。 最佳 union coverage=0.9736328125，average mask overlap=0.3509114583333333，security cost=high。 相对 FinalD4 single 的提升为 True，相对 random multi-mask 的提升为 True，相对 top-quality single 的提升为 True。 如果 EER 改善但 security 不过，本阶段结果只能作为 diagnostic，不能作为 deploy candidate。 multi-mask 的主要限制来自 union coverage、mask overlap 与 wrong-key/revocation 的安全成本共同约束。 recommend_promote_to_main_method=False，recommend_multimask_v2=True。 v2 应优先降低 union coverage、加入更强互补约束，并校准 quality-weighted distance 的 revocation margin。
