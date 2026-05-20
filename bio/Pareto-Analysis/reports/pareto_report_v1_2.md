# Pareto Frontier Analysis V1.2 Report

## 1. 目的

V1.2 的目标是把 StageB-Refine-Tail-v2 产生的新点并入 Pareto V1.1，形成最终的 RawBinary tail-refine tradeoff 分析，并明确是否还值得继续 Tail-v3。本次共追加 23 个 Tail-v2 新点，合并后总点数为 38。 附加说明：plots saved: 5。

## 2. Tail-v2 输入概览

- R0 reproduced: True
- A_eval reproduced: True
- B_eval reproduced: True
- interpolation completed: True
- microtrain completed: True
- deploy_candidate=false: True
- near_deploy=false: True
- best=A_eval/A: True

## 3. Tail-v2 合并结果

新增 Tail-v2 点数为 23。合并后 `safe_feasible` 点共有 27 个，`deploy_feasible` 点共有 1 个，其中 Tail-v2 新点没有贡献新的 deploy / near-deploy 候选。Tail-v2 线显著扩充了 RawBinary 的安全前沿与 tradeoff 证据，但没有改变最终主方案。

## 4. Interpolation Analysis

图：[`rawbinary_tail_tradeoff_v1_2.png`](../plots/rawbinary_tail_tradeoff_v1_2.png) 与 [`overlap_vs_ctm_v1_2.png`](../plots/overlap_vs_ctm_v1_2.png)。

alpha=0 对应 Mix0，代表 FreezeBN/A 一侧：CTM EER 最好，但 overlap 仍高于 baseline。alpha=1 对应 Mix100，代表 Rank+Imp/B 一侧：overlap 与 gate 更接近 B 侧，但 CTM EER 略差于主 CTM。alpha=0.4 的 Mix40 已把 overlap 压回 baseline 左右，alpha=0.5 的 Mix50 甚至在 overlap-CTM 二维投影上进入了比主 CTM 更有利的象限，但它们的 gate 仍未过 deploy guardrail。因此，从完整 deploy 约束看，中间点并没有进入 deploy 区域。

## 5. Microtrain Analysis

极弱微调产生了一批 `safe_feasible` 点，但没有任何点升级为 deploy。像 0.072668 级别的 CTM EER 改善说明微调仍然能动到 protected discriminability，但诸如 V2_T3 batch10 这样的代表点仍然没有把 overlap 一起拉回 deploy 区域，因此只能作为 safe frontier 或 tradeoff 证据，而不是最终候选。

## 6. Updated Pareto Frontier

图：[`auth_vs_unknown_v1_2.png`](../plots/auth_vs_unknown_v1_2.png)、[`overlap_vs_ctm_v1_2.png`](../plots/overlap_vs_ctm_v1_2.png) 与 [`bitflip_vs_ctm_v1_2.png`](../plots/bitflip_vs_ctm_v1_2.png)。

主 CTM 仍然是唯一稳定满足完整 deploy 条件的主方案。FreezeBN/A 与 Tail-v2 的若干新点丰富了 `safe_feasible` frontier；Rank+Imp/B 与部分插值点则展示了 overlap 改善的另一侧。与此同时，PostLow 仍然是 low-EER but infeasible 的反例，Tail-v2 的新点虽然 `unknown=0` 且 `bit_flip` 都很安全，但并没有替换掉主 CTM。

## 7. RawBinary Tradeoff Conclusion

RawBinary refinement reveals a Pareto tradeoff between overlap reduction and protected-template discriminability.

中文：RawBinary 微调揭示了原始二值 overlap 改善与 protected CTM 判别性之间的 Pareto 权衡。

具体来说，FreezeBN/A 更偏向 CTM 侧，Rank+Imp/B 更偏向 overlap 侧；Mix40、Mix50 等中间点进一步证明了两者之间不是简单单调改进，而是“某些指标继续变好时，另一些关键 guardrail 又开始回退”的多目标权衡。

## 8. Stop Tail Refinement Decision

当前结论已经足够明确：不继续 Tail-v3。Tail-v2 已经把 FreezeBN 到 Rank+Imp 之间的小范围插值与极弱微调都扫过了一遍，但仍然没有产出 deploy / near-deploy 新点，因此继续沿这条 Tail refine 线加码只会增加局部扰动，而不会改变最终结论。

## 9. Next Step

建议直接进入 Paper-Results-Finalization，把 MainCTM、PostLow、FreezeBN/A、Rank+Imp/B 与 Tail-v2 线的 tradeoff 故事整理成最终结果。如果还想追求比当前更大的改进，应另开 CTM-Aware-Hash-Retrain 作为新方向，而不是继续在现有 RawBinary tail refine 线上做局部调参。

## 10. 结论

主 CTM 仍是最终 deploy-feasible 主方案，而 Tail-v2 的价值在于把 RawBinary overlap-vs-CTM 的 Pareto 权衡彻底补齐并收口。
