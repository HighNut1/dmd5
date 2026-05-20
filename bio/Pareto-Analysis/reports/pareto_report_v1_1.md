# Pareto Frontier Analysis V1.1 Report

## 1. 目的

V1.1 的目标是在 Pareto-Analysis V1 基础上整合 Unknown-Key-Risk-Audit 结果，重新计算更严谨的 safe feasible Pareto frontier，并输出更干净的图和报告。本阶段不训练模型、不重新评估模型，也不改写任何旧实验目录。unknown audit summary、fixed-threshold audit 和 bootstrap CI 均已回填。 附加说明：plots saved: 6。

## 2. V1.1 更新内容

- `fixed_unknown_far`
- `bootstrap CI`
- `unknown_risk_status`
- `safe_feasible frontier`
- `structural_drift_status`
- `pareto_role`

## 3. Unknown-key Audit 回填结果

PostLow unknown-key EER observed 约 0.002284，bootstrap 95% CI 为 [0.001901, 0.002630]，稳定高于 0.001。PostLow fixed_unknown_far = 0.000000。因此不能说它在 fixed threshold 下已经误收，但它的 unknown-key EER guardrail 失败，且 `structural_drift_status=fail`，说明该点仍然不能作为最终候选。

## 4. Feasible Pareto Frontier 定义

`safe_feasible` 要求同时满足：`unknown_key_eer <= 0.001`、`revocation >= 0.396`，以及 `fixed_unknown_far <= 0.001`；如果 `fixed_unknown_far` 缺失，只有在 `unknown_key_eer == 0` 且 `unknown_risk_status=safe` 时才允许视为通过。`deploy_feasible` 则进一步要求认证能力不差于当前主 CTM；对 RawBinary refinement 类点，还必须额外满足 bit stability、gate、all-pairs 和 overlap 的 baseline guardrail。

## 5. Authentication vs Unknown-key

图：[`auth_vs_unknown_v1_1.png`](../plots/auth_vs_unknown_v1_1.png) 和 [`auth_vs_unknown_feasible_v1_1.png`](../plots/auth_vs_unknown_feasible_v1_1.png)。

第一张图保留所有点，因此 PostLow 仍然会因为更低的 stolen-key EER 出现在 overall frontier 上，但它同时暴露了更高的 unknown 风险。第二张图只保留 `safe_feasible=true` 的点，展示真正可落入安全可行区域的 frontier。两张图共同说明：低 EER 点与安全可行点不是一回事。

## 6. Authentication vs Revocation

图：[`auth_vs_revocation_feasible_v1_1.png`](../plots/auth_vs_revocation_feasible_v1_1.png)。

revocation 高并不自动代表主方案更好。像 Trainable 这种点可以有更高 revocation，但如果 stolen-key EER 明显差于主 CTM，就不能作为最终主方案。当前主 CTM 仍然是认证性能与可撤销性之间更平衡的点。

## 7. Overlap vs CTM Stolen-key

图：[`overlap_vs_ctm_feasible_v1_1.png`](../plots/overlap_vs_ctm_feasible_v1_1.png)。

FreezeBN 把 CTM stolen-key EER 压到 0.072663，但 overlap 为 0.057666，高于主 CTM 的 0.056689。Rank+Imp 则把 overlap 压到 0.055762，优于主 CTM，但 stolen-key EER 回到 0.072969。这说明 RawBinary 微调里存在清晰的 overlap 与 CTM EER tradeoff。

## 8. Bit Stability and Structural Drift

图：[`bitflip_vs_ctm_v1_1.png`](../plots/bitflip_vs_ctm_v1_1.png)。

PostLow 的 `bit_flip_vs_R0=0.082593`，明显高于 0.015 guardrail，因此 `structural_drift_status=fail`。相比之下，FreezeBN 与 Rank+Imp 的 bit flip 分别约为 0.009090 和 0.010018，稳定性明显更好。这也支持“单纯压低 EER 可能会破坏二值结构”的解释。

## 9. Key Findings

1. 该任务是多目标约束优化。
2. 单纯低 EER 不足以作为最终标准。
3. PostLow 是 informative but infeasible。
4. 当前主 CTM 是安全可行区域中的平衡点。
5. RawBinary 微调仍有希望，但必须用 safe feasible Pareto frontier 判断。

## 10. 下一步建议

继续 StageB-Refine-Tail-v2，但只做小范围 checkpoint interpolation 和弱 tail 微调。新点必须追加到 `pareto_master_table_v1_1`，再判断是否进入 safe feasible frontier。如果后续新点仍然只是局部改善、却没有进入安全可行前沿，就应停止继续调参，并把结果写成清晰的 tradeoff 结论。

## 11. 结论

当前最稳妥的结论是：主 CTM 仍是安全可行区域内的平衡方案，而 PostLow 只应保留为揭示 security-performance tradeoff 的诊断点。
