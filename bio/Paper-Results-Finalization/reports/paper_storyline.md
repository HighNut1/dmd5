# Paper Storyline

## 核心故事

- 本文把指纹二值哈希模板保护问题重新表述为一个多目标约束优化问题，而不是单纯追求最低认证 EER。
- 关键方法是 Reliability-aware Chaotic CTM：它在 train-only bit reliability estimation、chaotic key-driven bit selection 和 confidence-weighted Hamming matching 三部分之间形成了可部署的平衡。
- 论文最重要的反例是 Low-EER Post-processing Variant：它说明“更低的认证 EER”并不自动意味着“更安全”或“更可部署”。

## 三个贡献点

1. 提出 reliability-aware chaotic bit selection，与 confidence-weighted Hamming 联动，形成可部署的 cancelable fingerprint binary template 方案。
2. 用 unknown-key audit 和 Pareto analysis 证明，模板保护必须同时考虑认证性能、unknown-key 风险、revocation、结构稳定性和 RawBinary overlap。
3. 通过 Tail-v2 收口，系统展示 RawBinary overlap 改善与 protected-template discriminability 之间的 Pareto tradeoff。

## Reviewer 可能会问什么

- 为什么不用最低 EER 的 PostLow 作为最终方法？
- 为什么 fixed unknown FAR=0 还不能说明 PostLow 安全？
- 为什么 Tail-v2 不继续到 Tail-v3？
- 为什么主方法不是 overlap 更好的 Rank+Imp 或插值点？
- 你们的方法是否只对当前数据集和协议有效？

## 如何回答为什么不用 PostLow

- PostLow 的 fixed-threshold FAR 为 0，只能说明在该阈值下没有观察到误收。
- 但它的 unknown-key EER bootstrap 95% CI 稳定高于 0.001，而且 bit flip 与结构漂移明显超标。
- 因此它是 informative but infeasible 的 Pareto 反例，而不是可部署主方案。

## 如何回答为什么 Tail-v2 不继续

- Tail-v2 已经覆盖了 FreezeBN 与 Rank+Imp 之间的小范围插值和极弱微调。
- 没有出现 deploy 或 near-deploy 新点。
- 继续 Tail-v3 只会增加局部扰动，而不会改变主结论。
- 更合理的下一步是论文收口，或者另开 CTM-aware retraining 作为全新方向。
