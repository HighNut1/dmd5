# RankFusion Sanity

本实验是 `B-deploy-random-control` 之后的 sanity check。

目标不是继续追最低 EER，而是解释为什么 `constant / shuffled / random reliability` 会出现异常强结果。

核心怀疑点：

1. current `rank_fusion` 可能存在 tie-breaking / bit-index prior；
2. `constant reliability` 可能并不是“中性 control”，而是在 current 实现下退化成某种 index bias；
3. `train reliability` 的方向是否真的携带语义，还是更多被 selector 机制掩盖。

本轮严格限制：

1. 不训练模型；
2. 不修改 raw embedding；
3. 不修改 raw binary；
4. 不接 KC-NCT；
5. 不做 confidence gate；
6. 不把 `constant / random / shuffled reliability` 直接当成 deploy 主方案。

最终结论必须区分：

1. 性能最优；
2. 可部署；
3. 可解释；
4. 是否存在实现偏置。
