# RankFusion Fix

本实验是 `RankFusion-Sanity` 之后的修正实验。

上一轮已经确认旧 `current rank_fusion` 存在 tie/index bias，因此 `constant-current` 的强结果只能当 diagnostic bias，不能当 deploy 方案。

本轮的核心目标是：

1. 修掉旧 current rank fusion 的隐式 bit-index tie-breaking；
2. 在 reliability 无信息时，让 selector 明确退回 pure chaos / A-best；
3. 重新检查 `train-global / shuffled / random / inverted` 在 fixed rank fusion 下是否仍有意义。

稳定版 `stable_fixed_rank` 的设计原则：

1. reliability 全相等时，直接退回 pure chaos；
2. reliability 存在 tie 时，使用 average rank；
3. 不允许使用 bit index 作为 tie-break；
4. 不训练模型；
5. 不修改 raw embedding；
6. 不修改 raw binary；
7. 不做 confidence gate；
8. 不把旧 constant-current 当 deploy 主方案。

最终结论必须区分：

1. old biased result；
2. fixed neutral behavior；
3. true deploy reliability signal；
4. 下一步更像 `Reliability-Redesign` 还是 `Deploy-Refine`。
