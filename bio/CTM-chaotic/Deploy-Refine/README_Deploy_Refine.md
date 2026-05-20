# Deploy-Refine

本实验是 `Reliability-Validation-Stability` 之后的 `R7-centered refine`。

结论前提：

1. `R7` 已经是 validated deploy candidate。
2. 本轮只在 `R7` 附近做小范围参数 refine。
3. 本轮固定使用 `stable_fixed_rank`。
4. 本轮不训练、不改 raw embedding、不改 raw binary。
5. 本轮不使用 test-global reliability。
6. `random / shuffled / inverted` 只作为 control。
7. 目标是判断是否存在能稳定替代 `R7` 的 refined candidate。
8. 如果没有稳定替代者，就保留 `R7` 进入 `Paper-Results`。
