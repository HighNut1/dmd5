# Reliability-Redesign

本实验是 `RankFusion-Fix` 之后的 train-only reliability 重设计实验。

核心原则：

1. `old current rank_fusion` 不再作为 deploy 方案。
2. 本轮固定使用 `stable_fixed_rank`，不允许 hidden bit-index tie-break。
3. reliability 只能从 `train embedding` 统计得到，不能把 `test-global reliability` 当 deploy candidate。
4. 不训练模型、不改 raw embedding、不改 raw binary、不做 confidence gate。
5. 目标是找到真正可解释的：
   - 类内 genuine bit 更稳定；
   - 类间 impostor bit 更可分；
   - 在 fixed rank fusion 下稳定优于 `A-best` 和 `confidence_mean` baseline。
6. `random / shuffled / inverted` 只是 control，不是 deploy。
7. 最终结论必须区分：
   - performance best
   - deploy allowed
   - reliability semantic supported
   - whether next step is `Deploy-Refine` or `Structural-Prior` or `RawBinary-TailImprove`
