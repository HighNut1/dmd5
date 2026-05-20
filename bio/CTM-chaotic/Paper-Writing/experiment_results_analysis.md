# Experiment Results Analysis

## 1. `main_results.csv`

- 这个表回答什么问题：在所有基线、主方案和关键消融中，哪一种方法最适合作为当前 paper/report 的最终 protected-template 方案。
- 关键观察：Final D4 的 stolen-key EER 为 7.29%，低于 Random CTM、A-best、Train confidence_mean 和 R7，同时 unknown-key EER 保持 0.00%，revocation 为 `0.409`。
- 对最终方法的支持：该表直接支持“Final D4 是当前 final”的结论，因为它在 deployable protected-template 路线中给出了最低主指标。
- Caveat：该表同时包含 full matching 与 protected CTM 行，阅读时不能把 full1024 行直接当作 protected-template 结果解释。

## 2. `method_evolution.csv`

- 这个表回答什么问题：方法从随机选位到最终 D4 的收益是如何逐步积累起来的。
- 关键观察：Random CTM 到 pure chaos 的提升较小，Train confidence_mean 的下降更明显，R7 再进一步降低，而 Final D4 最终达到 7.29%。
- 对最终方法的支持：它说明最终收益并非单一步骤贡献，而是由 train-only reliability、confidence 与 genuine stability 融合、以及后续 D4 refine 共同形成。
- Caveat：随机与 PRNG 行在历史汇总表中与 `main_results.csv` 存在轻微来源差异，因此方法演进应以该表自身口径为准。

## 3. `security_metrics.csv`

- 这个表回答什么问题：各 protected-template 方法在 stolen-key、unknown-key 与 revocation 上是否同时满足 guardrail。
- 关键观察：Final D4 的 unknown-key EER 为 0.00%，revocation 为 `0.409`，两项 guardrail 均通过；D4 soft-binary 虽然 stolen-key 接近，但 unknown-key 失守。
- 对最终方法的支持：它证明 Final D4 不是单纯追求低 stolen-key EER，而是在安全约束下取得的平衡结果。
- Caveat：revocation 不是越高越好就能单独决定主方案，仍需与认证性能和 deployability 联合解读。

## 4. `stability_prefix_results.csv`

- 这个表回答什么问题：Final D4 与其他方案在多前缀、多 seed 冻结条件下是否稳定。
- 关键观察：Final D4 在四个 prefix 下的 `large_100` 分别约为 7.29%、7.31%、7.30%、7.30%，波动较小。
- 对最终方法的支持：它支持“不是单一 seed 偶然结果”的判断，是 frozen final candidate 可以写入报告的重要依据。
- Caveat：当前仅覆盖四个冻结 prefix，不能把这一步解释为对所有可能 key 空间的完全穷尽。

## 5. `kcnct_retest_ablation.csv`

- 这个表回答什么问题：KC-NCT 分支是否适合作为主认证方案继续推进。
- 关键观察：最佳 KC-NCT 分支的 stolen-key EER 达到 11.08%，显著高于 raw identity 和 Final D4。
- 对最终方法的支持：它为“不保留 KC-NCT 作为 main scheme”提供直接证据。
- Caveat：KC-NCT 某些分支在 unlinkability 上较强，因此其价值更适合被解释为诊断参考，而不是当前主线。

## 6. `chaos_selector_ablation.csv`

- 这个表回答什么问题：纯随机、PRNG、pure chaos 与 reliability-aware chaos 之间的差异来自哪里。
- 关键观察：A-best pure chaos 优于 Random / PRNG，说明 chaos selector 本身有效；但 Final D4 仍优于 A-best，说明主要收益并不来自 chaos 单独一项。
- 对最终方法的支持：它支持“保留 chaos，但不把 pure chaos 误判为主要提升来源”的结论。
- Caveat：该表中还包含 test-global 诊断项，虽然数值可能较强，但不满足最终 deploy 约束。

## 7. `reliability_ablation.csv`

- 这个表回答什么问题：不同 reliability 公式中，哪一种最适合作为 frozen final。
- 关键观察：train confidence_mean 明显优于无 reliability；R7 hybrid 进一步下降；Final D4 用 `0.3/0.7` 的 rank-percentile 融合取得最优 stolen-key EER。
- 对最终方法的支持：它直接说明 train-only reliability 是主要收益来源，而 genuine stability 是关键增强项。
- Caveat：部分 shuffled/random control 在某些统计上可能看起来很强，但这些结果并不具备稳定语义支撑，不能据此重定义 final candidate。

## 8. `rankfusion_fix_ablation.csv`

- 这个表回答什么问题：旧版 rank fusion 的“强结果”是否真实可靠。
- 关键观察：`old constant-current` 虽然数值极低，但 selected low/high ratio 强烈失衡；修复为 `stable_fixed_rank` 后，constant 方案退回到接近 A-best 的水平。
- 对最终方法的支持：它支持 Final D4 明确不使用 hidden bit-index tie-break，并说明修复后的 D4 结果更可信。
- Caveat：该表更像机制诊断，而非单纯性能排行榜，解读重点应放在偏置来源而不是单行最优值。

## 9. `binarization_ablation.csv`

- 这个表回答什么问题：hard-binary、continuous 与 soft-binary 在 full matching 和 protected CTM 两个场景中谁更优。
- 关键观察：在 full matching 下，continuous 与 soft-binary 均优于 hard-binary；但在 protected CTM 下，D4 hard-binary CTM 以 7.29% 保持当前最优，而 D4 continuous / soft-binary 未同时满足最终需求。
- 对最终方法的支持：它解释了为什么当前主方案仍保留 hard-binary CTM，而 continuous / soft-binary 被视为后续改进方向。
- Caveat：该表不能被误解为“hard-binary 全面优于 continuous/soft”；结论仅限于当前 protected-template 主目标与 guardrail 约束下。
