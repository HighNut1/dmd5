# B-deploy Random Reliability Control Stability

本实验是 `B-deploy` 之后的归因验证实验，目标是判断 `random reliability control` 的强结果是否稳定，还是只是偶然抽中了一个异常强的随机 seed。

几个原则需要明确：

1. `random reliability control` 不是 deploy 方案。
2. 它的作用是检验 `B-family` 的收益，究竟来自真实 reliability，还是更多来自 `rank-fusion + chaos keyed selection`。
3. 旧的 `B diagnostic` 使用了 `test-global reliability`，这里只把它当作 upper bound/diagnostic reference，不当作 deploy 结论。
4. `train-global reliability` 仍然是当前 deploy reference。
5. 本轮不训练模型、不改 raw embedding、不改 raw binary、不做 confidence gate，也不接 KC-NCT。
6. 结论必须区分“性能最优”和“可部署、可解释”。

本目录只写入以下内容：

- `run_b_deploy_random_control_stability.py`
- `chaos_sequence_utils.py`
- `confidence_selector_utils.py`
- `random_reliability_utils.py`
- `configs/`
- `cache/`
- `results/`

输入 embedding：

- test: `iter2 mix test embedding`
- train reliability: `iter2 mix train embedding`

协议保持与 `CTM-chaotic/B` 一致：

- enrollment 取每个 user/finger 的最小 `impression_id`
- 其余 impression 做 genuine probe
- 其他用户做 impostor / stolen attack
- 统一评估 `full1024 / CTM unweighted / CTM weighted / unknown-key / stolen-key / revocation`

本轮重点实验组：

- `S0_random_baseline`
- `S1_PRNG_control`
- `S2_A_best_pure_chaos`
- `S3_train_global_best`
- `S4_random_reliability_multiseed`
- `S5_shuffled_train_reliability`
- `S6_inverted_train_reliability`
- `S7_constant_reliability_control`

如果计算量过大，执行策略遵循题目允许的 fallback：

- 优先保留 random reliability seeds 多样性
- 至少保留 `eta=0.05` 和 `eta=0.08`
- 至少保留 `core_window` 与 `large_30`
- `large_50` 和 `alt prefixes` 优先聚焦主问题最关键的 random-control/reference 组

最终结论请以 `results/random_control_stability_summary.json` 为准，其中会明确回答：

- baseline 是否复现
- `seed=20260504` 是否复现
- random reliability 多 seed 是否稳定
- shuffled / inverted / constant control 对 reliability 归因意味着什么
- 当前更应继续 `B-deploy-refine`，还是先重新设计 reliability 定义
