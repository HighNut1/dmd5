# Method Description

## 1. 输入与输出

输入为指纹 backbone 输出的 `raw embedding`，长度为 1024。输出为面向 protected-template 认证的 `selected hard-binary template` 及其对应的 confidence-weighted matching score。最终系统既保留 key-dependent cancelable protection，又能在 frozen protocol 下评估 stolen-key、unknown-key 与 revocation。

## 2. Hard-binary template

首先对原始 embedding 逐维执行 `hard_sign`：

```text
b_i = 1, if x_i >= 0
      0, otherwise
```

这一步得到长度为 1024 的 hard-binary template。该模板与 continuous / soft-binary 相比更容易部署，也更直接对应 Hamming 类匹配，但会引入一定信息损失。

## 3. Train-only reliability 计算

对每一个 bit `i`，在训练集上计算两个量：

```text
confidence_mean_i = mean(abs(train_embedding[:, i]))
genuine_stability_i = 1 - train_genuine_flip_rate_i
```

其中，`confidence_mean_i` 描述第 `i` 个 bit 的幅值置信度，`genuine_stability_i` 描述同类样本内部该 bit 是否稳定。两者均仅由训练集得到，不读取测试集统计量，因此满足 train-only 约束。

## 4. stable_fixed_rank

Final D4 不直接在原值空间做融合，而是先对两个 reliability 分量做 `rank_percentile` 归一化，然后执行固定权重融合：

```text
score_i = 0.3 * rank_percentile(confidence_mean_i)
        + 0.7 * rank_percentile(genuine_stability_i)
```

`stable_fixed_rank` 的目的有两点。其一，避免不同分量数值尺度不一致时产生的偏置；其二，在 tie 发生时使用平均 rank，并在 reliability 常数化时退回到 pure chaos，而不是借助 bit index 做 tie-break。这样可显式消除 hidden index bias。

## 5. Chebyshev chaos sequence

Final D4 的 key-dependent selector 使用 Chebyshev chaotic map，固定参数为：

- `map_type = chebyshev`
- `order = 6`
- `burn_in = 100`
- `G = 768`
- `eta = 0.04`

其作用不是单独决定最终优劣，而是为 selected bits 提供与 key 相关的扰动顺序，使模板具备 cancelable 与 revocable 的 key-dependent 结构。

## 6. selected bits 生成

先根据 reliability score 获得全体 bits 的稳定排序，再将 Chebyshev chaos 生成的 key-dependent 顺序作用于排序过程，得到 selected-bit pattern。由于采用 `stable_fixed_rank`，该过程不会因为固定索引偏置而偏向低维 bit，也不会因为 constant reliability 而伪造出不真实的强结果。

## 7. Confidence-weighted Hamming

Final D4 在 selected bits 上进行 `confidence_weighted_hamming` 匹配。若 `b_i^a` 与 `b_i^b` 为两份二值模板在第 `i` 位的值，`w_i` 为由 `abs(raw_embedding)` 导出的权重，则距离可理解为：

```text
d(a, b) = sum_i w_i * 1[b_i^a != b_i^b] / sum_i w_i
```

其中权重经过 `confidence_power = 2.0` 以及逐样本均值归一化处理。这样可以让高置信的 selected bits 对最终匹配有更大影响。

## 8. stolen-key / unknown-key / revocation 的评估关系

- `stolen-key EER` 用于评估在攻击者掌握保护变换相关信息时，系统仍能否保持认证区分能力。
- `unknown-key EER` 用于检查错误 key 或未知 key 条件下是否会产生异常可匹配性；Final D4 固定为 `0.0`。
- `revocation unlinkability` 用于衡量不同 key 下模板之间的可分离程度；Final D4 固定为 `0.409032850861549`，表格中可四舍五入显示为 `0.409`。

这三个指标共同决定一个 protected-template 方案是否可作为主方案推进，而不是单看单一认证性能。

## 9. 与 KC-NCT 的区别

KC-NCT 路线在本项目中属于历史分支。其问题在于虽然某些 revocation / unlinkability 指标较高，但 `stolen-key EER` 明显升高，认证性能代价过大。Final D4 则完全不依赖 KC-NCT、不引入额外可训练块，也不重定义模板结构，而是在既有 hard-binary embedding 上进行 train-only reliability 与 chaotic selected-bit protection。

## 10. 与 continuous / soft-binary 的区别

continuous 与 soft-binary 在 full matching 场景下通常优于 hard-binary，这说明 hard sign 会造成信息损失。但在当前 protected CTM 场景中，Final D4 hard-binary CTM 取得了最低的 stolen-key EER，并同时满足 unknown-key 与 revocation guardrail。因此，continuous / soft-binary 目前被保留为分析与后续改进方向，而不是当前最终主方案。
