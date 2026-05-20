# chaotic_system_v2

`chaotic_system_v2` 用来做一个真正公平的混沌模板保护对比：

- 基底模型保持不变：`local_expansion_v2`
- 数据协议保持不变：沿用 `bio/new` 与 `bio/chaotic_system_1` 的缓存与测试协议
- 评测口径保持不变：`unknown-key / stolen-key`、`G=384/512/768/1024`
- 唯一替换的部分：把原来的随机 user key 改成基于混沌序列生成的 user/version-specific key

换句话说，这个目录回答的问题是：

> 在同一个 `local_expansion_v2` 二值码基底上，
> 用 chaos key 替代原来的随机选位 key，
> 指标会如何变化？

## 当前实现的对比对象

本目录实现了 4 个与旧 CTM 完全同口径的 matcher：

- `chaos_raw_hamming_ctm`
- `chaos_confidence_weighted_hamming_ctm`
- `chaos_stable_confidence_hybrid_ctm`
- `chaos_stable_confidence_top384_ctm`

它们与 `bio/new/` 的对应方案唯一差异在于：

- 旧版：`generate_user_key(...)` 使用哈希种子 + 随机无放回选位
- 新版：`generate_chaos_key(...)` 使用 chaos sequence + argsort 选位

## 目录说明

```text
bio/chaotic_system_v2/
├── README.md
├── config.py
├── common_eval.py
├── common_chaos_eval.py
├── run_all_chaos_experiments.py
├── compare_with_random_ctm.py
├── chaos/
├── raw_hamming/
├── confidence_weighted/
├── stable_confidence_hybrid/
├── stable_confidence_top384/
└── results/
```

## 运行方式

运行全部 chaos-CTM 实验：

```bash
python bio/chaotic_system_v2/run_all_chaos_experiments.py
```

与旧随机 CTM 汇总做并排比较：

```bash
python bio/chaotic_system_v2/compare_with_random_ctm.py
```

## 默认实验设置

- base model: `local_expansion_v2`
- cache source: `bio/new/local_expansion_v2_cache.npz`
- test protocol: 每个测试用户第 1 张 enrollment，后 7 张 probe
- chaos map: `logistic`
- version id: `v1`
- key order: 默认将 chaos 选位索引升序排序，尽量与旧 CTM 的“固定 G 位模板”语义保持一致

如果需要更强的“混沌置乱”效果，可以加：

```bash
python bio/chaotic_system_v2/run_all_chaos_experiments.py --preserve-key-order
```

这时模板内部顺序也由 chaos permutation 决定，不再只保留 chaos subset。
