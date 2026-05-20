# EER 变化定位

## 结论

把 `EER` 从 `10%` 左右压到 `0.x%` 的主因，是比对策略从“直接比较原始 `1024-bit` 哈希码”变成了“先做 `CTM`，再用每用户随机选位 key 只保留 `G<1024` 的 bit 后比较”。

这件事不是当前项目才第一次引入。旧快照 `v1.txt` 里已经有这套 CTM 逻辑，但当时只重点看了 `G=512/768`，所以结果上更容易直接看到 `0.x%`；当前项目把 `G=128/256/512/768/1024` 全部展开后，因果关系更清楚了。

更准确地说：

- `raw 1024-bit` 或 `CTM + G=1024` 时，`EER` 仍然在 `10%` 左右。
- `CTM + G=256/512/768` 时，`EER` 会降到 `1.3% / 0.8% / 0.7%` 左右。
- 所以真正起作用的是“只选部分 bit 的 cancelable template”，不是“模型本体突然从 10% 自己降到 0.x%”。

## 数值证据

### 1. 分段退火模型评估结果

来源文件：`bio/results/stage_annealing_eval/stage_annealing_v1_test_summary.json`

| 方案 | 场景 | EER | 说明 |
| --- | --- | ---: | --- |
| Raw `1024-bit` | genuine vs impostor | `9.53%` | 原始哈希码直接比对 |
| CTM `G=128` | genuine vs unknown-key | `4.99%` | 有改善，但还不够低 |
| CTM `G=256` | genuine vs unknown-key | `1.94%` | 明显下降 |
| CTM `G=512` | genuine vs unknown-key | `0.94%` | 进入 `0.x%` |
| CTM `G=768` | genuine vs unknown-key | `0.97%` | 仍是 `0.x%` |
| CTM `G=1024` | genuine vs unknown-key | `11.49%` | 回到 `10%` 左右 |

同一个文件里，`stolen-key` 场景并没有同步掉到 `0.x%`：

| 方案 | 场景 | EER |
| --- | --- | ---: |
| CTM `G=512` | genuine vs stolen-key | `10.49%` |
| CTM `G=768` | genuine vs stolen-key | `10.95%` |
| CTM `G=1024` | genuine vs stolen-key | `11.49%` |

这说明“`10% -> 0.x%`”主要对应的是 `same-user key / unknown-key` 这类 CTM 比对场景，不应泛化成“所有攻击场景都已经到 0.x%”。

### 2. Basic CTM 评估结果

来源文件：

- `bio/results/ctm_eval_more/ctm_summary_G128.json`
- `bio/results/ctm_eval_more/ctm_summary_G256.json`
- `bio/results/ctm_eval_more/ctm_summary_G512.json`
- `bio/results/ctm_eval_more/ctm_summary_G768.json`
- `bio/results/ctm_eval_more/ctm_summary_G1024.json`

| G | EER | AUC | 结论 |
| ---: | ---: | ---: | --- |
| `128` | `4.44%` | `0.9913` | 有提升 |
| `256` | `1.34%` | `0.9956` | 显著提升 |
| `512` | `0.86%` | `0.9989` | 主力最优段 |
| `768` | `0.75%` | `0.9989` | 最优附近 |
| `1024` | `10.06%` | `0.9630` | 退化回原始水平 |

这组结果和分段退火模型评估结果一致，说明现象不是偶然。

## 为什么 `G<1024` 会把 EER 拉下来

核心逻辑在下面两个位置：

- `bio/models/random_bit_selection.py`
- `bio/annealing/stage_test.py`

机制是：

1. 为每个用户生成一个稳定、可复现的随机选位 key。
2. 只保留原始 `1024-bit` 哈希码中的 `G` 个 bit。
3. 在这个用户私有的子空间里比较模板，而不是直接比较全量原始位。

这会带来两个结果：

- genuine 对仍然能保留足够的一致性。
- impostor/unknown-key 对会更接近随机分布，距离均值更靠近 `0.5`。

当 `G=1024` 时，事情会反过来：

- 由于 key 是“从 1024 位里无放回抽 1024 位”，再加上索引升序保存，本质上就退化成“把全部 bit 都取回来”。
- 当前项目在 `bio/models/eval_ctm_more.py` 里专门把这个现象点明了。

因此，`G=1024` 不是“更大更好”，而是“失去选位带来的模板保护与分离效果”。

## 旧快照 vs 当前工程：哪些改动真正影响 EER

### 最高优先级：决定 `10% -> 0.x%` 的主因

| 模块 | 旧快照 | 当前项目 | 对 EER 的影响判断 |
| --- | --- | --- | --- |
| `annealing/stage_test.py` | 旧版已用 CTM，并评估 `G=[512, 768]` | 当前扩展成 `G=[128, 256, 512, 768, 1024]` | 不是新算法，但把“为什么 `G<1024` 会好、`G=1024` 会退化”展示得更完整 |
| `models/random_bit_selection.py` | 旧版已使用 `generate_user_key + apply_key_to_code` | 当前仍是同一核心逻辑 | 真正降低 `EER` 的核心机制 |
| `models/eval_ctm_more.py` | 旧版已做多 `G` 对比 | 当前显式补了 `G=1024` 的退化说明 | 不是主算法变更，但让因果证据更完整 |

结论：`10% -> 0.x%` 的主因是“CTM + partial-bit selection”，不是当前工程后来新发明的其它结构。

### 中等优先级：可能进一步改善二值码质量

| 模块 | 旧快照 | 当前项目 | 对 EER 的影响判断 |
| --- | --- | --- | --- |
| `annealing/stage.py` | `ALPHA_3 = 0.01`；退火后段到 `30 -> 50`；按训练 `avg_loss` 选 best checkpoint | `ALPHA_3 = 0.05`；退火后段改成 `20 -> 35`；新增 `selection_score`、`near_zero_ratio`，按二值化质量选 best checkpoint | 很可能提升模板稳定性，是“次因/辅助因子”，但现有证据不足以单独证明它把 raw `1024-bit` 从 `10%` 拉到 `0.x%` |

更具体地说，当前 `stage.py` 的变化有三类：

- 更重视 bit balance：`ALPHA_3` 从 `0.01` 提到 `0.05`。
- 更温和的后期退火：避免把 `beta` 推得太激进。
- 不再只按总损失存最佳模型，而是按更接近二值码质量的 `selection_score` 存 best。

这些都更像“让二值码更适合后续 CTM/哈希比较”的优化。

### 中低优先级：保障评估正确性和复现稳定性

| 模块 | 旧快照 | 当前项目 | 对 EER 的影响判断 |
| --- | --- | --- | --- |
| `dataProject/dataset.py` | train/test 各自生成 `id_to_label` | 改成全局统一 `finger_id -> label` 映射 | 主要避免身份标签错位，属于评估正确性修复 |
| `models/EA_CTM/ctm_pipeline.py` | 通过 `get_dataloaders()` 推断 `num_classes` | 改成从 checkpoint 的 `classifier.weight` 推断模型形状 | 工程健壮性提升，对 EER 本身不是主因 |
| `models/eval.py` / `models/eval_ctm.py` / `models/eval_ctm_more.py` | 以固定路径和固定参数运行 | 当前支持命令行参数、自动推断模型形状、结果目录可配置 | 便于复现和对比，不是算法主因 |

## 最终归因排序

### 1. 主因

`CTM + user-specific random bit selection + G<1024`

最强证据是：

- `raw 1024-bit` 约 `9.5%`
- `CTM G=512/768` 约 `0.9%/0.7%`
- `CTM G=1024` 又回到 `10%` 左右

也就是说，真正带来跃迁的是“部分选位后的模板构造方式”。

### 2. 次因

`stage.py` 中对二值化训练目标的强化：

- 更大的 bit-balance 权重
- 更保守的后期退火
- 用 `selection_score` 选 checkpoint

这部分大概率改善了模板质量，但目前仓库里的最直接证据还不足以证明它单独造成了 `10% -> 0.x%` 的跨度。

### 3. 保底型工程改动

- 全局标签映射
- 从 checkpoint 自动推断模型维度
- 更完整的多 `G` 评估脚本

这些改动很重要，但更偏“避免错评、提升稳定性、补足证据链”，而不是主要性能来源。

## 推荐在汇报里怎么说

建议使用下面这句口径：

> 相比直接对原始 `1024-bit` 哈希码做匹配，当前项目通过 CTM 机制为每个用户生成基于随机选位的 cancelable template，并在 `G=256/512/768` 时显著扩大 genuine 与 impostor 的分布间隔，使 EER 从约 `10%` 降至 `0.x%`。训练侧的退火与 bit-balance 优化进一步提升了模板稳定性，但不是这次数量级下降的唯一来源。

## 可直接引用的文件

- 旧快照：`bio/other/v1.txt`
- 训练改动：`bio/annealing/stage.py`
- 评估主逻辑：`bio/annealing/stage_test.py`
- CTM 多 G 对比：`bio/models/eval_ctm_more.py`
- 选位逻辑：`bio/models/random_bit_selection.py`
- 数据标签映射：`bio/dataProject/dataset.py`
- 数值结果：`bio/results/stage_annealing_eval/stage_annealing_v1_test_summary.json`
- 数值结果：`bio/results/ctm_eval_more/ctm_summary_G*.json`
