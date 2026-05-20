# Annealing / Margin-aware Binarization History Audit Report

## 1. 目的

本报告的任务是只读审计旧 `annealing` 目录，以及它关联的旧 `results` / `checkpoints` 元信息，专门回答过去到底做过哪些 annealing、margin-aware binarization、inter-margin、stage-margin-decorr 尝试。本阶段不训练模型，不修改旧结果，也不覆盖任何旧目录。

## 2. 旧 annealing 方向做过什么

从源码和结果来看，旧 annealing 线至少包含以下几类实验：

- `stage.py` / `stage_test.py`：分段或线性 beta annealing，本质上是硬化 `tanh(beta z)` 的基础线。
- `zero.py` / `zero_test.py`：在 `hash_code=tanh(beta z)` 上加 zero-margin penalty，试图让软二值输出远离 0。
- `class_Consistency_Constraint.py` / `Intra_class_test.py`：做类内一致性约束，减小同类样本在 hash 空间的散度。
- `inter_margin.py` / `intra_outer.py` / `intra_outer_sweep.py` / `inter_outer_test.py`：做类间中心 margin、类内一致性和 inter-margin 参数搜索。
- `stage_margin_decorr.py` / `stage_margin_decorr_v2.py` / `stage_margin_decorr_search.py` / `stage_margin_decorr_test.py`：在 stage-wise annealing 上叠加 `prebinary_margin_loss(z_prebinary)` 和 `decorrelation_loss(hash_code)`，这是最接近今天 margin-aware binarization 的一条线。
- `compare_ctm_results.py` / `export_ctm_report.py`：对旧实验的 raw 1024-bit 与 CTM unknown/stolen EER 做汇总。

对应的历史实验聚合表如下：

| Experiment | Script | Epochs | Beta | Margin params | Available metrics |
| --- | --- | --- | --- | --- | --- |
| inter_margin_search_v1 | inter_margin.py | NaN | NaN -> NaN | N/A | near_zero_ratio|ranked_results|selection_score |
| intra_consistency_v1 | Intra_class_test.py | 50 | 1.0 -> 50.0 | N/A | beta|ctm.stolen_key.eer|ctm.unknown_key.eer|e1_semantic|e2_binary|e3_balance|e4_intra_consistency|epoch|epoch_time_sec|raw_1024bit.eer|total_loss |
| intra_outer_sweep_v1 | intra_outer_sweep.py | NaN | NaN -> NaN | N/A | near_zero_ratio|ranked_results|selection_score |
| intra_outer_v1 | inter_outer_test.py | 50 | 1.0 -> 50.0 | {"inter_margin": 60} | beta|ctm.stolen_key.eer|ctm.unknown_key.eer|e1_semantic|e2_binary|e3_balance|e4_intra_consistency|e5_inter_separation|epoch|epoch_time_sec|raw_1024bit.eer|total_loss |
| no_binarization_v1 | baseline.py | NaN | NaN -> NaN | N/A | N/A |
| stage_annealing_v1 | stage_test.py | 50 | 1.0 -> 50.0 | N/A | beta|ctm.stolen_key.eer|ctm.unknown_key.eer|e1_semantic|e2_binary|e3_balance|epoch|epoch_time_sec|raw_1024bit.eer|total_loss |
| stage_annealing_v2 | stage.py | 50 | 1.0 -> 35.0 | {"near_zero_threshold": 0.2} | beta|e1_semantic|e2_binary|e3_balance|epoch|epoch_time_sec|total_loss|train|val|val.bit_balance_abs_mean|val.e1_semantic|val.e2_binary|val.e3_balance|val.hash_abs_mean|val.near_zero_ratio|val.selection_score|val.total_loss |
| stage_margin_decorr_search_v1 | stage_margin_decorr_search.py | NaN | NaN -> NaN | N/A | near_zero_ratio|ranked_results|selection_score |
| stage_margin_decorr_v1 | stage_margin_decorr.py | 50 | 1.0 -> 35.0 | {"near_zero_threshold": 0.2, "prebinary_margin": 0.3} | beta|ctm.stolen_key.eer|ctm.unknown_key.eer|epoch|epoch_time_sec|raw_1024bit.eer|train|val|val.bit_balance_abs_mean|val.e1_semantic|val.e2_binary|val.e3_balance|val.e4_prebinary_margin|val.e5_bit_decorrelation|val.hash_abs_mean|val.near_zero_ratio|val.selection_score|val.total_loss |
| stage_margin_decorr_v2 | stage_margin_decorr_v2.py | 50 | 1.0 -> 35.0 | {"near_zero_threshold": 0.2, "prebinary_margin": 0.15} | beta|ctm.stolen_key.eer|ctm.unknown_key.eer|epoch|epoch_time_sec|raw_1024bit.eer|train|val|val.bit_balance_abs_mean|val.e1_semantic|val.e2_binary|val.e3_balance|val.e4_prebinary_margin|val.e5_bit_decorrelation|val.hash_abs_mean|val.near_zero_ratio|val.selection_score|val.total_loss |
| zero_margin_v1 | zero.py | 50 | 1.0 -> 50.0 | {"zero_margin": 0.5} | beta|ctm.stolen_key.eer|ctm.unknown_key.eer|e1_semantic|e2_binary|e3_balance|e4_zero_margin|epoch|epoch_time_sec|raw_1024bit.eer|total_loss |

## 3. 旧方法的核心思想

旧方法的核心思路并不单一，而是几种不同目标的混合：

- `zero_margin_penalty` 想做的是“远离 0”，但它作用在 `hash_code=tanh(beta z)` 上，因此更像软饱和惩罚，而不是直接优化 `z_prebinary` 的 sign-margin。
- `prebinary_margin_loss` 想做的是“在 sign 前把 z 推离 0”，这才真正接近今天说的 margin-aware binarization。
- `inter_margin / inter-center` 想做的是类间 margin，让不同类中心拉开。
- `class consistency / intra consistency` 想做的是类内压缩，让 genuine 更稳定。
- `bit balance` 和 `quantization_loss` 想做的是让码更均衡、更接近二值端点。
- `decorrelation` 想做的是降低 bit redundancy，提升编码信息密度。

从 `annealing_loss_inventory.csv` 的内容看，旧方向里没有清晰实现 teacher-anchor / teacher-positive / teacher-negative / hard-negative / pair-loss 那一类组件；更明确存在的是 HashLoss、zero-margin、intra-consistency、inter-margin、prebinary-margin 和 decorrelation。

## 4. 旧方法和当前 BQ-CT-guided 方向的区别

旧方向大体上是 loss-driven 或 EER-driven。它先设计 loss，再看总损失、selection_score、near_zero、raw EER 或少量 CTM EER 有没有改善。当前方向则是 BQ-CT-guided：先定义 near-zero、selected-bit quality、weighted Hamming gap、unknown/revocation/bit flip guardrails，再判断方法是否真的改善二值化质量。

换句话说，旧方向更像“先训练，再从少数代理指标里挑一个看起来不错的点”；当前方向更像“先定义 deploy-quality 应该长什么样，再看训练出的点有没有通过多维门禁”。当前 BQ-CT 基线里，raw baseline 的 gate EER 锚点是 `0.078161`，当前 best CTM 的 stolen-key EER 锚点是 `0.072893`。而扩展 BQ-CT 里，`PostLow` 被明确归类为 `low_eer_but_unstable`，`FreezeBN` 是 `ctm_favorable_safe_frontier`，`Rank+Imp` 是 `overlap_favorable_safe_frontier`。这说明今天我们已经不再用单一 EER 决定方法价值，而是用角色、guardrail 和 deploy 可行性共同判断。

## 5. 为什么之前不能直接说明 margin-aware 无效

不能直接把旧结果理解为“margin-aware binarization 无效”，原因有两个层面。

第一，旧方向里其实已经出现了真正作用在 `z_prebinary` 上的 `prebinary_margin_loss`，所以历史上并不是完全没做过相关尝试。第二，更关键的是旧实验没有同时记录或统一判断以下指标：

- unknown-key EER
- fixed unknown FAR
- revocation
- overlap
- bit flip
- near-zero
- selected-bit quality gap
- weighted Hamming gap
- safe/deploy feasible

如果这些指标没有被同时纳入，那么旧结果最多只能说明“在当时那套 loss/selection_score/局部 EER 评价下收益不稳定”，并不能说明 margin-aware binarization 本身无效。尤其是 `stage_margin_decorr_search` 的最好点，本质上是按 `selection_score + near_zero_ratio` 在找“不过软也不过硬”的折中，而不是按完整 BQ-CT 在找 deploy-quality candidate。

## 6. 哪些组件可复用

以下组件可以按不同优先级复用：

| Component | Decision | Priority | Required modification |
| --- | --- | --- | --- |
| prebinary_margin_loss | reuse_with_modification | high | Add BQ-CT checkpoint evaluation, selected-bit margin proxy, and protected-template comparison against raw baseline/best CTM/PostLow/FreezeBN/Rank+Imp. |
| zero_margin_penalty | partial_reuse_only | medium | Do not treat tanh-space zero penalty as equivalent to true prebinary sign-margin optimization. |
| stage_wise_beta_schedule | reuse_with_modification | high | Checkpoint selection must be BQ-CT-gated rather than only selection_score or near_zero. |
| inter_margin_search_framework | reuse_with_modification | medium | Replace old loss-only ranking with BQ-CT checkpoint ranking and guardrail filtering. |
| result_summary_and_parameter_scan_framework | reuse_with_modification | medium | All outputs must go to a new directory and include BQ-CT metrics such as bit_flip, selected-bit quality and security guardrails. |
| old_evaluation_scripts | rewrite_before_reuse | low | Add unknown-key, fixed FAR, revocation, overlap, bit_flip, selected-bit quality gap and weighted Hamming diagnostics. |
| checkpoint_format_and_history_metadata | reuse_metadata_only | medium | Keep checkpoints in a new directory and add BQ-CT checkpoint summaries alongside them. |
| decorrelation_loss | conditional_reuse | medium | Treat it as ablation-worthy, not as a mandatory component of the new margin-aware retrain. |
| pair_or_teacher_or_hard_negative_losses | do_not_reuse | do_not_reuse | If needed later, redesign them from scratch under BQ-CT supervision instead of retrofitting imagined old code. |

总体判断是：

- `high`：`prebinary_margin_loss`、`stage_wise_beta_schedule`
- `medium`：`zero_margin_penalty`、`inter_margin_search_framework`、`result_summary_and_parameter_scan_framework`、`checkpoint_format_and_history_metadata`、`decorrelation_loss`
- `low`：旧 evaluation scripts
- `do_not_reuse`：旧树里没有清晰实现的 teacher / hard-negative / pair-loss

## 7. 下一步建议

下一阶段更合理的动作不是直接在旧目录上盲目大训，而是新开一条：

`BQCT-Guided-Margin-Retrain-v1`

建议要求如下：

- 从 aligned checkpoint 或 raw baseline 出发，而不是直接覆盖旧 annealing 权重。
- 训练与评估全部写入新目录，不改旧 `annealing/results/checkpoints`。
- 保留 `prebinary_margin_loss` 作为核心候选组件。
- 可以把 `stage-wise beta schedule` 作为硬化日程继续保留。
- 增加 selected-bit margin 或 selected-bit quality proxy，而不是只看全局 near-zero。
- 每个 checkpoint 都必须做 BQ-CT gate 评价，至少覆盖 near-zero、unknown-key、revocation、bit_flip、selected-bit quality、weighted Hamming gap。
- 对比对象必须固定包含 raw baseline、best CTM、PostLow、FreezeBN、Rank+Imp。

这里还要特别说明：旧 annealing 线里，像 `stage_margin_decorr_v1/v2` 这样的实验，raw EER 和 CTM EER 都明显落后于当前主线；而 `PostLow` 在当前 BQ-CT 框架里虽然 protected EER 更低，但因为 unknown risk 和结构漂移被判成反例。因此，新 margin-aware 重训既不能简单回到旧 loss-only 逻辑，也不能只追单一 CTM EER，而必须从一开始就被 BQ-CT 约束。

## 8. 结论

旧 annealing 尝试不应该被简单视为废弃历史。更准确的说法是：它已经把若干与今天目标相关的部件试过了一遍，但当时缺少 BQ-CT 这套多维评价框架，所以结论停留在“效果不稳定/不够强”的层面。下一步最有价值的不是否定这条线，而是把旧 annealing 里真正有用的部分，升级成 BQ-CT-guided 的二值化优化实验。
