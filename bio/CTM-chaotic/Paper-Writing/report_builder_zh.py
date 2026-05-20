from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from paper_writing_common import (
    CORE_INPUT_FILES,
    FINAL_D4_REFERENCE,
    OUTPUT_ROOT,
    PAPER_RESULTS_ROOT,
    FINAL_D4_ROOT,
    decimal_string,
    percent_string_from_decimal,
    read_json,
    relative_improvement,
    safe_float,
    write_json,
)


def _write_text(path: Path, text: str) -> None:
    path.write_text(text.strip() + "\n", encoding="utf-8")


def _row(df: pd.DataFrame, column: str, value: str) -> pd.Series:
    matches = df[df[column].astype(str).str.strip() == value]
    if matches.empty:
        raise KeyError(f"{value!r} not found in {column!r}.")
    return matches.iloc[0]


def _pct(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}%"


def _pp_drop(old_value: float, new_value: float, digits: int = 2) -> str:
    return f"{(old_value - new_value) * 100:.{digits}f}"


def build_reports(
    output_root: Path = OUTPUT_ROOT,
    paper_results_root: Path = PAPER_RESULTS_ROOT,
    final_d4_root: Path = FINAL_D4_ROOT,
    consistency_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    final_d4_results = read_json(CORE_INPUT_FILES["final_d4_results_json"])
    final_d4_config = read_json(CORE_INPUT_FILES["final_d4_config_json"])

    main_results = pd.read_csv(CORE_INPUT_FILES["main_results_csv"])
    method_evolution = pd.read_csv(CORE_INPUT_FILES["method_evolution_csv"])
    security_metrics = pd.read_csv(CORE_INPUT_FILES["security_metrics_csv"])
    prefix_results = pd.read_csv(CORE_INPUT_FILES["stability_prefix_results_csv"])
    kcnct_retest = pd.read_csv(CORE_INPUT_FILES["kcnct_retest_ablation_csv"])
    chaos_selector = pd.read_csv(CORE_INPUT_FILES["chaos_selector_ablation_csv"])
    reliability_ablation = pd.read_csv(CORE_INPUT_FILES["reliability_ablation_csv"])
    rankfusion_fix = pd.read_csv(CORE_INPUT_FILES["rankfusion_fix_ablation_csv"])
    binarization_ablation = pd.read_csv(CORE_INPUT_FILES["binarization_ablation_csv"])

    final_eer = FINAL_D4_REFERENCE["metrics"]["large_100_stolen_key_eer"]
    full1024_eer = FINAL_D4_REFERENCE["metrics"]["full1024_eer"]
    unknown_eer = FINAL_D4_REFERENCE["metrics"]["unknown_key_eer"]
    revocation = FINAL_D4_REFERENCE["metrics"]["revocation_unlinkability"]
    prefix_mean = FINAL_D4_REFERENCE["metrics"]["prefix_mean_large100"]

    method_random = _row(method_evolution, "method_name", "Random CTM")
    method_prng = _row(method_evolution, "method_name", "PRNG CTM")
    method_a_best = _row(method_evolution, "method_name", "A-best pure chaos")
    method_train = _row(method_evolution, "method_name", "Train confidence_mean")
    method_r7 = _row(method_evolution, "method_name", "R7 original")
    method_final = _row(method_evolution, "method_name", "Final D4")

    final_main = _row(main_results, "method_id", "final_d4_hard_binary_ctm")
    kcnct_main = _row(main_results, "method_id", "kcnct_ctm")
    hard_binary_full = _row(main_results, "method_id", "full_hard_binary")
    d4_continuous = _row(main_results, "method_id", "d4_continuous_ctm")

    prefix_final = prefix_results[prefix_results["method_name"].astype(str).str.strip() == "Final D4"]
    prefix_stability = _row(prefix_final, "seed_prefix", "stability")
    prefix_alt1 = _row(prefix_final, "seed_prefix", "stability_alt1")
    prefix_alt2 = _row(prefix_final, "seed_prefix", "stability_alt2")
    prefix_alt3 = _row(prefix_final, "seed_prefix", "stability_alt3")

    final_vs_random_rel = relative_improvement(
        safe_float(method_random["stolen_key_EER"]),
        safe_float(method_final["stolen_key_EER"]),
    )
    final_vs_a_best_rel = relative_improvement(
        safe_float(method_a_best["stolen_key_EER"]),
        safe_float(method_final["stolen_key_EER"]),
    )
    final_vs_train_pp = _pp_drop(
        safe_float(method_train["stolen_key_EER"]),
        safe_float(method_final["stolen_key_EER"]),
    )
    final_vs_r7_pp = _pp_drop(
        safe_float(method_r7["stolen_key_EER"]),
        safe_float(method_final["stolen_key_EER"]),
    )

    consistency_warning_note = ""
    if consistency_summary and consistency_summary.get("warnings"):
        consistency_warning_note = (
            "\n补充说明：历史汇总表中随机基线与 PRNG 基线存在轻微来源口径差异，"
            "本阶段仅在一致性检查报告中保留 warning，不对旧结果文件做任何回写。\n"
        )

    draft_report_zh = f"""
# 基于训练集位可靠性与混沌选位的指纹可取消二值模板保护方法阶段性报告

## 1. 研究背景与目标

原始复现任务来自多模态生物识别模板保护思路，但当前阶段已收敛到指纹单模态认证场景。围绕该问题，本文重点关注二值模板表示、混沌模板映射（chaotic template mapping, CTM）、stolen-key 攻击、unknown-key 攻击以及 revocation unlinkability 等指标之间的平衡关系。当前目标不是重训 backbone，也不是重新搜索参数，而是在不破坏安全指标约束的前提下，尽可能稳定地降低 protected-template 场景下的 stolen-key EER。

## 2. 基线与问题

现有 hard-binary 全长模板在 full1024 条件下的 EER 为 {_pct(full1024_eer)}。在早期 protected CTM 方案中，stolen-key EER 长期停留在约 7.9% 至 8% 以上，说明仅依靠简单选位或随机映射难以带来稳定收益。KC-NCT 重测进一步表明，尽管其在 unlinkability 相关指标上可能更高，但认证性能明显受损，因此需要寻找一种更稳定、可解释、且可以在 train-only 约束下使用的模板保护优化方式。

## 3. 最终方法概述

最终主方案固定为 Final D4，其处理流程为：

`raw embedding -> hard sign binary -> train-only bit reliability -> stable_fixed_rank -> Chebyshev chaotic CTM selection -> confidence-weighted Hamming`

其中核心位可靠性打分为：

```text
score_i = 0.3 * rank(confidence_mean_i)
        + 0.7 * rank(genuine_stability_i)
```

其中，`confidence_mean` 反映第 `i` 个 bit 在训练集上的幅值置信度；`genuine_stability` 反映该 bit 在同类样本内部是否稳定。随后，Chebyshev chaos 在密钥条件下生成 selected-bit pattern，而 `stable_fixed_rank` 用于在 rank fusion 中消除 hidden index bias，避免旧版 current rank_fusion 借助 bit index 获得非语义性优势。最终匹配阶段采用 confidence-weighted Hamming，使高置信位在被选中后获得更合理的匹配权重。

## 4. 最终主结果

Final D4 在 `large_100` stolen-key 条件下的 EER 为 {_pct(final_eer)}，unknown-key EER 为 {_pct(unknown_eer)}，revocation unlinkability 为 `{revocation:.3f}`。相较 Random CTM，Final D4 的 stolen-key EER 相对下降约 `{final_vs_random_rel * 100:.2f}%`；相较 A-best pure chaos，相对下降约 `{final_vs_a_best_rel * 100:.2f}%`。相较 train confidence_mean 方案，Final D4 的 stolen-key EER 绝对下降约 `{final_vs_train_pp}` 个百分点；相较 R7，绝对下降约 `{final_vs_r7_pp}` 个百分点。由此可见，当前收益主要表现为稳定的阶段性下降，而不是依靠不受控技巧得到的偶然结果。

## 5. 方法演进分析

方法演进可概括为如下顺序：Random CTM 7.93%，PRNG CTM 7.89%，A-best pure chaos 7.81%，Train confidence_mean 7.60%，R7 7.40%，Final D4 7.29%。这一序列说明：纯混沌选位相较随机基线已有小幅收益，但收益仍有限；当引入 train-only reliability 后，认证性能下降更明显；进一步将 confidence 与 genuine stability 融合后，效果优于单独使用 confidence；Deploy-Refine 阶段最终得到 D4，并在四个冻结 prefix 下均保持最优或近似最优表现。

## 6. 消融实验

### 6.1 KC-NCT 重测

KC-NCT 重测表明，该分支虽然可能带来更高的 unlinkability 指标，但 `stolen-key EER = {_pct(safe_float(kcnct_main["stolen_key_EER"]))}`，显著劣于 Final D4，因此不保留为 main scheme。

### 6.2 Chaos Selector 消融

Chaos selector 消融显示，Chebyshev chaotic selector 相比 random / PRNG 有一定收益，说明 key-dependent 混沌选位是有效的；但单纯 chaos 本身并不是主要提升来源，因为 A-best 与 Final D4 之间仍存在稳定差距。

### 6.3 Reliability 消融

Reliability 消融表明，train-only reliability 是主要收益来源，其中 genuine stability 对 stolen-key EER 的持续降低尤为关键。相比仅使用 train confidence_mean，hybrid reliability 在多个 prefix 下都给出更稳定的下降。

### 6.4 RankFusion-Fix 消融

RankFusion-Fix 结果显示，旧版 current rank_fusion 下 constant reliability 的强结果来自 hidden index bias。改为 `stable_fixed_rank` 之后，constant 方案退回到与 A-best 相近的水平，说明该“强结果”并不具有可解释的语义依据。Final D4 因此明确不使用 bit-index tie-break。

### 6.5 Binarization-Ablation

Binarization-Ablation 显示，在 full matching 条件下，continuous 与 soft-binary 模板优于 hard-binary；但在 protected CTM 条件下，D4 hard-binary CTM 反而是当前最优方案，因此最终仍保留 hard-binary CTM 作为主方案。

## 7. 稳定性与安全性

Final D4 在四个 seed prefix 下的 `large_100` stolen-key EER 分别约为 {_pct(safe_float(prefix_stability["large_100"]))}、{_pct(safe_float(prefix_alt1["large_100"]))}、{_pct(safe_float(prefix_alt2["large_100"]))} 和 {_pct(safe_float(prefix_alt3["large_100"]))}，其多前缀均值为 {_pct(prefix_mean)}。同时，unknown-key EER 始终保持在接近 0 的水平，revocation 指标也持续高于 guardrail。这说明 Final D4 的改进并非依赖单一 seed 或单一前缀的偶然结果，而是在冻结评估条件下具有较好的重复稳定性。

## 8. 当前局限

当前改进应被界定为稳定的阶段性提升，而非数量级突破。首先，full1024 hard-binary EER 仍保持在 {_pct(full1024_eer)}，说明底层 raw binary 本身尚未改善。其次，Final D4 的 revocation 虽然通过 guardrail，但并不是所有方案中的最高值。再次，soft-binary 与 continuous 在普通识别场景下更强，说明 hard sign 二值化确实存在一定信息损失。最后，当前 frozen 报表已经足以支持写作准备，但并不意味着 protected-template 主问题已经被彻底解决。{consistency_warning_note}

## 9. 下一步工作

后续建议集中在不改变当前 Final D4 结论的前提下，继续优化原始二值模板本身。例如，可以规划 `RawBinary-TailImprove` 与 `SoftBinary-TailImprove` 两条路线，重点分析 genuine bit flip、impostor separation 以及 tail error 分布，并观察更强的 raw binary 表征接入 Final D4 之后，stolen-key EER 是否能够继续下降。

## 10. 总结

当前工作在不改变 backbone、不重新训练模型、不使用 test-global reliability 的前提下，通过 train-only reliability 与 chaotic CTM selected-bit protection，将 frozen Final D4 的 stolen-key EER 稳定降低到 {_pct(final_eer)}，同时保持 unknown-key 与 revocation 的安全约束。因此，Final D4 可以作为当前论文与汇报阶段的最终主方案继续推进。
"""

    draft_paper_outline = """
# Draft Paper Outline

Title: Reliability-aware Chaotic Cancelable Binary Template Protection for Fingerprint Authentication

中文标题：面向指纹认证的可靠性感知混沌可取消二值模板保护方法

## 1. Introduction

- 说明模板保护在指纹认证中的必要性，以及 stolen-key / unknown-key / revocation 三类指标同时约束下的问题复杂性。
- 引出 hard-binary 表示的部署价值与信息损失之间的矛盾。
- 概述本文目标：在不依赖重训练的条件下，通过 train-only reliability 与 chaos-based CTM 降低 protected-template 场景的 stolen-key EER。

## 2. Related Work

### 2.1 Biometric Template Protection

- 回顾生物模板保护的基本目标，包括可撤销性、不可逆性与认证准确率之间的平衡。
- 说明现有方法常在安全指标与识别性能之间存在折衷。

### 2.2 Cancelable Templates

- 介绍 cancelable biometrics 的 key-dependent transformation 思路。
- 讨论 key 泄露假设下 stolen-key 场景对模板保护方法提出的更高要求。

### 2.3 Deep Hashing and Binary Biometric Representation

- 总结深度二值化表征在生物识别中的应用。
- 说明 hard binary、soft binary 与 continuous representation 在匹配性能和可部署性上的差异。

### 2.4 Chaos-based Security Mechanisms

- 回顾基于 chaos 的随机化、映射与 key-dependent protection 机制。
- 指出纯 chaos 机制的收益通常有限，需要与可解释的 reliability prior 结合。

## 3. Baseline and Problem Formulation

- 定义 full1024 hard-binary baseline 与 protected CTM baseline。
- 给出 stolen-key、unknown-key 与 revocation 指标的任务设定。
- 指出早期随机 / PRNG / pure chaos 方案在 7.9% 左右徘徊的问题。

## 4. Proposed Method

### 4.1 Hard-binary Fingerprint Template

- 说明 raw embedding 经 `hard_sign` 得到长度为 1024 的二值模板。
- 解释为何最终方案仍保留 hard-binary 作为 protected-template 主模板。

### 4.2 Train-only Bit Reliability

- 定义 `confidence_mean` 与 `genuine_stability` 的训练集估计方式。
- 强调 reliability 仅来自训练集，不使用 test-global 信息。

### 4.3 Stable Rank Fusion

- 给出 `0.3 * rank(confidence) + 0.7 * rank(stability)` 的融合规则。
- 说明 `stable_fixed_rank` 如何避免 hidden index bias。

### 4.4 Chebyshev Chaotic CTM Selection

- 描述 Chebyshev chaos 如何生成 key-dependent selected-bit pattern。
- 说明 `order=6`、`burn_in=100`、`G=768` 与 `eta=0.04` 对当前最终方案的固定角色。

### 4.5 Confidence-weighted Hamming Matching

- 解释如何在 selected bits 上执行 confidence-weighted Hamming。
- 说明权重设计与 deployability 之间的关系。

## 5. Experiments

### 5.1 Dataset and Protocol

- 说明当前实验建立在既有冻结 embedding 与 frozen Paper-Results 基础上。
- 强调本写作准备阶段不重跑实验、不重算 EER。

### 5.2 Evaluation Metrics

- 定义 stolen-key EER、unknown-key EER、revocation unlinkability 与 prefix stability。
- 说明 large_30 / large_50 / large_100 的不同窗口含义，避免口径混用。

### 5.3 Main Results

- 展示 Final D4 与随机、PRNG、A-best、Train confidence_mean、R7 的主结果比较。
- 突出 Final D4 在保持 guardrail 的同时取得最低 stolen-key EER。

### 5.4 Ablation Studies

- 分析 KC-NCT、chaos selector、reliability、RankFusion-Fix 等消融。
- 说明为什么最终不保留 KC-NCT、test-global reliability 与 bit-index tie-break。

### 5.5 Binarization Analysis

- 比较 full matching 与 protected CTM 两种场景下的 continuous / soft / hard binary 表现。
- 解释为何 hard-binary CTM 在当前 protected-template 目标下仍是最佳主方案。

## 6. Discussion

- 讨论当前提升的性质是稳定阶段性改进，而非底层表示的根本跃迁。
- 解释 revocation、deployability 与 raw binary information loss 之间的剩余矛盾。
- 总结为什么下一步应优先优化 raw binary tail behavior。

## 7. Conclusion

- 总结本文提出的 train-only reliability-aware chaotic CTM 方案。
- 重申 Final D4 作为当前 frozen final candidate 的结论，以及对后续 RawBinary / SoftBinary TailImprove 的衔接价值。
"""

    method_description = f"""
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
- `revocation unlinkability` 用于衡量不同 key 下模板之间的可分离程度；Final D4 固定为 `{revocation:.15f}`，表格中可四舍五入显示为 `0.409`。

这三个指标共同决定一个 protected-template 方案是否可作为主方案推进，而不是单看单一认证性能。

## 9. 与 KC-NCT 的区别

KC-NCT 路线在本项目中属于历史分支。其问题在于虽然某些 revocation / unlinkability 指标较高，但 `stolen-key EER` 明显升高，认证性能代价过大。Final D4 则完全不依赖 KC-NCT、不引入额外可训练块，也不重定义模板结构，而是在既有 hard-binary embedding 上进行 train-only reliability 与 chaotic selected-bit protection。

## 10. 与 continuous / soft-binary 的区别

continuous 与 soft-binary 在 full matching 场景下通常优于 hard-binary，这说明 hard sign 会造成信息损失。但在当前 protected CTM 场景中，Final D4 hard-binary CTM 取得了最低的 stolen-key EER，并同时满足 unknown-key 与 revocation guardrail。因此，continuous / soft-binary 目前被保留为分析与后续改进方向，而不是当前最终主方案。
"""

    experiment_results_analysis = f"""
# Experiment Results Analysis

## 1. `main_results.csv`

- 这个表回答什么问题：在所有基线、主方案和关键消融中，哪一种方法最适合作为当前 paper/report 的最终 protected-template 方案。
- 关键观察：Final D4 的 stolen-key EER 为 {_pct(final_eer)}，低于 Random CTM、A-best、Train confidence_mean 和 R7，同时 unknown-key EER 保持 {_pct(unknown_eer)}，revocation 为 `{revocation:.3f}`。
- 对最终方法的支持：该表直接支持“Final D4 是当前 final”的结论，因为它在 deployable protected-template 路线中给出了最低主指标。
- Caveat：该表同时包含 full matching 与 protected CTM 行，阅读时不能把 full1024 行直接当作 protected-template 结果解释。

## 2. `method_evolution.csv`

- 这个表回答什么问题：方法从随机选位到最终 D4 的收益是如何逐步积累起来的。
- 关键观察：Random CTM 到 pure chaos 的提升较小，Train confidence_mean 的下降更明显，R7 再进一步降低，而 Final D4 最终达到 {_pct(final_eer)}。
- 对最终方法的支持：它说明最终收益并非单一步骤贡献，而是由 train-only reliability、confidence 与 genuine stability 融合、以及后续 D4 refine 共同形成。
- Caveat：随机与 PRNG 行在历史汇总表中与 `main_results.csv` 存在轻微来源差异，因此方法演进应以该表自身口径为准。

## 3. `security_metrics.csv`

- 这个表回答什么问题：各 protected-template 方法在 stolen-key、unknown-key 与 revocation 上是否同时满足 guardrail。
- 关键观察：Final D4 的 unknown-key EER 为 {_pct(unknown_eer)}，revocation 为 `{revocation:.3f}`，两项 guardrail 均通过；D4 soft-binary 虽然 stolen-key 接近，但 unknown-key 失守。
- 对最终方法的支持：它证明 Final D4 不是单纯追求低 stolen-key EER，而是在安全约束下取得的平衡结果。
- Caveat：revocation 不是越高越好就能单独决定主方案，仍需与认证性能和 deployability 联合解读。

## 4. `stability_prefix_results.csv`

- 这个表回答什么问题：Final D4 与其他方案在多前缀、多 seed 冻结条件下是否稳定。
- 关键观察：Final D4 在四个 prefix 下的 `large_100` 分别约为 {_pct(safe_float(prefix_stability["large_100"]))}、{_pct(safe_float(prefix_alt1["large_100"]))}、{_pct(safe_float(prefix_alt2["large_100"]))}、{_pct(safe_float(prefix_alt3["large_100"]))}，波动较小。
- 对最终方法的支持：它支持“不是单一 seed 偶然结果”的判断，是 frozen final candidate 可以写入报告的重要依据。
- Caveat：当前仅覆盖四个冻结 prefix，不能把这一步解释为对所有可能 key 空间的完全穷尽。

## 5. `kcnct_retest_ablation.csv`

- 这个表回答什么问题：KC-NCT 分支是否适合作为主认证方案继续推进。
- 关键观察：最佳 KC-NCT 分支的 stolen-key EER 达到 {_pct(safe_float(kcnct_main["stolen_key_EER"]))}，显著高于 raw identity 和 Final D4。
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
- 关键观察：在 full matching 下，continuous 与 soft-binary 均优于 hard-binary；但在 protected CTM 下，D4 hard-binary CTM 以 {_pct(final_eer)} 保持当前最优，而 D4 continuous / soft-binary 未同时满足最终需求。
- 对最终方法的支持：它解释了为什么当前主方案仍保留 hard-binary CTM，而 continuous / soft-binary 被视为后续改进方向。
- Caveat：该表不能被误解为“hard-binary 全面优于 continuous/soft”；结论仅限于当前 protected-template 主目标与 guardrail 约束下。
"""

    figures_plan = """
# Figures Plan

## Figure 1: Main stolen-key EER comparison

- 输入 CSV：`Paper-Results/plots_data/plot_main_stolen_eer_bar.csv`
- 横纵轴：x 轴为 method，y 轴为 stolen-key EER (%)
- 展示方法：Random CTM、PRNG CTM、A-best pure chaos、Train confidence_mean、R7、Final D4，以及必要的对照和消融行
- 图注建议：Comparison of stolen-key EER across baselines, ablations, and the frozen final method.
- 想表达的结论：Final D4 在当前 protected-template 路线中给出最低主指标。

## Figure 2: Method evolution curve/bar

- 输入 CSV：`Paper-Results/plots_data/plot_method_evolution.csv`
- 横纵轴：x 轴为 stage order，y 轴为 stolen-key EER (%)
- 展示方法：Random CTM、PRNG CTM、A-best pure chaos、Train confidence_mean、R7、Final D4
- 图注建议：Stepwise performance evolution from random CTM to the frozen final D4 method.
- 想表达的结论：收益是逐步叠加形成的，reliability 与 D4 refine 都有贡献。

## Figure 3: Security metrics comparison

- 输入 CSV：`Paper-Results/plots_data/plot_security_metrics.csv`
- 横纵轴：左图或左轴显示 EER (%)，右图或右轴显示 revocation
- 展示方法：Random CTM、A-best、Train confidence_mean、R7、Final D4、KC-NCT、D4 continuous、D4 soft-binary
- 图注建议：Joint comparison of stolen-key EER, unknown-key EER, and revocation across protected-template methods.
- 想表达的结论：Final D4 以较低 stolen-key EER 同时保持 unknown-key 与 revocation guardrail。

## Figure 4: Prefix stability comparison

- 输入 CSV：`Paper-Results/plots_data/plot_prefix_stability.csv`
- 横纵轴：x 轴为 seed prefix，y 轴为 `large_100` stolen-key EER (%)
- 展示方法：Final D4、R7、Train confidence_mean、A-best、Random baseline
- 图注建议：Frozen multi-prefix stability of protected-template methods.
- 想表达的结论：Final D4 的收益不是单一 prefix 偶然现象。

## Figure 5: Binarization ablation

- 输入 CSV：`Paper-Results/plots_data/plot_binarization_ablation.csv`
- 横纵轴：x 轴为 method / template type，y 轴为 EER (%)，辅图可展示 unknown/revocation
- 展示方法：full hard binary、best full continuous、best full soft-binary、D4 hard-binary CTM、D4 continuous CTM、D4 soft-binary CTM
- 图注建议：Binarization comparison under full matching and protected-template CTM settings.
- 想表达的结论：full matching 与 protected CTM 的最优模板类型并不相同，当前 protected-template 仍保留 D4 hard-binary CTM。

## Figure 6: RankFusion-Fix diagnostic

- 输入 CSV：`Paper-Results/plots_data/plot_rankfusion_fix.csv`
- 横纵轴：主图为 method vs stolen-key EER (%)，辅图为 selected low/high ratio
- 展示方法：old constant-current、constant stable_fixed_rank、A-best pure chaos、train-global fixed、Final D4
- 图注建议：Effect of removing hidden bit-index bias from rank fusion.
- 想表达的结论：旧 constant 强结果来自 hidden index bias，修复后 Final D4 的结果更可信。
"""

    readme_paper_writing = f"""
# README Paper Writing

本目录用于 CTM-chaotic 项目的写作准备阶段，只负责整理 frozen 结果、做一致性检查、生成图表草稿与汇报材料，不包含任何新实验。

## 1. 目录定位

- 本目录专用于 `Paper-Writing-Prep`。
- 不训练模型，不重跑实验，不重算 EER，不重新定义 final candidate。
- 所有新增脚本、报告、图和汇总文件都只写入本目录。

## 2. 输入来源

- `Paper-Results`：提供主表、LaTeX、plot data 与 paper 结果汇总。
- `Final-D4-Freeze`：提供冻结后的 Final D4 参数与最终数值口径。
- 本阶段只读这些目录中的 CSV、JSON、MD、TEX，不修改任何旧结果文件。

## 3. 输出内容

- 一致性检查：`results/numeric_consistency_report.csv`、`results/numeric_consistency_report.json`
- Final D4 参考值：`results/final_d4_reference_values.json`
- 中文阶段报告：`draft_report_zh.md`
- 论文结构大纲：`draft_paper_outline.md`
- 方法说明：`method_description.md`
- 实验分析：`experiment_results_analysis.md`
- 图计划与 PPT：`figures_plan.md`、`ppt_outline.md`
- Overleaf 说明：`overleaf_table_notes.md`
- 绘图脚本与输出图：`scripts/plot_paper_figures.py`、`figures_for_paper/`

## 4. 如何运行

- 运行完整写作准备流程：

```bash
python /root/autodl-tmp/cui/bio/CTM-chaotic/Paper-Writing/run_paper_writing_prep.py
```

- 单独重画论文图：

```bash
python /root/autodl-tmp/cui/bio/CTM-chaotic/Paper-Writing/scripts/plot_paper_figures.py
```

## 5. 关键结论

- Final D4 是当前唯一冻结的最终主方案。
- Final D4 的 `large_100` stolen-key EER 为 {_pct(final_eer)}。
- unknown-key EER 为 {_pct(unknown_eer)}。
- revocation 为 `{revocation:.3f}`。
- hard-binary CTM 被保留为当前主方案。
- KC-NCT 不保留为主认证方案。

## 6. 下一步建议

- 推荐后续工作为 `RawBinary-TailImprove` 或 `SoftBinary-TailImprove`。
- 重点优化 raw binary 的 tail error、genuine bit flip 与 impostor separation。
- 在不改变当前 frozen Final D4 结论的前提下，观察更强原始模板接入后 stolen-key EER 是否继续下降。
"""

    key_claims = [
        {
            "claim_id": "final_scheme",
            "claim": "Final D4 是当前 final。",
            "value": "Ours / Final D4",
            "evidence": [
                str(CORE_INPUT_FILES["final_d4_results_json"]),
                str(CORE_INPUT_FILES["main_results_csv"]),
            ],
        },
        {
            "claim_id": "final_stolen_key_eer",
            "claim": "Final D4 stolen-key EER = 7.29%。",
            "value": decimal_string(final_eer, 15),
            "evidence": [
                str(CORE_INPUT_FILES["final_d4_results_json"]),
                str(CORE_INPUT_FILES["method_evolution_csv"]),
            ],
        },
        {
            "claim_id": "final_unknown_key_eer",
            "claim": "unknown-key EER = 0.00%。",
            "value": decimal_string(unknown_eer, 6),
            "evidence": [
                str(CORE_INPUT_FILES["final_d4_results_json"]),
                str(CORE_INPUT_FILES["security_metrics_csv"]),
            ],
        },
        {
            "claim_id": "final_revocation",
            "claim": "revocation = 0.409。",
            "value": decimal_string(revocation, 15),
            "evidence": [
                str(CORE_INPUT_FILES["final_d4_results_json"]),
                str(CORE_INPUT_FILES["security_metrics_csv"]),
            ],
        },
        {
            "claim_id": "hard_binary_kept",
            "claim": "hard-binary CTM kept。",
            "value": "hard_binary_CTM",
            "evidence": [
                str(CORE_INPUT_FILES["binarization_ablation_csv"]),
                str(CORE_INPUT_FILES["table_binarization_ablation_tex"]),
            ],
        },
        {
            "claim_id": "kcnct_not_main",
            "claim": "KC-NCT not kept as main。",
            "value": percent_string_from_decimal(safe_float(kcnct_main["stolen_key_EER"])),
            "evidence": [
                str(CORE_INPUT_FILES["kcnct_retest_ablation_csv"]),
                str(CORE_INPUT_FILES["main_results_csv"]),
            ],
        },
        {
            "claim_id": "next_work",
            "claim": "next work = RawBinary/SoftBinary TailImprove。",
            "value": "RawBinary-TailImprove | SoftBinary-TailImprove",
            "evidence": [
                str(output_root / "draft_report_zh.md"),
            ],
        },
    ]

    write_json(output_root / "results/report_key_claims.json", {"claims": key_claims})

    generated_reports = {
        "draft_report_zh": output_root / "draft_report_zh.md",
        "draft_paper_outline": output_root / "draft_paper_outline.md",
        "method_description": output_root / "method_description.md",
        "experiment_results_analysis": output_root / "experiment_results_analysis.md",
        "figures_plan": output_root / "figures_plan.md",
        "readme_paper_writing": output_root / "README_Paper_Writing.md",
    }

    _write_text(generated_reports["draft_report_zh"], draft_report_zh)
    _write_text(generated_reports["draft_paper_outline"], draft_paper_outline)
    _write_text(generated_reports["method_description"], method_description)
    _write_text(generated_reports["experiment_results_analysis"], experiment_results_analysis)
    _write_text(generated_reports["figures_plan"], figures_plan)
    _write_text(generated_reports["readme_paper_writing"], readme_paper_writing)

    return {
        "generated_reports": {name: str(path) for name, path in generated_reports.items()},
        "key_claims": [item["claim"] for item in key_claims],
        "key_claims_path": str(output_root / "results/report_key_claims.json"),
        "final_d4_summary": {
            "candidate_name": final_d4_results["candidate_name"],
            "short_name": final_d4_results["short_name"],
            "stolen_key_large100": final_eer,
            "unknown_key": unknown_eer,
            "revocation": revocation,
            "full1024_eer": full1024_eer,
            "main_parameters": final_d4_config["selector"],
        },
    }


if __name__ == "__main__":
    result = build_reports()
    print(result["generated_reports"]["draft_report_zh"])
