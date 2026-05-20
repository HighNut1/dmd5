from __future__ import annotations

from pathlib import Path
from typing import Any

from paper_writing_common import OUTPUT_ROOT


def build_ppt_outline(output_root: Path = OUTPUT_ROOT) -> dict[str, Any]:
    ppt_outline = """
# PPT Outline

## Slide 1: Title

- 标题：面向指纹认证的可靠性感知混沌可取消二值模板保护方法
- 副标题：Paper-Writing-Prep 阶段汇报
- 说明当前范围仅基于 frozen Paper-Results 与 Final-D4-Freeze
- 强调本阶段不做新实验、不改旧结果
- 建议配图 / 表：无，使用标题页即可
- 演讲口径：先说明这是写作准备阶段，结论全部来自既有冻结结果。

## Slide 2: Background and Motivation

- 模板保护要同时兼顾认证性能、安全性与可撤销性
- 本项目已从原始多模态思路收敛到指纹单模态场景
- 当前重点是二值模板、CTM、stolen-key、unknown-key、revocation
- 目标是在不牺牲安全 guardrail 的条件下降低 stolen-key EER
- 建议配图 / 表：可引用 `table_main_results.tex` 或 Figure 1 的局部
- 演讲口径：先把问题框定成“保护后还能否保持认证性能”的核心矛盾。

## Slide 3: Baseline Problem

- full1024 hard-binary EER 固定为 7.82%
- 早期 protected CTM 的 stolen-key EER 多在 7.9% 到 8% 以上
- 单纯 random / PRNG / pure chaos 只能带来有限下降
- 需要更稳定且可解释的 train-only 方案
- 建议配图 / 表：`method_evolution.csv`
- 演讲口径：说明现有问题不是完全无效，而是提升幅度不够且不够稳定。

## Slide 4: KC-NCT Retest and Decision

- KC-NCT 在当前复测中认证性能明显下降
- 虽然 revocation 指标较高，但 stolen-key EER 明显变差
- 因此 KC-NCT 不保留为当前 main scheme
- 当前主线回到 hard-binary CTM 的可部署路线
- 建议配图 / 表：`kcnct_retest_ablation.csv`
- 演讲口径：强调这是基于复测后的保守决策，不是否认其所有研究价值。

## Slide 5: Proposed Method Overview

- raw embedding -> hard sign binary
- train-only bit reliability -> stable_fixed_rank
- Chebyshev chaotic CTM selection
- confidence-weighted Hamming matching
- Final D4 是冻结的最终主方案
- 建议配图 / 表：方法流程图，可结合 Figure 2
- 演讲口径：用一页把系统流程讲清楚，避免听众只记住“调参变好”。

## Slide 6: Train-only Reliability and Chaos CTM Selection

- reliability 由 confidence_mean 与 genuine_stability 融合
- 公式：0.3 * rank(confidence) + 0.7 * rank(stability)
- stable_fixed_rank 用于消除 hidden bit-index bias
- chaos 提供 key-dependent selected-bit pattern，但不是唯一收益来源
- 建议配图 / 表：`reliability_ablation.csv`、`rankfusion_fix_ablation.csv`
- 演讲口径：突出“train-only”和“去偏置”是可信度来源。

## Slide 7: Main Results

- Final D4 large_100 stolen-key EER = 7.29%
- unknown-key EER = 0.00%
- revocation = 0.409
- 相比 Random CTM 相对下降约 8.14%
- 相比 R7 绝对下降约 0.11 个百分点
- 建议配图 / 表：Figure 1 和 `main_results.csv`
- 演讲口径：只强调稳定阶段性提升，不夸大成根本突破。

## Slide 8: Ablation: Chaos and Reliability

- pure chaos 相比 random / PRNG 有小幅收益
- train-only reliability 带来更主要的下降
- confidence + genuine stability 优于单独 confidence
- Final D4 是在该方向上的 refine 结果
- 建议配图 / 表：Figure 2、`chaos_selector_ablation.csv`、`reliability_ablation.csv`
- 演讲口径：把收益拆解清楚，避免误解为“主要靠 chaos”。

## Slide 9: Ablation: RankFusion-Fix

- 旧 constant-current 的强结果来自 hidden index bias
- stable_fixed_rank 修复后 constant 回到接近 A-best
- Final D4 不使用 bit-index tie-break
- 当前结果可信度高于旧版 current rank_fusion
- 建议配图 / 表：Figure 6、`rankfusion_fix_ablation.csv`
- 演讲口径：这一页重点讲“为什么我们相信现在的结果更可靠”。

## Slide 10: Binarization-Ablation

- full matching 下 continuous / soft-binary 更强
- protected CTM 下 D4 hard-binary CTM 最好
- 因此当前论文主方案仍保留 hard-binary CTM
- continuous / soft-binary 适合成为下一步优化方向
- 建议配图 / 表：Figure 5、`binarization_ablation.csv`
- 演讲口径：说明“full matching 最优”不等于“protected-template 主方案最优”。

## Slide 11: Final Conclusions

- Final D4 是当前唯一 frozen final scheme
- 不使用 test-global reliability
- 不使用 hidden bit-index tie-break
- 不把 KC-NCT、continuous、soft-binary 改写成 final
- 当前结论已经可以支撑老师汇报与论文初稿
- 建议配图 / 表：Figure 3 或 `security_metrics.csv`
- 演讲口径：把所有“保留 / 不保留”的决策一次收束清楚。

## Slide 12: Next Work

- RawBinary-TailImprove
- SoftBinary-TailImprove
- 优化 genuine bit flip 与 impostor separation
- 观察更强 raw binary 接入 Final D4 后 stolen-key 是否继续下降
- 建议配图 / 表：无，列路线图即可
- 演讲口径：下一步是优化原始表征，不是推翻当前 frozen final。
"""

    path = output_root / "ppt_outline.md"
    path.write_text(ppt_outline.strip() + "\n", encoding="utf-8")
    return {"ppt_outline_path": str(path)}


if __name__ == "__main__":
    print(build_ppt_outline()["ppt_outline_path"])
