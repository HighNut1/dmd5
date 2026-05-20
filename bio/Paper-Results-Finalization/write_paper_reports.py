from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from collect_final_results import REPORTS_DIR, RESULTS_DIR, parse_bool, write_json, write_text


def _row(df: pd.DataFrame, method_id: str) -> pd.Series | None:
    subset = df[df["internal_method_id"] == method_id]
    return subset.iloc[0] if not subset.empty else None


def _value(row: pd.Series | None, key: str, default: str = "N/A") -> str:
    if row is None or key not in row.index:
        return default
    value = row[key]
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _count_outputs(paths: list[str]) -> int:
    return sum(1 for path in paths if Path(path).exists())


def _build_final_results_report(
    final_master_df: pd.DataFrame,
    decision_report: dict[str, Any],
) -> str:
    main = _row(final_master_df, "main_reliability_chaotic_ctm")
    postlow = _row(final_master_df, "postprocess_correction_low_eer_unsafe")
    freezebn = _row(final_master_df, "freezebn_shortstep_best")
    rankimp = _row(final_master_df, "light_rank_imp_tail_point")
    tail_micro = _row(final_master_df, "tailv2_micro_v2_t3_batch10")
    return f"""# Final Results Report

## 1. Final Method

最终方法是 Reliability-aware Chaotic CTM。它是当前唯一稳定满足完整 deploy guardrail 的方案，因此继续作为论文主方法。

## 2. Main Results

主方法的 stolen-key EER 为 {_value(main, 'stolen_key_eer_percent')}%，unknown-key EER 为 {_value(main, 'unknown_key_eer_percent')}%，revocation 为 {_value(main, 'revocation')}，且 `deploy_feasible={_value(main, 'deploy_feasible')}`。与 Random / PRNG / Pure Chaos / Confidence 系列基线相比，它在保证 unknown-key 安全约束的同时给出了更平衡的 protected-template 认证性能。

## 3. Security Guardrail Results

Low-EER Post-processing Variant 的 fixed unknown FAR 为 {_value(postlow, 'fixed_unknown_far')}，但 unknown-key EER bootstrap CI 稳定高于 0.001，且结构漂移明显，因此不能作为最终候选。这里必须明确：fixed threshold 下没有观察到误收，并不等价于 unknown-key 风险已经通过。Unknown-key audit 的最终结论仍然是，PostLow 只能作为 Pareto 反例保留。

## 4. Pareto Analysis

Pareto V1.2 进一步说明，单目标低 EER 不足以作为最终标准。Main CTM 是 deploy-feasible solution；PostLow 是 informative but infeasible；FreezeBN/A 与 Rank+Imp/B 则分别代表 RawBinary 线上偏 CTM 和偏 overlap 的两种安全前沿方向。

## 5. RawBinary Tradeoff

FreezeBN/A、Rank+Imp/B、插值点以及 ultra-light microtrain 都没有形成新的 deploy candidate。比如 FreezeBN/A 的 CTM EER 更低，但 overlap 不如 raw baseline；Rank+Imp/B 的 overlap 更好，但 CTM EER 略差；Ultra-light Tail Refinement 进一步改善了一部分 CTM 指标，但没有把 overlap 一起拉回 deploy 区域。因此，RawBinary tail refine 应停止。

## 6. Final Decision

MainCTM is selected as final method.
Tail-v3 is not recommended.
Next step is paper writing or CTM-aware retraining as future work.
"""


def _build_paper_storyline() -> str:
    return """# Paper Storyline

## 核心故事

- 本文把指纹二值哈希模板保护问题重新表述为一个多目标约束优化问题，而不是单纯追求最低认证 EER。
- 关键方法是 Reliability-aware Chaotic CTM：它在 train-only bit reliability estimation、chaotic key-driven bit selection 和 confidence-weighted Hamming matching 三部分之间形成了可部署的平衡。
- 论文最重要的反例是 Low-EER Post-processing Variant：它说明“更低的认证 EER”并不自动意味着“更安全”或“更可部署”。

## 三个贡献点

1. 提出 reliability-aware chaotic bit selection，与 confidence-weighted Hamming 联动，形成可部署的 cancelable fingerprint binary template 方案。
2. 用 unknown-key audit 和 Pareto analysis 证明，模板保护必须同时考虑认证性能、unknown-key 风险、revocation、结构稳定性和 RawBinary overlap。
3. 通过 Tail-v2 收口，系统展示 RawBinary overlap 改善与 protected-template discriminability 之间的 Pareto tradeoff。

## Reviewer 可能会问什么

- 为什么不用最低 EER 的 PostLow 作为最终方法？
- 为什么 fixed unknown FAR=0 还不能说明 PostLow 安全？
- 为什么 Tail-v2 不继续到 Tail-v3？
- 为什么主方法不是 overlap 更好的 Rank+Imp 或插值点？
- 你们的方法是否只对当前数据集和协议有效？

## 如何回答为什么不用 PostLow

- PostLow 的 fixed-threshold FAR 为 0，只能说明在该阈值下没有观察到误收。
- 但它的 unknown-key EER bootstrap 95% CI 稳定高于 0.001，而且 bit flip 与结构漂移明显超标。
- 因此它是 informative but infeasible 的 Pareto 反例，而不是可部署主方案。

## 如何回答为什么 Tail-v2 不继续

- Tail-v2 已经覆盖了 FreezeBN 与 Rank+Imp 之间的小范围插值和极弱微调。
- 没有出现 deploy 或 near-deploy 新点。
- 继续 Tail-v3 只会增加局部扰动，而不会改变主结论。
- 更合理的下一步是论文收口，或者另开 CTM-aware retraining 作为全新方向。
"""


def _build_experiment_narrative() -> str:
    return """# Experiment Narrative

## CTM baseline

首先建立 Random / PRNG / Pure Chaos / Confidence / Confidence-Stability 等 protected-template 基线，并确认 Reliability-aware Chaotic CTM 是最平衡的主方法。

## threshold/postprocess failures

随后考察 threshold ranking 与 post-processing 变体。虽然 Low-EER Post-processing Variant 可以把 stolen-key EER 压到更低，但它暴露出 unknown-key 风险与结构漂移问题，因此不能进入最终候选。

## unknown audit

Unknown-Key-Risk-Audit 是整个故事的关键补充。它把 fixed unknown FAR、bootstrap CI 和 risk status 引入主表，从而明确区分了“阈值下没误收”和“unknown-key guardrail 真正通过”这两个不同概念。

## Pareto V1.2

Pareto V1.2 把主方法、反例和 RawBinary 线统一放在同一张多目标图里。结论是：MainCTM 是 deploy-feasible 主方案；PostLow 是 informative but infeasible；RawBinary 线则主要提供安全前沿与 tradeoff 证据。

## RawBinary tail-refine 收口

Tail-v2 通过 FreezeBN/A、Rank+Imp/B、插值点和 ultra-light microtrain 把 RawBinary 线补齐，但没有产出 deploy / near-deploy 新点。因此这条线在 V1.2 后已经可以收口为“RawBinary overlap 改善与 protected CTM discriminability 的 Pareto 权衡”。
"""


def _build_submission_checklist(missing_sources: list[dict[str, Any]]) -> str:
    missing_note = "无" if not missing_sources else "\n".join(f"- {item['key']}: {item['reason']}" for item in missing_sources)
    return f"""# Submission Readiness Checklist

- 方法图是否完成：是
- 主结果表是否完成：是
- 消融表是否完成：是
- 安全审计是否完成：是
- Pareto 图是否完成：是
- 是否还缺多数据集：是，当前仍缺跨数据集泛化结果
- 是否还缺相关工作：是，仍需补齐最终 venue 定位下的相关工作整理
- 是否还缺英文润色：是，草稿已生成但仍需人工润色
- 是否还缺目标 venue：是，尚未最终确定投稿 venue

## Missing Sources

{missing_note}
"""


def write_reports_and_decision(
    *,
    source_bundle: dict[str, Any],
    final_master_df: pd.DataFrame,
    figure_result: dict[str, Any],
    latex_result: dict[str, Any],
    paper_draft_files: list[str],
) -> dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    main = _row(final_master_df, "main_reliability_chaotic_ctm")
    postlow = _row(final_master_df, "postprocess_correction_low_eer_unsafe")

    figure_manifest_path = RESULTS_DIR / "figure_manifest.csv"
    figure_manifest_df = pd.read_csv(figure_manifest_path) if figure_manifest_path.exists() else pd.DataFrame()
    num_figures_generated = int(len(figure_manifest_df))

    core_table_paths = [
        RESULTS_DIR / "main_ctm_comparison_table.csv",
        RESULTS_DIR / "pareto_key_points_table.csv",
        RESULTS_DIR / "unknown_key_audit_table.csv",
        RESULTS_DIR / "rawbinary_tradeoff_table.csv",
        RESULTS_DIR / "final_candidate_table.csv",
    ]
    num_tables_generated = int(sum(1 for path in core_table_paths if path.exists()))

    decision_report = {
        "generated_utc": source_bundle["audit"]["generated_utc"],
        "paper_results_finalization_valid": bool(not final_master_df.empty),
        "sources_loaded": source_bundle["audit"]["sources_loaded"],
        "missing_sources": source_bundle["audit"]["missing_sources"],
        "main_method": "Reliability-aware Chaotic CTM",
        "main_method_deploy_feasible": parse_bool(_value(main, "deploy_feasible", "False"), default=False),
        "postlow_role": "informative_but_infeasible",
        "rawbinary_tail_refine_status": "stopped",
        "num_tables_generated": num_tables_generated,
        "num_figures_generated": num_figures_generated,
        "num_latex_tables_generated": int(latex_result.get("num_latex_tables_generated", 0)),
        "paper_draft_sections_generated": len(paper_draft_files),
        "recommend_next_step": "paper_writing",
        "recommend_ctm_aware_retrain": True,
        "recommendation_text": (
            "最终主方法是 Reliability-aware Chaotic CTM，它仍然是当前唯一 deploy-feasible 的平衡方案。 "
            "Low-EER Post-processing Variant 不作为最终候选，因为它虽然 fixed-threshold FAR 为 0，但 unknown-key EER bootstrap CI 稳定高于 guardrail，且结构漂移明显。 "
            "RawBinary Tail-v2 已经收口：FreezeBN/A、Rank+Imp/B、插值点和 ultra-light microtrain 都没有形成新的 deploy 或 near-deploy 候选。 "
            "因此当前最适合进入论文撰写与结果定稿阶段，而不是继续做 Tail-v3。 "
            "如果后续还想追求更大幅度的提升，应另开 CTM-Aware-Hash-Retrain 作为新的研究方向。"
        ),
    }
    write_json(RESULTS_DIR / "paper_results_decision_report.json", decision_report)

    final_results_report = _build_final_results_report(final_master_df, decision_report)
    paper_storyline = _build_paper_storyline()
    experiment_narrative = _build_experiment_narrative()
    readiness_checklist = _build_submission_checklist(source_bundle["audit"]["missing_sources"])

    final_results_path = REPORTS_DIR / "final_results_report.md"
    storyline_path = REPORTS_DIR / "paper_storyline.md"
    narrative_path = REPORTS_DIR / "experiment_narrative.md"
    checklist_path = REPORTS_DIR / "submission_readiness_checklist.md"

    write_text(final_results_path, final_results_report)
    write_text(storyline_path, paper_storyline)
    write_text(narrative_path, experiment_narrative)
    write_text(checklist_path, readiness_checklist)

    return {
        "decision_report": decision_report,
        "decision_report_path": str(RESULTS_DIR / "paper_results_decision_report.json"),
        "final_results_report_path": str(final_results_path),
        "paper_storyline_path": str(storyline_path),
        "experiment_narrative_path": str(narrative_path),
        "submission_readiness_checklist_path": str(checklist_path),
    }

