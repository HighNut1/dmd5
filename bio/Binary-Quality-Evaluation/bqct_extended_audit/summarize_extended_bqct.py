from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_extended_bqct_sources import (
    ROOT,
    build_markdown_table,
    load_context,
    load_config,
    parse_bool,
    parse_float,
    read_csv_rows,
    read_json,
    write_csv_rows,
    write_json,
)


def _fmt(value: Any, digits: int = 6) -> str:
    numeric = parse_float(value)
    if math.isnan(numeric):
        return "N/A"
    return f"{numeric:.{digits}f}"


def _load_generated_tables() -> dict[str, Any]:
    config = load_config()
    master_rows = read_csv_rows(ROOT / "results" / "bqct_extended_master_table.csv")
    guardrail_rows = read_csv_rows(ROOT / "results" / "bqct_guardrail_table.csv")
    role_rows = read_csv_rows(ROOT / "results" / "bqct_role_table.csv")
    dimension_rows = read_csv_rows(ROOT / "results" / "bqct_dimension_matrix.csv")
    missing_methods_path = ROOT / "results" / "missing_methods.json"
    missing_methods = read_json(missing_methods_path) if missing_methods_path.exists() else {"missing_methods": []}
    return {
        "config": config,
        "master_rows": master_rows,
        "guardrail_rows": guardrail_rows,
        "role_rows": role_rows,
        "dimension_rows": dimension_rows,
        "missing_methods": list(missing_methods.get("missing_methods", [])),
    }


def _ranking_metadata() -> dict[str, dict[str, str]]:
    return {
        "reliability_aware_chaotic_ctm": {
            "main_strength": "唯一同时通过 authentication、security、stability 与 deploy guardrail。",
            "main_weakness": "并不是 stolen-key、overlap 或 entropy 等所有单项都绝对最优。",
            "why_keep": "它是当前最终主方法，也是扩展 BQ-CT 的 deploy-quality 锚点。",
            "why_not_final": "",
        },
        "freezebn_shortstep_best": {
            "main_strength": "CTM stolen-key EER 更低，all-pairs 也更好，并且安全指标通过。",
            "main_weakness": "gate 略差且 overlap 高于 baseline，未通过完整 deploy guardrail。",
            "why_keep": "它证明 RawBinary refinement 可以把 protected authentication 压得更低。",
            "why_not_final": "overlap 与 gate 没有同时过完整部署门槛。",
        },
        "light_rank_imp_tail_point": {
            "main_strength": "overlap 优于 baseline，gate 追平 baseline，并且安全指标通过。",
            "main_weakness": "stolen-key EER 和 all-pairs 略逊于 Main CTM。",
            "why_keep": "它证明 RawBinary refinement 可以优先改善 overlap 这一侧。",
            "why_not_final": "CTM authentication 略差于主方案，未通过完整 deploy guardrail。",
        },
        "tailv2_interp_interp_ab_coarse_a400": {
            "main_strength": "stolen-key EER、all-pairs 和部分 tradeoff 投影接近 deploy 边界。",
            "main_weakness": "gate 没过 baseline guardrail。",
            "why_keep": "它证明插值点可以进入有利二维投影但仍无法成为 deploy 候选。",
            "why_not_final": "gate 失败导致完整 deploy 不成立。",
        },
        "tailv2_interp_interp_ab_coarse_a500": {
            "main_strength": "overlap 好于 baseline，all-pairs 追平 baseline，stolen-key 也很低。",
            "main_weakness": "gate 仍高于 baseline guardrail。",
            "why_keep": "它补强了二维 tradeoff 不等于完整 deploy 的结论。",
            "why_not_final": "gate guardrail 仍未通过。",
        },
        "tailv2_micro_v2_t3_batch10": {
            "main_strength": "CTM stolen-key EER 更低，gate 与 all-pairs 也有改善。",
            "main_weakness": "overlap 仍高于 baseline。",
            "why_keep": "它说明极弱 tail refine 也只能带来 tradeoff，而不是 deploy candidate。",
            "why_not_final": "overlap guardrail 未通过。",
        },
        "postprocess_correction_low_eer_unsafe": {
            "main_strength": "stolen-key EER 是所有关键方法里最低的反例点。",
            "main_weakness": "unknown-key EER 超 guardrail，bit flip 很高，raw gate/all-pairs/overlap 都更差。",
            "why_keep": "它是“不能只看 EER”的最强反例。",
            "why_not_final": "安全与结构漂移双重失守，不可部署。",
        },
        "trainable_protected_template_module": {
            "main_strength": "revocation 很高，说明 protected transform 可以把可撤销性推高。",
            "main_weakness": "stolen-key 与 gate 认证性能明显过差。",
            "why_keep": "它证明高 revocation 不能替代认证质量。",
            "why_not_final": "authentication 不满足主线要求。",
        },
        "raw1024_baseline": {
            "main_strength": "gate、all-pairs、overlap 与 bit stability 的统一参照锚点。",
            "main_weakness": "没有 activated protected-template selector，也不是最终部署方法。",
            "why_keep": "所有新二值化方法都必须回到这个 raw reference 比较。",
            "why_not_final": "它不是最终 protected-template pipeline。",
        },
    }


def build_method_ranking(
    config: dict[str, Any],
    master_rows: list[dict[str, str]],
    role_rows: list[dict[str, str]],
    guardrail_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    role_by_id = {str(row["method_id"]): row for row in role_rows}
    guard_by_id = {str(row["method_id"]): row for row in guardrail_rows}
    metadata = _ranking_metadata()
    role_priority = {
        "deploy_quality": 1,
        "ctm_favorable_safe_frontier": 2,
        "overlap_favorable_safe_frontier": 3,
        "interpolation_tradeoff": 4,
        "ctm_favorable_tradeoff": 5,
        "low_eer_but_unstable": 6,
        "high_revocation_low_auth": 7,
        "raw_reference_baseline": 8,
    }
    ordered_rows = sorted(
        master_rows,
        key=lambda row: (
            role_priority.get(str(role_by_id.get(str(row["method_id"]), {}).get("bqct_role", row.get("bqct_role", ""))), 99),
            parse_float(row.get("stolen_key_eer")),
        ),
    )
    ranking_rows: list[dict[str, Any]] = []
    for index, row in enumerate(ordered_rows, start=1):
        method_id = str(row["method_id"])
        role = str(role_by_id.get(method_id, {}).get("bqct_role", row.get("bqct_role", "")))
        info = metadata.get(method_id, {})
        guard = guard_by_id.get(method_id, {})
        ranking_rows.append(
            {
                "rank": index,
                "method_id": method_id,
                "paper_name": row["paper_name"],
                "bqct_role": role,
                "deploy_feasible": parse_bool(guard.get("deploy_feasible")),
                "safe_feasible": parse_bool(guard.get("safe_feasible")),
                "main_strength": info.get("main_strength", ""),
                "main_weakness": info.get("main_weakness", ""),
                "why_keep": info.get("why_keep", ""),
                "why_not_final": info.get("why_not_final", ""),
                "paper_usage": row.get("paper_usage", ""),
            }
        )
    return ranking_rows


def _plot_status(plots_status: dict[str, Any] | None = None) -> dict[str, list[str]]:
    if plots_status is not None:
        return {"saved": list(plots_status.get("saved", [])), "skipped": list(plots_status.get("skipped", []))}
    saved = []
    missing = []
    for filename in [
        "bqct_role_scatter.png",
        "bqct_guardrail_heatmap.png",
        "bqct_dimension_scores.png",
        "extended_auth_vs_security.png",
        "extended_overlap_vs_ctm.png",
        "extended_bitflip_vs_ctm.png",
    ]:
        path = ROOT / "plots" / filename
        if path.exists():
            saved.append(str(path))
        else:
            missing.append(filename)
    return {"saved": saved, "skipped": missing}


def build_decision_report(context: dict[str, Any], generated: dict[str, Any], plots_status: dict[str, Any] | None = None) -> dict[str, Any]:
    config = generated["config"]
    master_rows = generated["master_rows"]
    role_rows = generated["role_rows"]
    role_by_id = {str(row["method_id"]): row for row in role_rows}
    plot_state = _plot_status(plots_status)
    num_deploy_quality = sum(1 for row in role_rows if str(row["bqct_role"]) == "deploy_quality")
    num_safe_frontier = sum(
        1
        for row in role_rows
        if str(row["bqct_role"]) in {"ctm_favorable_safe_frontier", "overlap_favorable_safe_frontier"}
    )
    num_low_eer_but_unstable = sum(1 for row in role_rows if str(row["bqct_role"]) == "low_eer_but_unstable")
    decision = {
        "bqct_extended_audit_valid": len(master_rows) == len(config["methods"]) and not generated["missing_methods"],
        "resources_loaded": context["input_audit"]["loaded_resources"],
        "missing_sources": context["input_audit"]["missing_sources"],
        "missing_methods": generated["missing_methods"],
        "num_methods": len(master_rows),
        "num_deploy_quality": num_deploy_quality,
        "num_safe_frontier": num_safe_frontier,
        "num_low_eer_but_unstable": num_low_eer_but_unstable,
        "main_method": "Reliability-aware Chaotic CTM",
        "main_method_role": role_by_id["reliability_aware_chaotic_ctm"]["bqct_role"],
        "postlow_role": role_by_id["postprocess_correction_low_eer_unsafe"]["bqct_role"],
        "rawbinary_tradeoff_confirmed": bool(context["pareto_v12_report"].get("rawbinary_tradeoff_confirmed", False)),
        "tail_v3_recommended": False,
        "recommend_use_bqct_for_future_binarization": True,
        "plots_saved": plot_state["saved"],
        "plots_skipped": plot_state["skipped"],
        "recommendation_text": (
            "BQ-CT 扩展审计已经完成，并把当前所有关键方法统一放进了一张多维总表。 "
            "这次整理再次证明，只看 EER 不足以评价二值化质量，因为它看不到 unknown-key risk、revocation、bit drift、near-zero 边界风险以及 selected-bit 兼容性。 "
            "Reliability-aware Chaotic CTM 仍然是当前唯一 deploy-quality 的方法，因为它同时守住了 stolen-key EER、unknown-key EER、fixed unknown FAR、revocation 和结构稳定性。 "
            "PostLow 虽然给出了最低的 stolen-key EER，但它的 unknown-key EER 超过 0.001 guardrail，而且 bit flip 很高，所以只能作为低 EER 但不可部署的反例。 "
            "FreezeBN、Rank+Imp、插值点和 Ultra-light Tail 的价值，不在于取代 Main CTM，而在于证明 RawBinary refinement 确实存在 overlap-vs-CTM 的 Pareto tradeoff。 "
            "Trainable Protected Template Variant 则说明高 revocation 本身不足以构成最终方案，authentication 仍然必须同步过线。 "
            "因此后续任何新的二值化方法，都不应只和 baseline 比一个 EER，而要同时比较 unknown-key EER、fixed FAR、revocation、overlap、bit flip、near-zero、entropy、selected-bit quality gap、weighted Hamming gap 和最终角色。 "
            "如果新方法不能进入 safe feasible frontier，就不应该被当作 deploy candidate。 "
            "结合 Pareto V1.2 与 Tail-v2 的结论，本轮不建议继续做 Tail-v3。"
        ),
    }
    return decision


def build_report_markdown(context: dict[str, Any], generated: dict[str, Any], decision: dict[str, Any]) -> str:
    config = generated["config"]
    master_rows = generated["master_rows"]
    role_rows = generated["role_rows"]
    guardrail_rows = generated["guardrail_rows"]
    ranking_rows = generated["ranking_rows"]
    role_by_id = {str(row["method_id"]): row for row in role_rows}
    guard_by_id = {str(row["method_id"]): row for row in guardrail_rows}
    master_by_id = {str(row["method_id"]): row for row in master_rows}
    global_selected = {str(row["metric_name"]): row for row in context["global_selected_rows"]}
    methods_table = build_markdown_table(
        ["Method", "Role", "Stolen-key EER", "Unknown-key EER", "Revocation", "Bit flip", "Deploy"],
        [
            [
                master_by_id[method_id]["paper_name"],
                role_by_id[method_id]["bqct_role"],
                _fmt(master_by_id[method_id].get("stolen_key_eer")),
                _fmt(master_by_id[method_id].get("unknown_key_eer")),
                _fmt(master_by_id[method_id].get("revocation")),
                _fmt(master_by_id[method_id].get("bit_flip_vs_baseline")),
                str(parse_bool(guard_by_id[method_id].get("deploy_feasible"))),
            ]
            for method_id in config["methods"].keys()
        ],
    )
    ranking_table = build_markdown_table(
        ["Rank", "Method", "Role", "Main strength", "Why not final"],
        [
            [
                str(row["rank"]),
                row["paper_name"],
                row["bqct_role"],
                row["main_strength"],
                row["why_not_final"] or "N/A",
            ]
            for row in ranking_rows
        ],
    )
    selected_metrics_unavailable = [
        row["paper_name"]
        for row in master_rows
        if row["method_id"] not in {"raw1024_baseline", "reliability_aware_chaotic_ctm"}
        and math.isnan(parse_float(row.get("selected_bit_quality_gap")))
    ]
    return f"""# BQ-CT Extended Audit Report

## 1. 目的

本报告的目标不是训练新模型，也不是重新评估 checkpoint，而是把当前所有关键方法统一放进 BQ-CT 框架下，给出一张面向可取消模板的二值化质量总表。这个阶段只做只读读取、结果聚合、角色分配、guardrail 判断与解释性整理，不修改旧实验目录，也不引入新的二值化方法。

## 2. 为什么不能只看 EER

只看 EER 不足以评价可取消模板中的二值化质量，原因至少有六点。第一，EER 只告诉我们最终认证错误率，却不解释二值码本身是否稳定。第二，EER 不能反映 unknown-key security，因此它看不到错误 key 下 protected template 是否会失守。第三，EER 不能反映 revocation 或 unlinkability，而这是可取消模板必须承担的安全目标。第四，EER 不能反映 bit drift，高认证分数完全可能来自对原始二值结构的大幅扰动。第五，EER 不能反映 logit 是否靠近 sign 边界，所以它看不到 near-zero bits 带来的二值化不确定性。第六，EER 不能说明 CTM selected bits 是否真的是高质量子集，也不能解释 weighted Hamming 是否提供了匹配阶段的额外收益。

当前实验里，PostLow 是最典型的反例。它的 stolen-key EER 最低，但 unknown-key EER 约为 {_fmt(master_by_id['postprocess_correction_low_eer_unsafe'].get('unknown_key_eer'))}，明显高于 0.001 guardrail，而且 bit flip 达到 {_fmt(master_by_id['postprocess_correction_low_eer_unsafe'].get('bit_flip_vs_baseline'))}，同时 gate、all-pairs 与 overlap 也都更差。FreezeBN/A 则说明 CTM EER 可以压得更低，但 overlap 仍未过线。Rank+Imp/B 说明 overlap 可以更好，但 protected CTM EER 会略退。Main CTM 不是所有单项都最优，但它是当前唯一同时通过完整 guardrail 的 deploy-quality 解。因此，如果继续只看 EER，就会把 PostLow 误判成“最好”，而错过真正可部署的方案。

## 3. BQ-CT 指标体系

1. Authentication discriminability：用于评价原始二值空间与 protected template 的认证能力，主要看 full1024 gate EER、all-pairs EER、stolen-key EER、genuine p95、impostor p5 和 overlap proxy。
2. Binary stability：用于评价 sign 二值结构是否稳定，主要看 bit flip、high-confidence bit flip、genuine flip mean、selected-bit flip 和 selected-bit drift。
3. Binarization confidence：用于评价 logit 是否远离 sign 边界，主要看 near-zero ratio、selected-bit near-zero ratio 与 abs_z_mean。
4. Bit information quality：用于评价 bit 是否均衡且有信息量，主要看 bit balance deviation、bit entropy 与 effective bit count。
5. Protected-template security：用于评价错误 key 风险与可撤销性，主要看 unknown-key EER、fixed unknown FAR 与 revocation。
6. CTM compatibility：用于评价二值码是否适合 reliability-aware selection 与 weighted Hamming，主要看 selected-bit quality gap、selected-bit genuine flip、selected-bit impostor diff、weighted Hamming gap、global quality gap 与 impostor diff。
7. Final decision：用于把多维指标转化成角色判断，主要看 safe_feasible、deploy_feasible 与 bqct_role。

需要额外说明的是，selected-bit 细粒度指标目前只在 raw baseline 与 Main CTM 的 baseline-vs-best 审计中直接可用；对其他历史方法，本轮扩展审计按要求保留 `NaN`，避免把“缺失”误写成 0。当前缺失 selected-bit 直读指标的方法包括：{", ".join(selected_metrics_unavailable) if selected_metrics_unavailable else "无"}。

## 4. 纳入审计的方法

本轮统一纳入以下九个关键方法：

{methods_table}

## 5. 关键结果总览

Main CTM 的角色是 `deploy_quality`，它仍然是当前唯一 deploy-feasible 的方法。PostLow 的角色是 `low_eer_but_unstable`，它证明更低的 protected EER 可能伴随更高的 unknown risk 与结构漂移。FreezeBN/A 是 `ctm_favorable_safe_frontier`，更偏向压低 CTM EER；Rank+Imp/B 是 `overlap_favorable_safe_frontier`，更偏向压低 overlap。Mix40、Mix50 与 Ultra-light Tail 都属于 tradeoff 证据点，说明二维投影改善不等于完整 deploy。Trainable Protected Template Variant 属于 `high_revocation_low_auth`，它说明 revocation 高并不自动等于最终方法。

从 ranking 来看，当前结论如下：

{ranking_table}

## 6. 为什么 Main CTM 是最终方案

Main CTM 不一定在每个单项上都最优，但它是当前唯一同时满足完整 deploy guardrail 的方法。它的 stolen-key EER 为 {_fmt(master_by_id['reliability_aware_chaotic_ctm'].get('stolen_key_eer'))}，优于 raw baseline 的 {_fmt(master_by_id['raw1024_baseline'].get('stolen_key_eer'))}。同时，它保持 unknown-key EER={_fmt(master_by_id['reliability_aware_chaotic_ctm'].get('unknown_key_eer'))}、fixed unknown FAR={_fmt(master_by_id['reliability_aware_chaotic_ctm'].get('fixed_unknown_far'))}、revocation={_fmt(master_by_id['reliability_aware_chaotic_ctm'].get('revocation'))}，并且 bit flip 与 selected-bit drift 都为 0。它不改变 raw global bits，因此 gate、all-pairs、overlap、entropy 与 balance 继承 baseline；真正带来 protected-template 收益的关键，来自 reliability-aware selected bits 与 weighted Hamming gap={_fmt(master_by_id['reliability_aware_chaotic_ctm'].get('weighted_hamming_gap'))}。配合 baseline-vs-best 审计中的 global-vs-selected 对比，我们还能看到 selected-bit quality gap 从 {global_selected['quality_gap']['global_all_bits_value']} 提升到 {global_selected['quality_gap']['selected_bits_value']}，selected-bit near-zero ratio 也低于 global all bits，这说明 Main CTM 的优势确实来自“更合适的位子集 + 更合适的匹配规则”，而不是改坏 raw bits 之后侥幸得到的更低 EER。

## 7. 为什么 PostLow 不是最终方案

PostLow 的 stolen-key EER 最低，这是它容易误导结论的地方。但它的 unknown-key EER 为 {_fmt(master_by_id['postprocess_correction_low_eer_unsafe'].get('unknown_key_eer'))}，已经超过 0.001 guardrail，而且 unknown audit 的 bootstrap CI 也持续落在风险区间附近。虽然它的 fixed unknown FAR 仍然是 0，但这并不等于它已经安全，因为 fixed-threshold FAR 只覆盖部署阈值处的一种观察方式，不能替代 unknown-key EER 与 bootstrap 风险判断。更关键的是，PostLow 的 bit flip 达到 {_fmt(master_by_id['postprocess_correction_low_eer_unsafe'].get('bit_flip_vs_baseline'))}，远高于当前 bit stability guardrail，同时 raw gate、all-pairs 与 overlap 都更差。这说明它的低 EER 很可能来自对二值结构的强扰动，而不是来自更健康的二值化质量。因此它必须保留为 “low-EER but unsafe” 反例，而不是最终 deploy candidate。

## 8. RawBinary / Tail-v2 的意义

FreezeBN/A、Rank+Imp/B、Mix40、Mix50 与 Ultra-light Tail 都没有产出新的 deploy candidate，但它们非常重要，因为它们共同证明了 RawBinary refinement 存在清晰的 overlap-vs-CTM Pareto tradeoff。FreezeBN/A 把 protected CTM EER 压得更低，但 overlap 变差。Rank+Imp/B 则把 overlap 压得更好，但 CTM EER 略差于 Main CTM。Mix40 和 Mix50 进一步说明，只要 gate 没过 baseline guardrail，即便某些二维投影进入有利区域，也不能称为 deploy。Ultra-light Tail 则说明继续做更轻量的小修补，仍然只会产生 tradeoff 点，而不会跨过 deploy 边界。这也是为什么 Pareto V1.2 与 Tail-v2 审计都明确给出 `recommend_stop_tail_refine=true`，本轮不建议继续 Tail-v3。

## 9. BQ-CT 对后续二值化优化的指导

后续如果尝试新的二值化方式，例如 STE hard sign、margin-aware binarization、adaptive threshold、Gumbel 或 stochastic binarization、quantization head，都不能只和 baseline 比一个 EER。新的方法至少要同时与 raw baseline 和 Main CTM 比较以下指标：EER、unknown-key EER、fixed unknown FAR、revocation、overlap、bit flip、near-zero ratio、bit entropy、selected-bit quality gap、weighted Hamming gap 和最终 Pareto role。之后还要判断它是否进入 safe feasible frontier，以及它能否真正成为 deploy feasible candidate。换句话说，BQ-CT 的目标不是找“某个单项最小值”，而是要求新方法在认证、安全、稳定、置信度、信息量和 CTM 兼容性之间同时给出可解释的平衡。

## 10. 结论

BQ-CT 把二值化质量评价从单一 EER 扩展成了认证、安全、稳定、置信度、信息量和 CTM 兼容性的多维框架。当前 Main CTM 是 deploy-quality，PostLow 是不能只看 EER 的反例，RawBinary refinement 则提供了 overlap-vs-CTM tradeoff 的实证证据。因此，后续新的二值化方法必须在这套框架下与 raw baseline 和 Main CTM 同时比较，而不是继续只追单一 EER。
"""


def build_readme_markdown(context: dict[str, Any], generated: dict[str, Any], decision: dict[str, Any]) -> str:
    return f"""# README: BQ-CT Extended Audit

## 用途

本目录用于把当前所有关键方法统一放进 BQ-CT 扩展审计框架，生成总表、角色表、guardrail 表、可视化图和完整报告。这里不训练模型、不改 checkpoint，也不改任何旧目录。

## 输入

输入来自以下只读资源：

- `baseline_vs_best_bqct` 的 baseline / best 详细指标
- `Pareto-Analysis` 的 V1.2 主表与决策报告
- `Unknown-Key-Risk-Audit` 的 unknown / fixed-threshold / bootstrap 审计
- `Paper-Results-Finalization` 的最终论文表
- `StageB-Refine-Tail-v2` 的 tail tradeoff summary

## 输出

关键输出包括：

- `results/bqct_extended_master_table.csv`：九个关键方法的 BQ-CT 总表
- `results/bqct_guardrail_table.csv`：每个方法的 guardrail pass/fail
- `results/bqct_role_table.csv`：每个方法在 BQ-CT 中的角色
- `results/bqct_dimension_matrix.csv`：方法 × 维度 的可视化评分矩阵
- `results/bqct_method_ranking.csv`：方法排序与保留理由
- `results/bqct_extended_decision_report.json`：机器可读决策摘要
- `reports/bqct_extended_audit_report.md`：完整解释性报告

## 运行

```bash
cd /root/autodl-tmp/cui/bio/Binary-Quality-Evaluation/bqct_extended_audit
PYTHONDONTWRITEBYTECODE=1 python run_bqct_extended_audit.py
```

## 如何解读结果

- `master table` 是总入口。每行一个方法，先看 stolen-key EER、unknown-key EER、revocation、overlap、bit flip、safe_feasible 与 deploy_feasible。
- `role table` 用于回答“这个方法在整条故事线里扮演什么角色”。Main CTM 是 `deploy_quality`，PostLow 是 `low_eer_but_unstable`，FreezeBN 与 Rank+Imp 是 safe frontier，插值点与 Ultra-light Tail 是 tradeoff evidence。
- `guardrail table` 用于快速定位一个方法为什么不能成为最终 deploy candidate。
- `dimension matrix` 只用于可视化，不替代最终判断。

## 报告位置

完整报告在 `reports/bqct_extended_audit_report.md`。

## 最重要的指标

最重要的不是单一 EER，而是以下组合：

- authentication：`stolen_key_eer`、`full1024_gate_eer`、`allpairs_eer`、`overlap_proxy`
- security：`unknown_key_eer`、`fixed_unknown_far`、`revocation`
- stability：`bit_flip_vs_baseline`
- CTM compatibility：`selected_bit_quality_gap`、`weighted_hamming_gap`
- final decision：`safe_feasible`、`deploy_feasible`、`bqct_role`

## 后续新二值化方法如何加入

如果后续加入新的二值化方法，建议先把它整理成与 `bqct_extended_master_table.csv` 相同的字段，再跑同样的 guardrail、role 与 dimension 逻辑。比较时不能只看 EER，必须同时对照 raw baseline 和 Main CTM，并判断它是否进入 safe feasible frontier、是否具备 deploy 资格。
"""


def write_summary_outputs(context: dict[str, Any], plots_status: dict[str, Any] | None = None) -> dict[str, Any]:
    generated = _load_generated_tables()
    ranking_rows = build_method_ranking(generated["config"], generated["master_rows"], generated["role_rows"], generated["guardrail_rows"])
    generated["ranking_rows"] = ranking_rows
    write_csv_rows(
        ROOT / "results" / "bqct_method_ranking.csv",
        ranking_rows,
        ["rank", "method_id", "paper_name", "bqct_role", "deploy_feasible", "safe_feasible", "main_strength", "main_weakness", "why_keep", "why_not_final", "paper_usage"],
    )
    decision = build_decision_report(context, generated, plots_status)
    write_json(ROOT / "results" / "bqct_extended_decision_report.json", decision)
    report_md = build_report_markdown(context, generated, decision)
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports" / "bqct_extended_audit_report.md").write_text(report_md, encoding="utf-8")
    readme_md = build_readme_markdown(context, generated, decision)
    (ROOT / "README_bqct_extended_audit.md").write_text(readme_md, encoding="utf-8")
    return {"ranking_rows": ranking_rows, "decision": decision}


def main() -> None:
    context = load_context()
    write_summary_outputs(context)


if __name__ == "__main__":
    main()
