from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_margin_v2_resources import REPORTS_DIR, RESULTS_DIR, STAGE_ROOT, parse_float, write_json, write_text


PRESERVE_GROUPS = {"V2_C_margin_preserve", "V2_D_margin_decorr_preserve", "V2_E_selected_margin_weak"}
M5_WEAK_GROUPS = {"V2_A_m5_weaker", "V2_B_m5_ultralow_lr", "V2_D_margin_decorr_preserve"}


def _margin_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("group_name")) not in {"R0_eval", "Z0_no_train_export"}]


def _rows_for(rows: list[dict[str, Any]], groups: set[str]) -> list[dict[str, Any]]:
    return [row for row in _margin_rows(rows) if str(row.get("group_name")) in groups]


def _best_by_group(rows: list[dict[str, Any]], key: str, lower_better: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for row in _margin_rows(rows):
        value = parse_float(row.get(key))
        if math.isnan(value):
            continue
        group = str(row.get("group_name"))
        old = parse_float(out.get(group, {}).get(key)) if group in out else math.nan
        if group not in out or (lower_better and value < old) or ((not lower_better) and value > old):
            out[group] = row
    return out


def _any_le(rows: list[dict[str, Any]], key: str, target: float) -> bool:
    return any(parse_float(row.get(key)) <= float(target) for row in rows)


def _any_gt(rows: list[dict[str, Any]], key: str, target: float) -> bool:
    return any(parse_float(row.get(key)) > float(target) for row in rows)


def build_decision_report(
    *,
    summary_rows: list[dict[str, Any]],
    best: dict[str, Any],
    r0_reproduced: bool,
    z0_reproduced: bool,
    num_groups_run: int,
    py_compile_passed: bool,
    plots_status: dict[str, Any],
    recommend_back_to_loader_align: bool = False,
) -> dict[str, Any]:
    margin_rows = _margin_rows(summary_rows)
    r0 = next((row for row in summary_rows if row.get("group_name") == "R0_eval"), {})
    guard_gate = parse_float(r0.get("full1024_gate_eer"))
    guard_allpairs = parse_float(r0.get("allpairs_eer"))
    r0_sel_gap = parse_float(r0.get("selected_bit_quality_gap"))
    r0_weighted_gap = parse_float(r0.get("weighted_hamming_gap"))
    r0_ctm = parse_float(r0.get("frozen_ctm_stolen_key_eer"))

    preserve_rows = _rows_for(summary_rows, PRESERVE_GROUPS)
    m5_rows = _rows_for(summary_rows, M5_WEAK_GROUPS)
    selected_rows = _rows_for(summary_rows, {"V2_E_selected_margin_weak"})

    deploy_margin = any(str(row.get("bqct_role")) == "deploy_margin_candidate" for row in margin_rows)
    deploy_tie = any(str(row.get("bqct_role")) == "deploy_tie_candidate" for row in margin_rows)
    safe_quality = any(str(row.get("bqct_role")) == "safe_margin_quality_improvement" for row in margin_rows)
    ctm_gate_failed = any(str(row.get("bqct_role")) == "ctm_favorable_but_gate_failed" for row in margin_rows)
    preservation_helped_gate = _any_le(preserve_rows, "full1024_gate_eer", guard_gate)
    preservation_helped_allpairs = _any_le(preserve_rows, "allpairs_eer", guard_allpairs)
    m5_weakening_helped = any(
        parse_float(row.get("frozen_ctm_stolen_key_eer")) < r0_ctm
        and parse_float(row.get("selected_bit_quality_gap")) > r0_sel_gap
        and parse_float(row.get("weighted_hamming_gap")) > r0_weighted_gap
        for row in m5_rows
    )
    selected_bit_margin_helped = any(
        parse_float(row.get("selected_bit_quality_gap")) > r0_sel_gap
        and parse_float(row.get("weighted_hamming_gap")) > r0_weighted_gap
        for row in selected_rows
    )
    security_failure = any(str(row.get("bqct_role")) == "security_failed" for row in margin_rows)
    stability_failure = any(str(row.get("bqct_role")) == "unstable_margin_candidate" for row in margin_rows)
    recommend_v3 = bool(z0_reproduced and (deploy_margin or deploy_tie or safe_quality or (preservation_helped_gate and preservation_helped_allpairs and m5_weakening_helped)))
    recommend_stop = bool((not r0_reproduced) or (not z0_reproduced) or (not recommend_v3 and not ctm_gate_failed and not m5_weakening_helped))
    use_as_analysis = bool(r0_reproduced and z0_reproduced and (m5_weakening_helped or ctm_gate_failed or preservation_helped_gate or preservation_helped_allpairs))

    sentences = [
        f"R0 门禁{'通过' if r0_reproduced else '未通过'}，Z0 无训练导出门禁{'通过' if z0_reproduced else '未通过'}。",
        f"preservation 对 gate {'有帮助' if preservation_helped_gate else '没有证明有效'}，对 all-pairs {'有帮助' if preservation_helped_allpairs else '没有证明有效'}。",
        f"M5 弱化版{'保留了 V1 的 CTM/selected-bit/weighted gap 小收益' if m5_weakening_helped else '没有同时保留 V1 的三项小收益'}。",
        f"deploy candidate {'已经出现' if deploy_margin or deploy_tie else '尚未出现'}。",
        f"safe margin quality improvement {'已经出现' if safe_quality else '尚未出现'}。",
        f"selected-bit margin {'值得保留继续观察' if selected_bit_margin_helped else '当前写法仍不值得作为主线保留'}。",
        f"安全门禁方面{'出现 unknown/revocation 失败' if security_failure else '没有观察到 unknown/revocation 失败'}。",
        f"稳定性方面{'出现 bit flip 或 high-confidence flip 风险' if stability_failure else '没有观察到超阈值 bit flip 风险'}。",
        f"下一步{'建议做 V3，只围绕通过 raw guardrail 的 preservation 配方微调' if recommend_v3 and not recommend_stop else '建议停止 margin retrain 主线，把结果作为 BQ-CT-guided binarization analysis'}。",
        "当前小步 margin retrain 仍不足以替代 Reliability-aware Chaotic CTM。",
    ]
    if recommend_back_to_loader_align:
        sentences.append("由于 Z0 未能复现 baseline，优先建议回到 loader alignment。")

    return {
        "bqct_margin_retrain_v2_valid": bool(r0_reproduced and z0_reproduced and py_compile_passed),
        "r0_reproduced": bool(r0_reproduced),
        "z0_reproduced": bool(z0_reproduced),
        "num_groups_run": int(num_groups_run),
        "num_checkpoints_evaluated": int(len(summary_rows)),
        "deploy_candidate_available": bool(deploy_margin),
        "deploy_tie_candidate_available": bool(deploy_tie),
        "safe_margin_quality_improvement_available": bool(safe_quality),
        "ctm_favorable_but_gate_failed_available": bool(ctm_gate_failed),
        "preservation_helped_gate": bool(preservation_helped_gate),
        "preservation_helped_allpairs": bool(preservation_helped_allpairs),
        "m5_weakening_helped": bool(m5_weakening_helped),
        "selected_bit_margin_helped": bool(selected_bit_margin_helped),
        "security_failure_observed": bool(security_failure),
        "stability_failure_observed": bool(stability_failure),
        "best_candidate_group": best.get("group_name"),
        "best_candidate_checkpoint": best.get("checkpoint_tag"),
        "best_candidate_role": best.get("bqct_role"),
        "recommend_margin_retrain_v3": bool(recommend_v3 and not recommend_stop),
        "recommend_stop_margin_retrain": bool(recommend_stop),
        "recommend_use_as_paper_analysis": bool(use_as_analysis),
        "recommend_back_to_loader_align": bool(recommend_back_to_loader_align),
        "plots_skipped": bool(plots_status.get("plots_skipped", False)),
        "py_compile_passed": bool(py_compile_passed),
        "recommendation_text": "".join(sentences),
    }


def write_report(
    *,
    config: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    best: dict[str, Any],
    decision: dict[str, Any],
    r0_reproduced: bool,
    z0_reproduced: bool,
    skipped_items: list[str],
) -> str:
    r0 = next((row for row in summary_rows if row.get("group_name") == "R0_eval"), {})
    z0 = next((row for row in summary_rows if row.get("group_name") == "Z0_no_train_export"), {})
    best_gate = _best_by_group(summary_rows, "full1024_gate_eer", lower_better=True)
    best_ctm = _best_by_group(summary_rows, "frozen_ctm_stolen_key_eer", lower_better=True)
    best_gap = _best_by_group(summary_rows, "selected_bit_quality_gap", lower_better=False)
    group_lines = [
        f"- {group['group_name']}: lr={group.get('lr')}, margin={group.get('margin')}, selected_margin={group.get('selected_margin')}, "
        f"lambda_margin={group.get('lambda_margin')}, lambda_sel_margin={group.get('lambda_sel_margin')}, "
        f"lambda_decorr={group.get('lambda_decorr')}, lambda_preserve={group.get('lambda_preserve')}, "
        f"high_conf_threshold={group.get('high_conf_threshold')}, max_batches={group.get('max_batches')}"
        for group in config.get("groups", [])
    ]
    preserve_lines = [
        f"- {g}: best gate={row.get('full1024_gate_eer')}, allpairs={row.get('allpairs_eer')}, overlap={row.get('overlap_proxy')}, bit_flip={row.get('bit_flip_vs_R0')}, high_conf_flip={row.get('high_conf_bit_flip_020')} at {row.get('checkpoint_tag')}"
        for g, row in best_gate.items()
        if g in PRESERVE_GROUPS
    ] or ["- preservation groups 未产生可用评估行。"]
    m5_lines = [
        f"- {g}: best CTM={row.get('frozen_ctm_stolen_key_eer')}, selected_gap={row.get('selected_bit_quality_gap')}, weighted_gap={row.get('weighted_hamming_gap')}, selected_near_zero={row.get('selected_bit_near_zero_ratio_010')} at {row.get('checkpoint_tag')}"
        for g, row in best_ctm.items()
        if g in M5_WEAK_GROUPS
    ] or ["- M5 weak groups 未产生可用评估行。"]
    selected = best_gap.get("V2_E_selected_margin_weak")
    selected_text = (
        f"V2_E best selected_bit_quality_gap={selected.get('selected_bit_quality_gap')}, weighted_hamming_gap={selected.get('weighted_hamming_gap')} at {selected.get('checkpoint_tag')}."
        if selected
        else "V2_E 未产生可用评估行。"
    )
    skipped_text = "\n".join(f"- {item}" for item in skipped_items) if skipped_items else "- none"
    text = f"""# BQCT-Guided Margin Retrain v2 Report

## 1. 目的

V2 是 V1 的收口验证，不是扩大训练。核心问题是：能否保留 V1 的 CTM / selected-bit 小收益，同时恢复 gate / all-pairs / overlap guardrails。

## 2. V1 问题回顾

V1 中 R0/Z0 通过，M5 batch5 有轻微 CTM / selected quality / weighted gap 改善，unknown/revocation/bit stability 没坏；但 gate/all-pairs 没守住，所以 V2 使用更弱更新和 high-confidence preservation。

## 3. V2 方法

V2 使用更低 lr、更早 checkpoint、更弱 margin/decorrelation、新增 high-confidence preservation。selected-bit margin 只作为弱诊断组。

{chr(10).join(group_lines)}

## 4. R0 / Z0 门禁

- R0 reproduced: {r0_reproduced}
- Z0 reproduced: {z0_reproduced}
- R0 full1024_gate_eer={r0.get('full1024_gate_eer')}, allpairs_eer={r0.get('allpairs_eer')}, overlap={r0.get('overlap_proxy')}, frozen_ctm={r0.get('frozen_ctm_stolen_key_eer')}, unknown={r0.get('unknown_key_eer')}, revocation={r0.get('revocation')}
- Z0 full1024_gate_eer={z0.get('full1024_gate_eer')}, allpairs_eer={z0.get('allpairs_eer')}, frozen_ctm={z0.get('frozen_ctm_stolen_key_eer')}, bit_flip={z0.get('bit_flip_vs_R0')}, z_cosine={z0.get('z_cosine_mean_vs_R0')}

## 5. Preservation 是否守住 raw geometry

{chr(10).join(preserve_lines)}

## 6. M5 弱化版是否保留 CTM / selected-bit 收益

{chr(10).join(m5_lines)}

## 7. Selected-bit margin 是否仍然无效

{selected_text}

结论：{'selected-bit margin 有保留价值。' if decision['selected_bit_margin_helped'] else 'selected-bit margin 当前写法仍然没有稳定价值，后续不建议作为主线。'}

## 8. Security and stability

- security_failure_observed: {decision['security_failure_observed']}
- stability_failure_observed: {decision['stability_failure_observed']}
- skipped / failed items:
{skipped_text}

## 9. Candidate selection

- best candidate: {best.get('group_name')} / {best.get('checkpoint_tag')}
- best role: {best.get('bqct_role')}
- deploy_margin_candidate: {decision['deploy_candidate_available']}
- deploy_tie_candidate: {decision['deploy_tie_candidate_available']}
- safe_margin_quality_improvement: {decision['safe_margin_quality_improvement_available']}
- ctm_favorable_but_gate_failed: {decision['ctm_favorable_but_gate_failed_available']}

## 10. 结论和下一步

{decision['recommendation_text']}
"""
    path = REPORTS_DIR / "bqct_guided_margin_retrain_v2_report.md"
    write_text(path, text)
    return str(path)


def write_readme(config: dict[str, Any]) -> str:
    text = f"""# BQCT-Guided Margin Retrain v2

本目录用于 V2 收口验证：在 V1 的弱收益基础上，用更低学习率、更早 checkpoint、更弱 margin/decorrelation 和 high-confidence preservation，检查能否恢复 raw gate/all-pairs/overlap guardrails。

## V2 和 V1 的区别

V1 证明了 margin-aware retrain 的小收益，但 gate/all-pairs 失败。V2 不扩大训练，只做弱更新和 preservation 诊断；selected-bit margin 只保留为弱诊断组。

## 输入资源

- aligned checkpoint: `{config['inputs']['aligned_checkpoint']['path']}`
- baseline embeddings: `{config['inputs']['baseline_train_embeddings']['path']}`, `{config['inputs']['baseline_test_embeddings']['path']}`
- V1 / BQ-CT / StageA / Final-D4 资源均只读读取。

## 输出结果

主要结果在 `results/`：`v2_margin_retrain_summary.csv`、`v2_bqct_checkpoint_eval.csv`、`v2_guardrail_eval.csv`、`v2_best_candidate.json` 和 `v2_decision_report.json`。图在 `plots/`，报告在 `reports/`。

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/BQCT-Guided-Margin-Retrain-v2
PYTHONDONTWRITEBYTECODE=1 python run_bqct_guided_margin_retrain_v2.py
```

## 如何解读

先看 `results/v2_margin_retrain_summary.csv` 的 `deploy_feasible`、`bqct_role` 和 gate/allpairs/overlap，再看 `results/v2_best_candidate.json`。完整解释见 `reports/bqct_guided_margin_retrain_v2_report.md`。
"""
    path = STAGE_ROOT / "README_bqct_guided_margin_retrain_v2.md"
    write_text(path, text)
    return str(path)


def write_decision_and_report(
    *,
    config: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    best: dict[str, Any],
    r0_reproduced: bool,
    z0_reproduced: bool,
    num_groups_run: int,
    py_compile_passed: bool,
    plots_status: dict[str, Any],
    skipped_items: list[str],
    recommend_back_to_loader_align: bool = False,
) -> dict[str, Any]:
    decision = build_decision_report(
        summary_rows=summary_rows,
        best=best,
        r0_reproduced=r0_reproduced,
        z0_reproduced=z0_reproduced,
        num_groups_run=num_groups_run,
        py_compile_passed=py_compile_passed,
        plots_status=plots_status,
        recommend_back_to_loader_align=recommend_back_to_loader_align,
    )
    decision["report_path"] = write_report(
        config=config,
        summary_rows=summary_rows,
        best=best,
        decision=decision,
        r0_reproduced=r0_reproduced,
        z0_reproduced=z0_reproduced,
        skipped_items=skipped_items,
    )
    write_json(RESULTS_DIR / "v2_decision_report.json", decision)
    write_readme(config)
    return decision
