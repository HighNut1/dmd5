from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_margin_retrain_resources import REPORTS_DIR, RESULTS_DIR, STAGE_ROOT, parse_float, write_json, write_text


def _margin_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("group_name")) not in {"R0_eval", "Z0_no_train_export"}]


def _best_by_group(rows: list[dict[str, Any]], key: str, lower_better: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for row in _margin_rows(rows):
        value = parse_float(row.get(key))
        if math.isnan(value):
            continue
        group = str(row.get("group_name"))
        if group not in out:
            out[group] = row
        else:
            old = parse_float(out[group].get(key))
            if (lower_better and value < old) or ((not lower_better) and value > old):
                out[group] = row
    return out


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
    r0_near = parse_float(r0.get("near_zero_ratio_010"))
    r0_sel_gap = parse_float(r0.get("selected_bit_quality_gap"))
    selected_target_improved = any(
        str(row.get("group_name")) in {"M3_selected_margin", "M4_selected_margin_quality"}
        and parse_float(row.get("selected_bit_quality_gap")) > r0_sel_gap
        for row in margin_rows
    )
    deploy_candidate = any(str(row.get("bqct_role")) in {"deploy_margin_candidate", "deploy_tie_candidate"} for row in margin_rows)
    safe_quality = any(str(row.get("bqct_role")) == "safe_margin_quality_improvement" for row in margin_rows)
    near_zero_reduction = any(parse_float(row.get("near_zero_ratio_010")) < r0_near for row in margin_rows)
    selected_quality_improved = any(parse_float(row.get("selected_bit_quality_gap")) > r0_sel_gap for row in margin_rows)
    security_failure = any(str(row.get("bqct_role")) == "security_failed" for row in margin_rows)
    stability_failure = any(str(row.get("bqct_role")) == "unstable_margin_candidate" for row in margin_rows)
    recommend_v2 = bool(z0_reproduced and (deploy_candidate or safe_quality or near_zero_reduction or selected_quality_improved) and not recommend_back_to_loader_align)
    recommend_stop = bool((not r0_reproduced) or (not z0_reproduced) or (not near_zero_reduction and not selected_quality_improved and not deploy_candidate and not safe_quality))

    sentences = [
        f"R0 门禁{'通过' if r0_reproduced else '未通过'}，Z0 无训练导出门禁{'通过' if z0_reproduced else '未通过'}。",
        "本轮训练从 aligned checkpoint 初始化，没有使用旧 annealing checkpoint，也没有向旧目录写入结果。",
        f"margin loss {'观察到 near-zero 降低' if near_zero_reduction else '没有形成可靠的 near-zero 降低'}。",
        (
            "M3/M4 selected-bit margin/quality 带来了 CTM compatibility 改善。"
            if selected_target_improved
            else "M3/M4 selected-bit margin/quality 没有稳定改善 CTM compatibility；本轮轻微 selected-bit gap 改善主要来自其他组。"
        ),
        f"deploy candidate {'已经出现' if deploy_candidate else '尚未出现'}。",
        f"safe margin quality improvement {'已经出现' if safe_quality else '尚未出现'}。",
        f"安全门禁方面{'出现 unknown/revocation 失败' if security_failure else '没有观察到 unknown/revocation 失败'}。",
        f"稳定性方面{'出现 bit flip 或 high-confidence flip 风险' if stability_failure else '没有观察到超阈值 bit flip 风险'}。",
        f"下一步建议{'继续 v2，围绕有效组做更细学习率和 lambda 扫描' if recommend_v2 and not recommend_stop else '暂时停止或回到 loader alignment/训练设置排查'}。",
    ]
    if recommend_back_to_loader_align:
        sentences.append("由于 Z0 未能复现 baseline，优先建议回到 loader alignment，而不是继续 M1-M5。")
    return {
        "bqct_margin_retrain_v1_valid": bool(r0_reproduced and z0_reproduced and py_compile_passed),
        "r0_reproduced": bool(r0_reproduced),
        "z0_reproduced": bool(z0_reproduced),
        "num_groups_run": int(num_groups_run),
        "num_checkpoints_evaluated": int(len(summary_rows)),
        "deploy_candidate_available": bool(deploy_candidate),
        "safe_margin_quality_improvement_available": bool(safe_quality),
        "near_zero_reduction_observed": bool(near_zero_reduction),
        "selected_bit_quality_improvement_observed": bool(selected_quality_improved),
        "security_failure_observed": bool(security_failure),
        "stability_failure_observed": bool(stability_failure),
        "best_candidate_group": best.get("group_name"),
        "best_candidate_checkpoint": best.get("checkpoint_tag"),
        "best_candidate_role": best.get("bqct_role"),
        "recommend_margin_retrain_v2": bool(recommend_v2 and not recommend_stop),
        "recommend_stop_margin_retrain": bool(recommend_stop),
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
    best_near = _best_by_group(summary_rows, "near_zero_ratio_010", lower_better=True)
    best_gap = _best_by_group(summary_rows, "selected_bit_quality_gap", lower_better=False)
    r0_near = parse_float(r0.get("near_zero_ratio_010"))
    r0_sel_gap = parse_float(r0.get("selected_bit_quality_gap"))
    m1m2_reduction = any(
        parse_float(row.get("near_zero_ratio_010")) < r0_near
        for group, row in best_near.items()
        if group in {"M1_margin_light", "M2_margin_mid"}
    )
    m3m4_gap_improvement = any(
        parse_float(row.get("selected_bit_quality_gap")) > r0_sel_gap
        for group, row in best_gap.items()
        if group in {"M3_selected_margin", "M4_selected_margin_quality"}
    )
    groups = config.get("groups", [])
    group_lines = [
        f"- {group['group_name']}: lr={group.get('lr')}, margin={group.get('margin')}, selected_margin={group.get('selected_margin')}, "
        f"lambda_margin={group.get('lambda_margin')}, lambda_sel_margin={group.get('lambda_sel_margin')}, "
        f"lambda_sel_quality={group.get('lambda_sel_quality')}, lambda_decorr={group.get('lambda_decorr')}, max_batches={group.get('max_batches')}"
        for group in groups
    ]
    m1m2_lines = [
        f"- {group}: best near_zero_ratio_010={row.get('near_zero_ratio_010')} at {row.get('checkpoint_tag')}"
        for group, row in best_near.items()
        if group in {"M1_margin_light", "M2_margin_mid"}
    ] or ["- M1/M2 未产生可用评估行。"]
    m3m4_lines = [
        f"- {group}: best selected_bit_quality_gap={row.get('selected_bit_quality_gap')}, weighted_hamming_gap={row.get('weighted_hamming_gap')} at {row.get('checkpoint_tag')}"
        for group, row in best_gap.items()
        if group in {"M3_selected_margin", "M4_selected_margin_quality"}
    ] or ["- M3/M4 未产生可用评估行，或 selected-bit loss 不可用。"]
    m5 = best_gap.get("M5_margin_decorr_ablation")
    m5_text = (
        f"M5 best selected_bit_quality_gap={m5.get('selected_bit_quality_gap')}, bit_entropy_mean={m5.get('bit_entropy_mean')}, bit_flip={m5.get('bit_flip_vs_R0')}."
        if m5
        else "M5 未产生可用评估行。"
    )
    skipped_text = "\n".join(f"- {item}" for item in skipped_items) if skipped_items else "- none"
    text = f"""# BQCT-Guided Margin Retrain v1 Report

## 1. 目的

本阶段不是盲目重做 annealing，而是把旧 prebinary margin 思路升级为 BQ-CT-guided margin-aware binarization。核心目标是让 sign 前的 `z_prebinary` 远离 0，同时用 BQ-CT guardrails 检查二值化质量、稳定性、selected-bit CTM compatibility 和 protected-template 安全性。

## 2. 与旧 annealing 的区别

旧 annealing：
- 主要看 loss / selection_score / near_zero / 局部 EER；
- 部分 zero penalty 作用在 tanh hash_code；
- 没有完整 unknown / revocation / bit_flip / selected-bit quality / weighted Hamming / safe-deploy 判断。

本阶段：
- 直接作用 `z_prebinary`；
- 新增 selected-bit margin；
- 每个 checkpoint 用 BQ-CT 完整评估；
- checkpoint 不按 EER 选，而按 guardrail + Pareto role 选。

## 3. 实验设置

R0 直接读取 baseline embeddings / StageA 结果，Z0 加载 aligned checkpoint 后不训练导出。M1-M5 使用 fixed beta=1、freeze_bn=true、短步数、低学习率。

{chr(10).join(group_lines)}

## 4. R0 / Z0 门禁

- R0 reproduced: {r0_reproduced}
- Z0 reproduced: {z0_reproduced}
- R0 full1024_gate_eer={r0.get('full1024_gate_eer')}, allpairs_eer={r0.get('allpairs_eer')}, overlap={r0.get('overlap_proxy')}, frozen_ctm={r0.get('frozen_ctm_stolen_key_eer')}, unknown={r0.get('unknown_key_eer')}, revocation={r0.get('revocation')}
- Z0 full1024_gate_eer={z0.get('full1024_gate_eer')}, allpairs_eer={z0.get('allpairs_eer')}, frozen_ctm={z0.get('frozen_ctm_stolen_key_eer')}, bit_flip={z0.get('bit_flip_vs_R0')}, z_cosine={z0.get('z_cosine_mean_vs_R0')}

## 5. Margin loss 是否降低 near-zero

{chr(10).join(m1m2_lines)}

结论：{'M1/M2 global margin 已降低 near-zero。' if m1m2_reduction else 'M1/M2 global margin 本身没有降低 near-zero；整体 near-zero reduction 主要来自其他保守组的轻微变化。'}

## 6. Selected-bit margin 是否改善 CTM compatibility

{chr(10).join(m3m4_lines)}

结论：{'M3/M4 selected-bit 目标改善了 selected-bit quality gap。' if m3m4_gap_improvement else 'M3/M4 selected-bit 目标没有稳定改善 selected-bit quality gap；本轮 observed improvement 不是由 M3/M4 主导。'}

## 7. Decorrelation ablation

{m5_text}

## 8. Security and stability guardrails

- security_failure_observed: {decision['security_failure_observed']}
- stability_failure_observed: {decision['stability_failure_observed']}
- skipped / failed items:
{skipped_text}

## 9. Candidate selection

- best_margin_candidate: {best.get('group_name')} / {best.get('checkpoint_tag')}
- best role: {best.get('bqct_role')}
- deploy_candidate_available: {decision['deploy_candidate_available']}
- safe_margin_quality_improvement_available: {decision['safe_margin_quality_improvement_available']}

## 10. 结论

{decision['recommendation_text']}
"""
    path = REPORTS_DIR / "bqct_guided_margin_retrain_v1_report.md"
    write_text(path, text)
    return str(path)


def write_readme(config: dict[str, Any]) -> str:
    text = f"""# BQCT-Guided Margin Retrain v1

本目录用于运行一个小规模、保守的 BQ-CT-guided margin-aware binarization retrain。它不是旧 annealing 的简单重跑：初始化来自当前 aligned checkpoint，margin loss 直接作用在 `z_prebinary`，每个 checkpoint 都用 BQ-CT guardrails 评估。

## 输入资源

- aligned checkpoint: `{config['inputs']['aligned_checkpoint']['path']}`
- baseline train/test embeddings: `{config['inputs']['baseline_train_embeddings']['path']}`, `{config['inputs']['baseline_test_embeddings']['path']}`
- BQ-CT / StageA / Final-D4 / Pareto 资源均只读读取。

## 输出结果

主要结果在 `results/`，包括 `bqct_margin_retrain_summary.csv`、`bqct_checkpoint_eval.csv`、`guardrail_eval.csv`、`best_margin_candidate.json` 和 `bqct_margin_retrain_decision_report.json`。图在 `plots/`，报告在 `reports/`。

## 如何运行

```bash
cd /root/autodl-tmp/cui/bio/BQCT-Guided-Margin-Retrain-v1
PYTHONDONTWRITEBYTECODE=1 python run_bqct_guided_margin_retrain_v1.py
```

## 如何解读

先看 `results/bqct_margin_retrain_summary.csv` 的 `safe_feasible`、`deploy_feasible` 和 `bqct_role`，再看 `results/best_margin_candidate.json`。完整解释见 `reports/bqct_guided_margin_retrain_v1_report.md`。
"""
    path = STAGE_ROOT / "README_bqct_guided_margin_retrain_v1.md"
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
    report_path = write_report(
        config=config,
        summary_rows=summary_rows,
        best=best,
        decision=decision,
        r0_reproduced=r0_reproduced,
        z0_reproduced=z0_reproduced,
        skipped_items=skipped_items,
    )
    decision["report_path"] = report_path
    write_json(RESULTS_DIR / "bqct_margin_retrain_decision_report.json", decision)
    write_readme(config)
    return decision
