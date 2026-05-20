from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from safety_utils import REPORTS_DIR, RESULTS_DIR, now_utc_iso, write_csv, write_json, write_text


SUMMARY_COLUMNS = [
    "group_name",
    "checkpoint_tag",
    "source_kind",
    "alpha",
    "checkpoint_path",
    "init_checkpoint",
    "lr",
    "full1024_gate_eer",
    "allpairs_eer",
    "genuine_p95",
    "impostor_p5",
    "overlap_proxy",
    "frozen_ctm_stolen_key_eer",
    "recomputed_ctm_stolen_key_eer",
    "unknown_key_eer",
    "revocation",
    "bit_flip_vs_R0",
    "high_conf_bit_flip_020_vs_R0",
    "d4_selected_bit_flip_vs_R0",
    "d4_selected_high_conf_flip_vs_R0",
    "safe_feasible",
    "deploy_feasible",
    "near_deploy_candidate",
    "safe_frontier_candidate",
    "tradeoff_candidate",
    "structural_drift_status",
    "candidate_status",
    "notes",
]


def _fmt(value: Any, digits: int = 6) -> str:
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return "NaN"
        return f"{float(value):.{digits}f}"
    return str(value)


def write_stage_summary(rows: list[dict[str, Any]]) -> tuple[str, str]:
    csv_path = RESULTS_DIR / "stageB_refine_tail_v2_summary.csv"
    json_path = RESULTS_DIR / "stageB_refine_tail_v2_summary.json"
    write_csv(csv_path, rows, SUMMARY_COLUMNS)
    write_json(
        json_path,
        {
            "generated_utc": now_utc_iso(),
            "num_rows": len(rows),
            "rows": rows,
        },
    )
    return str(csv_path), str(json_path)


def build_report_text(
    *,
    input_audit: dict[str, Any],
    gate_checks: dict[str, Any],
    interpolation_rows: list[dict[str, Any]],
    microtrain_rows: list[dict[str, Any]],
    decision_report: dict[str, Any],
    best_candidate: dict[str, Any] | None,
) -> str:
    def _rows_to_lines(rows: list[dict[str, Any]]) -> str:
        if not rows:
            return "- none"
        lines = []
        for row in rows:
            lines.append(
                f"- {row['group_name']}[{row['checkpoint_tag']}]: "
                f"gate={_fmt(row.get('full1024_gate_eer'))}, "
                f"allpairs={_fmt(row.get('allpairs_eer'))}, "
                f"overlap={_fmt(row.get('overlap_proxy'))}, "
                f"frozenCTM={_fmt(row.get('frozen_ctm_stolen_key_eer'))}, "
                f"unknown={_fmt(row.get('unknown_key_eer'))}, "
                f"revocation={_fmt(row.get('revocation'))}, "
                f"bitflip={_fmt(row.get('bit_flip_vs_R0'))}, "
                f"status={row.get('candidate_status')}"
            )
        return "\n".join(lines)

    best_text = (
        f"group={best_candidate.get('group_name')}, tag={best_candidate.get('checkpoint_tag')}, "
        f"status={best_candidate.get('candidate_status')}, frozenCTM={_fmt(best_candidate.get('frozen_ctm_stolen_key_eer'))}, "
        f"overlap={_fmt(best_candidate.get('overlap_proxy'))}, bitflip={_fmt(best_candidate.get('bit_flip_vs_R0'))}"
        if best_candidate
        else "none"
    )

    return f"""# StageB-Refine-Tail-v2 Report

## 1. 目的

本阶段只在 FreezeBN 与 Rank+Imp 两个已知 tradeoff 点之间做小范围 checkpoint interpolation 和极弱 tail 微调，不做大规模训练，也不引入强 embedding 后处理。

## 2. 输入与门禁

- R0 reproduced: {decision_report['r0_reproduced']}
- A_eval reproduced: {decision_report['a_eval_reproduced']}
- B_eval reproduced: {decision_report['b_eval_reproduced']}
- interpolation skipped missing B: {decision_report.get('interpolation_skipped_missing_B', False)}
- selected A checkpoint: {input_audit.get('a_checkpoint_selection', {}).get('selected_checkpoint_path')}
- selected B checkpoint: {input_audit.get('b_checkpoint_selection', {}).get('selected_checkpoint_path')}

## 3. Checkpoint Interpolation

{_rows_to_lines(interpolation_rows)}

本轮 interpolation {'出现了' if decision_report['near_deploy_candidate_available'] or decision_report['deploy_candidate_available'] else '没有出现'} deploy/near-deploy 候选。

## 4. Ultra-light Tail Micro-training

{_rows_to_lines(microtrain_rows)}

## 5. Pareto V1.1 Guardrail Evaluation

- deploy_candidate_available={decision_report['deploy_candidate_available']}
- near_deploy_candidate_available={decision_report['near_deploy_candidate_available']}
- safe_frontier_candidate_available={decision_report['safe_frontier_candidate_available']}

## 6. Best Candidate

- {best_text}

## 7. Tradeoff Analysis

当前结果仍需围绕三个方向理解：一是是否保住较低的 frozen CTM stolen-key EER；二是是否继续维持 Rank+Imp 方向上更好的 overlap；三是是否引入新的 bit flip 或 unknown 风险。若某个点只在其中一个方向改善，而另一个方向回退，它就更适合作为 tradeoff 证据，而不是最终 deploy 候选。

## 8. 下一步建议

{decision_report['recommendation_text']}

## 9. 结论

{
    '已经找到 deploy candidate，可进入更小规模 StageC 验证。'
    if decision_report['deploy_candidate_available']
    else (
        '尚未找到 deploy candidate，但存在 near-deploy 候选，可考虑极小范围 Tail-v3 微调。'
        if decision_report['near_deploy_candidate_available']
        else '尚未找到 deploy 或 near-deploy 候选，建议停止继续 tail refine，并将结果写成 Pareto tradeoff 结论。'
    )
}
"""


def write_report(
    *,
    input_audit: dict[str, Any],
    gate_checks: dict[str, Any],
    interpolation_rows: list[dict[str, Any]],
    microtrain_rows: list[dict[str, Any]],
    decision_report: dict[str, Any],
    best_candidate: dict[str, Any] | None,
) -> str:
    report_path = REPORTS_DIR / "stageB_refine_tail_v2_report.md"
    write_text(
        report_path,
        build_report_text(
            input_audit=input_audit,
            gate_checks=gate_checks,
            interpolation_rows=interpolation_rows,
            microtrain_rows=microtrain_rows,
            decision_report=decision_report,
            best_candidate=best_candidate,
        ),
    )
    return str(report_path)
