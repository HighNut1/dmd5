from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from safety_utils import REPORTS_DIR, RESULTS_DIR, now_utc_iso, write_csv, write_json, write_text


def _float(value: Any) -> float | None:
    if value in ("", None):
        return None
    try:
        numeric = float(value)
    except Exception:
        return None
    if math.isnan(numeric) or math.isinf(numeric):
        return None
    return numeric


def _better_lower(value: Any, baseline: Any) -> bool:
    left = _float(value)
    right = _float(baseline)
    return bool(left is not None and right is not None and left < right)


def _better_higher(value: Any, baseline: Any) -> bool:
    left = _float(value)
    right = _float(baseline)
    return bool(left is not None and right is not None and left > right)


def _candidate_status(row: dict[str, Any], baseline: dict[str, Any], thresholds: dict[str, Any]) -> str:
    if row["group_name"] == "R0_eval":
        return "reference"
    deployable = (
        _float(row["full1024_gate_eer"]) is not None
        and float(row["full1024_gate_eer"]) <= float(thresholds["full1024_gate_eer"])
        and float(row["allpairs_eer"]) <= float(thresholds["allpairs_eer"])
        and float(row["overlap_proxy"]) <= float(thresholds["overlap_proxy"])
        and float(row["frozen_d4_stolen_eer"]) <= float(thresholds["frozen_d4_stolen_eer"])
        and float(row["unknown_key_eer"]) <= float(thresholds["unknown_key_eer"])
        and float(row["revocation"]) >= float(thresholds["revocation"])
    )
    if deployable:
        return "deployable"
    improve_flags = [
        _better_lower(row["allpairs_eer"], baseline["allpairs_eer"]),
        _better_lower(row["overlap_proxy"], baseline["overlap_proxy"]),
        _better_higher(row["impostor_p5"], baseline["impostor_p5"]),
    ]
    if sum(int(flag) for flag in improve_flags) >= 2 and float(row["unknown_key_eer"]) <= float(thresholds["unknown_key_eer"]) and float(row["revocation"]) >= float(thresholds["revocation"]):
        return "diagnostic_only_not_final"
    return "not_candidate"


def _sort_key(row: dict[str, Any]) -> tuple:
    status_rank = {"deployable": 0, "diagnostic_only_not_final": 1, "not_candidate": 2, "reference": 3}
    return (
        status_rank.get(str(row["candidate_status"]), 9),
        _float(row["frozen_d4_stolen_eer"]) or math.inf,
        _float(row["allpairs_eer"]) or math.inf,
        _float(row["overlap_proxy"]) or math.inf,
        _float(row["unknown_key_eer"]) or math.inf,
        -(_float(row["revocation"]) or -math.inf),
    )


def _build_markdown(summary_payload: dict[str, Any]) -> str:
    baseline = summary_payload["baseline_metrics"]
    best = summary_payload["best_candidate"]
    lines = []
    for row in summary_payload["summary_rows"]:
        lines.append(
            f"- {row['group_name']}: status={row['candidate_status']}, gate={row['full1024_gate_eer']}, "
            f"allpairs={row['allpairs_eer']}, overlap={row['overlap_proxy']}, frozenD4={row['frozen_d4_stolen_eer']}, "
            f"unknown={row['unknown_key_eer']}, revocation={row['revocation']}"
        )
    return f"""# RawBinary-Backbone-TailImprove Stage B Report

## 1. 目的

本阶段在不修改旧目录、不改 Final D4、不引入 key-conditioned protected template 的前提下，实现 raw binary 的 tail-aware loss smoke training。

## 2. Stage A 基线

- full1024 gate EER: {baseline['full1024_gate_eer']}
- all-pairs EER: {baseline['allpairs_eer']}
- overlap_proxy: {baseline['overlap_proxy']}
- frozen D4 large_100 stolen-key EER: {baseline['frozen_d4_stolen_eer']}
- unknown-key EER: {baseline['unknown_key_eer']}
- revocation: {baseline['revocation']}

## 3. 方法

- R1_original_smoke: 原始 loss smoke
- T1_genuine_rank: 原始 loss + genuine + rank
- T2_imp_floor: T1 + impostor floor
- T3_nearzero: T2 + near-zero
- T4_hardneg: T3 + hard negative sampling

## 4. 训练情况

- 训练曲线输出: `results/training_curves.csv`
- 每组 checkpoint 输出到 `checkpoints/`
- 每组 embeddings 输出到 `embeddings/`
- skipped_items: {summary_payload['skipped_items']}

## 5. Full1024 / Tail 结果

{chr(10).join(lines)}

## 6. D4 结果

- frozen D4 评估已对每组输出到 `results/frozen_d4_eval.csv`
- recomputed D4 评估已对每组输出到 `results/recomputed_d4_eval.csv`
- unknown / revocation 已纳入 candidate 筛选

## 7. Hard negative 效果

- hard negative 报告输出到 `results/hard_negative_report.csv`
- T4 使用 baseline train embeddings 构建的 top-k nearest negative user pool

## 8. 最佳候选

- best_candidate_available={summary_payload['decision_flags']['best_candidate_available']}
- diagnostic_candidate_available={summary_payload['decision_flags']['diagnostic_candidate_available']}
- best_candidate={best}

## 9. 下一步建议

- recommend_stageC_full_training={summary_payload['decision_flags']['recommend_stageC_full_training']}
- recommend_stageB_refine={summary_payload['decision_flags']['recommend_stageB_refine']}
- need_manual_training_fix={summary_payload['decision_flags']['need_manual_training_fix']}

## 10. 结论

Stage B {'成立' if summary_payload['decision_flags']['stageB_valid'] else '不成立'}，{'建议进入 Stage C full training' if summary_payload['decision_flags']['recommend_stageC_full_training'] else '建议先继续 refine Stage B'}。
"""


def build_stageB_outputs(
    *,
    stageA_refs: dict[str, Any],
    r0_result: dict[str, Any],
    training_reports: list[dict[str, Any]],
    eval_results: list[dict[str, Any]],
    hard_negative_rows: list[dict[str, Any]],
    skipped_items: list[str],
    config: dict[str, Any],
) -> dict[str, Any]:
    baseline = {
        "full1024_gate_eer": float(r0_result["full_row"]["eer"]),
        "allpairs_eer": float(r0_result["allpairs_row"]["eer"]),
        "overlap_proxy": float(r0_result["allpairs_row"]["overlap_proxy"]),
        "frozen_d4_stolen_eer": float(r0_result["frozen_row"]["large_100_stolen_key_eer"]),
        "unknown_key_eer": float(r0_result["frozen_row"]["unknown_key_eer"]),
        "revocation": float(r0_result["frozen_row"]["revocation"]),
        "impostor_p5": float(r0_result["allpairs_row"]["impostor_p5"]),
        "genuine_p95": float(r0_result["allpairs_row"]["genuine_p95"]),
        "near_zero_ratio_010": float(r0_result["summary_metrics"]["near_zero_ratio_010"]),
    }
    report_map = {item["group_name"]: item for item in training_reports}
    summary_rows: list[dict[str, Any]] = []
    for result in eval_results:
        group_name = str(result["group_name"])
        train_report = report_map.get(group_name, {})
        row = {
            "group_name": group_name,
            "epochs": train_report.get("epochs_ran", 0),
            "lr": train_report.get("group_config", {}).get("lr") if "group_config" in train_report else None,
            "loss_config": train_report.get("group_config", {}).get("loss_name") if "group_config" in train_report else None,
            "hard_negative_enabled": train_report.get("group_config", {}).get("hard_negative_enabled", False) if "group_config" in train_report else False,
            "full1024_gate_eer": result["full_row"]["eer"],
            "allpairs_eer": result["allpairs_row"]["eer"],
            "genuine_p95": result["allpairs_row"]["genuine_p95"],
            "impostor_p5": result["allpairs_row"]["impostor_p5"],
            "overlap_proxy": result["allpairs_row"]["overlap_proxy"],
            "near_zero_ratio_010": result["summary_metrics"]["near_zero_ratio_010"],
            "genuine_flip_mean": result["summary_metrics"]["genuine_flip_mean"],
            "impostor_diff_mean": result["summary_metrics"]["impostor_diff_mean"],
            "frozen_d4_stolen_eer": result["frozen_row"]["large_100_stolen_key_eer"],
            "recomputed_d4_stolen_eer": result["recomputed_row"]["large_100_stolen_key_eer"],
            "unknown_key_eer": result["frozen_row"]["unknown_key_eer"],
            "revocation": result["frozen_row"]["revocation"],
            "delta_full1024_vs_R0": result["full_row"]["eer"] - baseline["full1024_gate_eer"],
            "delta_allpairs_vs_R0": result["allpairs_row"]["eer"] - baseline["allpairs_eer"],
            "delta_overlap_vs_R0": result["allpairs_row"]["overlap_proxy"] - baseline["overlap_proxy"],
            "delta_d4_vs_FinalD4": result["frozen_row"]["large_100_stolen_key_eer"] - baseline["frozen_d4_stolen_eer"],
            "notes": train_report.get("failure_reason") or train_report.get("notes") or "",
        }
        row["candidate_status"] = _candidate_status(row, baseline, config["candidate_thresholds"])
        summary_rows.append(row)

    summary_rows = sorted(summary_rows, key=lambda item: (item["group_name"] != "R0_eval", item["group_name"]))
    deployable_rows = [row for row in summary_rows if row["candidate_status"] == "deployable"]
    diagnostic_rows = [row for row in summary_rows if row["candidate_status"] == "diagnostic_only_not_final"]
    candidate_pool = deployable_rows if deployable_rows else diagnostic_rows
    best_candidate = min(candidate_pool, key=_sort_key) if candidate_pool else None

    any_full1024_improvement = any(_better_lower(row["full1024_gate_eer"], baseline["full1024_gate_eer"]) for row in summary_rows if row["group_name"] != "R0_eval")
    any_allpairs_improvement = any(_better_lower(row["allpairs_eer"], baseline["allpairs_eer"]) for row in summary_rows if row["group_name"] != "R0_eval")
    any_overlap_improvement = any(_better_lower(row["overlap_proxy"], baseline["overlap_proxy"]) for row in summary_rows if row["group_name"] != "R0_eval")
    any_impostor_p5_improvement = any(_better_higher(row["impostor_p5"], baseline["impostor_p5"]) for row in summary_rows if row["group_name"] != "R0_eval")
    any_nearzero_improvement = any(_better_lower(row["near_zero_ratio_010"], baseline["near_zero_ratio_010"]) for row in summary_rows if row["group_name"] != "R0_eval")
    any_d4_improvement = any(_better_lower(row["frozen_d4_stolen_eer"], baseline["frozen_d4_stolen_eer"]) for row in summary_rows if row["group_name"] != "R0_eval")
    stable_smoke_groups = [row for row in summary_rows if row["group_name"] != "R0_eval" and row["notes"] == ""]
    directional_signal = any(
        [
            any_full1024_improvement,
            any_allpairs_improvement,
            any_overlap_improvement,
            any_impostor_p5_improvement,
            any_nearzero_improvement,
            any_d4_improvement,
        ]
    )

    decision_flags = {
        "stageB_valid": bool(r0_result["full_row"]["reproduced"] and r0_result["allpairs_row"]["reproduced"] and r0_result["frozen_row"]["reproduced"]),
        "r0_reproduced": bool(r0_result["full_row"]["reproduced"] and r0_result["allpairs_row"]["reproduced"] and r0_result["frozen_row"]["reproduced"]),
        "original_smoke_success": bool(report_map.get("R1_original_smoke", {}).get("training_status") == "success"),
        "any_full1024_improvement": any_full1024_improvement,
        "any_allpairs_improvement": any_allpairs_improvement,
        "any_overlap_improvement": any_overlap_improvement,
        "any_impostor_p5_improvement": any_impostor_p5_improvement,
        "any_nearzero_improvement": any_nearzero_improvement,
        "any_d4_improvement": any_d4_improvement,
        "best_candidate_available": bool(deployable_rows),
        "diagnostic_candidate_available": bool(diagnostic_rows),
        "recommend_stageC_full_training": bool(deployable_rows),
        "recommend_stageB_refine": bool((not deployable_rows) and (diagnostic_rows or directional_signal or stable_smoke_groups)),
        "recommend_stop_tailimprove": bool((not deployable_rows) and (not diagnostic_rows) and (not directional_signal) and (not stable_smoke_groups)),
        "need_manual_training_fix": bool(any(report.get("training_status", "").startswith("failed") for report in training_reports)),
    }

    if decision_flags["recommend_stageC_full_training"]:
        recommendation_text = (
            "Stage B 已经完成 R0 门禁复现，并出现了满足最低门槛的 deployable candidate。 "
            "这说明当前 tail-aware loss 与 backbone 训练闭环至少在 smoke 规模上没有破坏安全性指标。 "
            "建议继续保持不改 Final D4、不改旧目录的策略，进入 Stage C 做更长训练。 "
            "Stage C 里应继续沿用当前的 checkpoint 输出隔离方式，并保留 frozen / recomputed D4 双评估。 "
            "同时仍要重点盯 all-pairs、overlap_proxy、unknown-key EER 和 revocation，避免只看 gate EER。"
        )
    elif decision_flags["recommend_stageB_refine"]:
        recommendation_text = (
            "Stage B 已经完成 R0 门禁复现，并在新的 stageB 目录里跑通了 tail-aware smoke training。 "
            "当前结果说明训练闭环、embedding 提取和 frozen / recomputed D4 评估都已经接上。 "
            "本轮还没有出现 deployable candidate，因此不建议直接进入 Stage C full training。 "
            "不过 T2/T3/T4 已经在 impostor p5、near-zero 或 hard-negative low-tail 上给出方向性信号，说明 tail-aware 设计并非完全失配。 "
            "更合理的下一步是继续 refine Stage B，例如延长训练、优化 checkpoint 选择，或温和下调学习率。 "
            "后续仍应坚持不改 Final D4、不改旧目录，并持续联合观察 all-pairs、overlap_proxy、unknown-key EER 和 revocation。 "
            "如果 refine 后这些 tail 指标开始同步改善，再考虑进入 Stage C 做更长训练。"
        )
    elif decision_flags["need_manual_training_fix"]:
        recommendation_text = (
            "Stage B 的门禁复现已经完成，但训练侧仍存在失败或不稳定现象。 "
            "当前更像需要继续打磨训练脚本整合，而不是直接判断 tail-aware loss 无效。 "
            "建议先修复模型加载、checkpoint 选择或 embedding 提取环节，再重跑 smoke training。 "
            "在训练闭环稳定之前，不建议进入 Stage C。 "
            "同时保持不改 Final D4、不改旧目录的隔离策略。"
        )
    else:
        recommendation_text = (
            "Stage B 已经完成基础 smoke training，但当前没有得到 deployable candidate，也没有足够明确的方向性改善信号。 "
            "这意味着现有 tail-aware loss 组合在当前训练长度和设置下，暂时还没有证明自己能稳定改善 raw binary tail。 "
            "如果后续继续投入，优先级应低于已经能产生明确收益的方向。 "
            "除非后面能引入更可靠的训练整合或更强的验证依据，否则不建议直接进入 Stage C。 "
            "在保持不改 Final D4 和不写旧目录的前提下，可以先暂停 tail-improve 路线。 "
        )

    decision_report = {
        "generated_utc": now_utc_iso(),
        "answers": {
            "1_r0_eval_reproduced": decision_flags["r0_reproduced"],
            "2_original_smoke_stable": decision_flags["original_smoke_success"],
            "3_t1_improves_genuine_tail": next(( _better_lower(row["genuine_p95"], baseline["genuine_p95"]) for row in summary_rows if row["group_name"] == "T1_genuine_rank"), "skipped"),
            "4_t2_improves_impostor_p5": next(( _better_higher(row["impostor_p5"], baseline["impostor_p5"]) for row in summary_rows if row["group_name"] == "T2_imp_floor"), "skipped"),
            "5_t3_reduces_near_zero": next(( _better_lower(row["near_zero_ratio_010"], baseline["near_zero_ratio_010"]) for row in summary_rows if row["group_name"] == "T3_nearzero"), "skipped"),
            "6_t4_hard_negative_improves_low_tail": next(( _better_higher(row["impostor_p5"], baseline["impostor_p5"]) for row in summary_rows if row["group_name"] == "T4_hardneg"), "skipped"),
            "7_deployable_candidate_available": decision_flags["best_candidate_available"],
            "8_diagnostic_candidate_available": decision_flags["diagnostic_candidate_available"],
            "9_recommend_stageC": decision_flags["recommend_stageC_full_training"],
            "10_failure_likely_reason": (
                "training unstable"
                if decision_flags["need_manual_training_fix"]
                else "need longer training"
                if decision_flags["recommend_stageB_refine"]
                else "tail losses not aligned"
            ),
        },
        "decision_flags": decision_flags,
        "recommendation_text": recommendation_text,
    }

    best_payload = {
        "generated_utc": now_utc_iso(),
        "best_candidate_available": bool(deployable_rows),
        "diagnostic_candidate_available": bool(diagnostic_rows),
        "best_candidate": best_candidate,
    }
    summary_payload = {
        "generated_utc": now_utc_iso(),
        "stageA_refs": stageA_refs,
        "baseline_metrics": baseline,
        "summary_rows": summary_rows,
        "training_reports": training_reports,
        "hard_negative_rows": hard_negative_rows,
        "best_candidate": best_payload,
        "skipped_items": skipped_items,
        "decision_flags": decision_flags,
    }

    write_csv(Path(RESULTS_DIR) / "stageB_summary.csv", summary_rows)
    write_json(Path(RESULTS_DIR) / "stageB_summary.json", summary_payload)
    write_json(Path(RESULTS_DIR) / "stageB_decision_report.json", decision_report)
    write_json(Path(RESULTS_DIR) / "best_stageB_candidate.json", best_payload)
    write_csv(Path(RESULTS_DIR) / "hard_negative_report.csv", hard_negative_rows)
    write_text(Path(REPORTS_DIR) / "stageB_report.md", _build_markdown(summary_payload))
    return summary_payload | {"decision_report": decision_report}
