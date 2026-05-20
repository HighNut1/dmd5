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


def _candidate_status(row: dict[str, Any], thresholds: dict[str, Any]) -> str:
    if row["group_name"] == "R0_eval":
        return "reference"
    if row["group_name"] == "Z0_aligned_no_train":
        return "aligned_gate_pass" if bool(row.get("z0_reproduced", False)) else "aligned_gate_fail"
    if row.get("skipped", False):
        return "skipped"
    gate = _float(row.get("full1024_gate_eer"))
    allpairs = _float(row.get("allpairs_eer"))
    overlap = _float(row.get("overlap_proxy"))
    d4 = _float(row.get("frozen_d4_stolen_eer"))
    unknown = _float(row.get("unknown_key_eer"))
    rev = _float(row.get("revocation"))
    bit_flip = _float(row.get("bit_flip_vs_R0"))
    high_conf_flip = _float(row.get("high_conf_bit_flip_020_vs_R0"))
    if None in (gate, d4, unknown, rev, bit_flip):
        return "not_candidate"
    deploy_ok = bool(
        gate <= float(thresholds["deploy"]["full1024_gate_eer"])
        and (allpairs is not None and allpairs <= float(thresholds["deploy"]["allpairs_eer"]))
        and (overlap is not None and overlap <= float(thresholds["deploy"]["overlap_proxy"]))
        and d4 <= float(thresholds["deploy"]["frozen_d4_stolen_eer"])
        and unknown <= float(thresholds["deploy"]["unknown_key_eer"])
        and rev >= float(thresholds["deploy"]["revocation"])
    )
    if deploy_ok:
        return "deploy_candidate"
    tail_ready_ok = bool(
        gate <= float(thresholds["tail_ready"]["full1024_gate_eer"])
        and d4 <= float(thresholds["tail_ready"]["frozen_d4_stolen_eer"])
        and unknown <= float(thresholds["tail_ready"]["unknown_key_eer"])
        and rev >= float(thresholds["tail_ready"]["revocation"])
        and bit_flip <= float(thresholds["tail_ready"]["bit_flip_vs_R0"])
    )
    if tail_ready_ok:
        return "tail_ready_candidate"
    stable_ok = bool(
        gate <= float(thresholds["stable"]["full1024_gate_eer"])
        and d4 <= float(thresholds["stable"]["frozen_d4_stolen_eer"])
        and unknown <= float(thresholds["stable"]["unknown_key_eer"])
        and rev >= float(thresholds["stable"]["revocation"])
        and bit_flip <= float(thresholds["stable"]["bit_flip_vs_R0"])
        and high_conf_flip is not None
        and high_conf_flip <= float(thresholds["stable"]["high_conf_bit_flip_020_vs_R0"])
    )
    if stable_ok:
        return "stable_candidate"
    return "not_candidate"


def _sort_key(row: dict[str, Any]) -> tuple:
    rank = {
        "deploy_candidate": 0,
        "tail_ready_candidate": 1,
        "stable_candidate": 2,
        "not_candidate": 3,
        "aligned_gate_fail": 4,
        "aligned_gate_pass": 5,
        "skipped": 6,
        "reference": 7,
    }
    return (
        rank.get(str(row["candidate_status"]), 9),
        _float(row.get("frozen_d4_stolen_eer")) or math.inf,
        _float(row.get("full1024_gate_eer")) or math.inf,
        _float(row.get("unknown_key_eer")) or math.inf,
        -(_float(row.get("revocation")) or -math.inf),
        _float(row.get("bit_flip_vs_R0")) or math.inf,
        _float(row.get("overlap_proxy")) or math.inf,
    )


def _row_by_name(rows: list[dict[str, Any]], group_name: str) -> dict[str, Any] | None:
    for row in rows:
        if row["group_name"] == group_name and row["checkpoint_tag"] == "last":
            return row
    return None


def _build_markdown(summary_payload: dict[str, Any], aligned_candidate: dict[str, Any]) -> str:
    rows = summary_payload["summary_rows"]
    row_lines = []
    for row in rows:
        row_lines.append(
            f"- {row['group_name']}[{row['checkpoint_tag']}]: status={row['candidate_status']}, gate={row.get('full1024_gate_eer')}, "
            f"allpairs={row.get('allpairs_eer')}, frozenD4={row.get('frozen_d4_stolen_eer')}, unknown={row.get('unknown_key_eer')}, "
            f"revocation={row.get('revocation')}, bit_flip={row.get('bit_flip_vs_R0')}"
        )
    best = summary_payload["best_candidate"]
    return f"""# StageB-Refine-v2 Report

## 1. 目的

本阶段基于 LoaderAlign 找到的 aligned checkpoint，重新验证 fine-tune stability；不改 Final D4，不写旧目录。

## 2. Aligned Checkpoint

- checkpoint: {aligned_candidate.get('best_checkpoint_path')}
- loader: {aligned_candidate.get('best_loader_name')}
- extractor: {aligned_candidate.get('best_extractor_variant')}
- loader-align reproduced gate={aligned_candidate.get('full1024_gate_eer')}, allpairs={aligned_candidate.get('allpairs_eer')}, frozenD4={aligned_candidate.get('frozen_d4_eer')}

## 3. Z0 门禁

- R0 reproduced: {summary_payload['decision_flags']['r0_reproduced']}
- Z0_aligned_no_train reproduced: {summary_payload['decision_flags']['z0_aligned_reproduced']}
- aligned loader ok: {summary_payload['decision_flags']['aligned_loader_ok']}

## 4. Original-loss 微调

{chr(10).join(row_lines)}

## 5. Preservation 结果

- preserve_helped={summary_payload['decision_flags']['preserve_helped']}
- sign_preserve_helped={summary_payload['decision_flags']['sign_preserve_helped']}

## 6. Light-tail 结果

- light_tail_helped={summary_payload['decision_flags']['light_tail_helped']}

## 7. Candidate

- stable_candidate_available={summary_payload['decision_flags']['stable_candidate_available']}
- tail_ready_candidate_available={summary_payload['decision_flags']['tail_ready_candidate_available']}
- deploy_candidate_available={summary_payload['decision_flags']['deploy_candidate_available']}
- best_candidate={best}

## 8. 下一步建议

- recommend_stageB_refine_tail={summary_payload['decision_flags']['recommend_stageB_refine_tail']}
- recommend_stageC_small_full_training={summary_payload['decision_flags']['recommend_stageC_small_full_training']}
- recommend_back_to_loader_align={summary_payload['decision_flags']['recommend_back_to_loader_align']}
- need_training_stability_fix={summary_payload['decision_flags']['need_training_stability_fix']}

## 9. 结论

{'可以在 aligned checkpoint 基础上继续推进下一阶段。' if summary_payload['decision_flags']['stageB_refine_v2_valid'] and summary_payload['decision_flags']['stable_candidate_available'] else '当前仍应把重点放在门禁或稳定性修复上。'}
"""


def build_stageB_refine_outputs(
    *,
    config: dict[str, Any],
    stageA_refs: dict[str, Any],
    stageB_refs: dict[str, Any],
    stageB_refine_refs: dict[str, Any],
    stageB_loader_align_refs: dict[str, Any],
    r0_result: dict[str, Any],
    z0_result: dict[str, Any] | None,
    z0_reproduced: bool,
    training_reports: list[dict[str, Any]],
    eval_results: list[dict[str, Any]],
    drift_rows: list[dict[str, Any]],
    checkpoint_trace_rows: list[dict[str, Any]],
    skipped_items: list[str],
) -> dict[str, Any]:
    thresholds = config["candidate_thresholds"]
    eval_map = {(item["group_name"], item["checkpoint_tag"]): item for item in eval_results}
    drift_map = {(row["group_name"], row["checkpoint_tag"], row["split"]): row for row in drift_rows}
    report_map = {item["group_name"]: item for item in training_reports}

    rows: list[dict[str, Any]] = []
    ordered_groups = [("R0_eval", "baseline"), ("Z0_aligned_no_train", "no_train")]
    for group_cfg in config["groups"]:
        ordered_groups.append((str(group_cfg["group_name"]), "last"))

    for group_name, checkpoint_tag in ordered_groups:
        result = eval_map.get((group_name, checkpoint_tag))
        report = report_map.get(group_name, {})
        drift = drift_map.get((group_name, checkpoint_tag, "test"), {})
        row = {
            "group_name": group_name,
            "checkpoint_tag": checkpoint_tag,
            "lr": report.get("group_config", {}).get("lr"),
            "beta_mode": report.get("group_config", {}).get("beta_mode", "fixed"),
            "freeze_mode": report.get("freeze_mode", report.get("group_config", {}).get("freeze_mode", "none")),
            "bn_eval_mode": report.get("bn_eval_mode", report.get("group_config", {}).get("bn_eval_mode", False)),
            "num_trainable_params": report.get("num_trainable_params"),
            "loss_config": report.get("group_config", {}).get("loss_config"),
            "hard_negative": bool(report.get("group_config", {}).get("hard_negative_enabled", False)),
            "full1024_gate_eer": result["full_row"]["eer"] if result else None,
            "allpairs_eer": result["allpairs_row"]["eer"] if result else None,
            "genuine_p95": result["allpairs_row"]["genuine_p95"] if result else None,
            "impostor_p5": result["allpairs_row"]["impostor_p5"] if result else None,
            "overlap_proxy": result["allpairs_row"]["overlap_proxy"] if result else None,
            "frozen_d4_stolen_eer": result["frozen_row"]["large_100_stolen_key_eer"] if result else None,
            "recomputed_d4_stolen_eer": result["recomputed_row"]["large_100_stolen_key_eer"] if result else None,
            "unknown_key_eer": result["frozen_row"]["unknown_key_eer"] if result else None,
            "revocation": result["frozen_row"]["revocation"] if result else None,
            "z_cosine_mean_vs_R0": drift.get("z_cosine_mean_vs_R0"),
            "bit_flip_vs_R0": drift.get("bit_flip_vs_R0"),
            "high_conf_bit_flip_010_vs_R0": drift.get("high_conf_bit_flip_010_vs_R0"),
            "high_conf_bit_flip_020_vs_R0": drift.get("high_conf_bit_flip_020_vs_R0"),
            "near_zero_ratio_010": drift.get("near_zero_ratio_010"),
            "abs_z_mean_ratio_vs_R0": drift.get("abs_z_mean_ratio_vs_R0"),
            "z_std_ratio_vs_R0": drift.get("z_std_ratio_vs_R0"),
            "delta_gate_vs_R0": None if not result else float(result["full_row"]["eer"]) - float(r0_result["full_row"]["eer"]),
            "delta_d4_vs_FinalD4": None if not result else float(result["frozen_row"]["large_100_stolen_key_eer"]) - float(r0_result["frozen_row"]["large_100_stolen_key_eer"]),
            "notes": report.get("failure_reason") or report.get("notes") or "",
            "skipped": bool(not result and group_name not in {"R0_eval", "Z0_aligned_no_train"}),
            "z0_reproduced": bool(z0_reproduced) if group_name == "Z0_aligned_no_train" else None,
        }
        row["candidate_status"] = _candidate_status(row, thresholds)
        rows.append(row)

    stable_rows = [row for row in rows if row["candidate_status"] == "stable_candidate"]
    tail_ready_rows = [row for row in rows if row["candidate_status"] == "tail_ready_candidate"]
    deploy_rows = [row for row in rows if row["candidate_status"] == "deploy_candidate"]
    candidate_pool = deploy_rows or tail_ready_rows or stable_rows
    best_candidate = min(candidate_pool, key=_sort_key) if candidate_pool else None

    s1 = _row_by_name(rows, "S1_original_20b_lr1e7")
    s2 = _row_by_name(rows, "S2_original_50b_lr1e7")
    s4 = _row_by_name(rows, "S4_freeze_bn_50b")
    s5 = _row_by_name(rows, "S5_freeze_backbone_50b")
    p3 = _row_by_name(rows, "P3_sign_preserve")
    t2 = _row_by_name(rows, "T2_imp_light")
    best_original = min(
        [row for row in (s1, s2, s4, s5) if row and _float(row.get("bit_flip_vs_R0")) is not None],
        key=lambda item: _float(item["bit_flip_vs_R0"]) or math.inf,
        default=None,
    )

    preserve_helped = bool(
        p3
        and best_original
        and (_float(p3.get("bit_flip_vs_R0")) or math.inf) < (_float(best_original.get("bit_flip_vs_R0")) or math.inf)
    )
    sign_preserve_helped = preserve_helped
    light_tail_helped = bool(
        t2
        and p3
        and (_float(t2.get("allpairs_eer")) or math.inf) <= (_float(p3.get("allpairs_eer")) or math.inf)
        and (_float(t2.get("overlap_proxy")) or math.inf) <= (_float(p3.get("overlap_proxy")) or math.inf)
        and (_float(t2.get("frozen_d4_stolen_eer")) or math.inf) <= max((_float(p3.get("frozen_d4_stolen_eer")) or math.inf), 0.0745)
        and (_float(t2.get("unknown_key_eer")) or math.inf) <= 0.001
        and (_float(t2.get("revocation")) or -math.inf) >= 0.396
    )

    decision_flags = {
        "stageB_refine_v2_valid": bool(z0_reproduced and r0_result["full_row"]["reproduced"]),
        "r0_reproduced": bool(r0_result["full_row"]["reproduced"] and r0_result["allpairs_row"]["reproduced"] and r0_result["frozen_row"]["reproduced"] and r0_result["recomputed_row"]["reproduced"]),
        "z0_aligned_reproduced": bool(z0_reproduced),
        "aligned_loader_ok": bool(z0_reproduced),
        "original_low_lr_stable": bool(best_original and best_original["candidate_status"] in {"stable_candidate", "tail_ready_candidate", "deploy_candidate"}),
        "freeze_bn_helped": bool(s2 and s4 and (_float(s4.get("bit_flip_vs_R0")) or math.inf) < (_float(s2.get("bit_flip_vs_R0")) or math.inf)),
        "freeze_backbone_helped": bool(s2 and s5 and (_float(s5.get("bit_flip_vs_R0")) or math.inf) < (_float(s2.get("bit_flip_vs_R0")) or math.inf)),
        "preserve_helped": preserve_helped,
        "sign_preserve_helped": sign_preserve_helped,
        "light_tail_helped": light_tail_helped,
        "stable_candidate_available": bool(stable_rows or tail_ready_rows or deploy_rows),
        "tail_ready_candidate_available": bool(tail_ready_rows or deploy_rows),
        "deploy_candidate_available": bool(deploy_rows),
        "recommend_stageB_refine_tail": bool(z0_reproduced and (stable_rows or tail_ready_rows) and not deploy_rows),
        "recommend_stageC_small_full_training": bool(deploy_rows),
        "recommend_back_to_loader_align": bool(not z0_reproduced),
        "need_training_stability_fix": bool(z0_reproduced and not (stable_rows or tail_ready_rows or deploy_rows)),
    }

    if not decision_flags["z0_aligned_reproduced"]:
        recommendation_text = (
            "本阶段已经确认 StageB-LoaderAlign 找到了 aligned checkpoint，但当前 Z0_aligned_no_train 仍然没有通过门禁。 "
            "这说明在 StageB-Refine-v2 这条链路里，模型加载、提取口径或者路径顺序仍然存在未闭合的差异。 "
            "在这种情况下继续训练没有诊断价值，因为训练前就已经与 baseline 不一致。 "
            "建议立即回到 LoaderAlign，对当前 loader、teacher/student 初始化和导出 NPZ 内容逐项核对。 "
            "同时应重新检查本目录里使用的 export key 是否确实是 prebinary raw embedding。 "
            "只有当 Z0 稳定复现后，后续的 low-lr、freeze 和 preservation 才能被正确解释。"
        )
    elif decision_flags["recommend_stageC_small_full_training"]:
        recommendation_text = (
            "本阶段已经在 aligned checkpoint 基础上完成了 Z0 门禁，并且出现了满足 deploy 条件的候选。 "
            "这说明当前训练链路已经具备进入更长程小规模 full training 的基础。 "
            "下一步可以进入 StageC small full training，但仍应保留本阶段的 drift、unknown 和 revocation 作为硬门禁。 "
            "建议优先沿用当前最佳候选的 freeze、lr 和 preservation 组合。 "
            "如果后续再加入 tail-aware 项，也应先在 deploy 候选上做非常小步的附加试验。"
        )
    elif decision_flags["recommend_stageB_refine_tail"]:
        recommendation_text = (
            "本阶段已经通过 aligned checkpoint 的 Z0 门禁，并且至少出现了 stable 或 tail-ready 候选。 "
            "这说明当前问题已经从“来源不对齐”转移到“如何在稳定基础上继续恢复 tail 改善”。 "
            "下一步更适合进入 StageB-Refine-Tail，而不是直接做更长的 full training。 "
            "建议以当前最稳的 preservation 组合为底座，再逐步增加轻量 tail loss。 "
            "后续仍要把 frozen D4、unknown-key 和 revocation 当作与 gate EER 同等重要的约束。 "
            "如果 tail loss 一旦破坏高置信符号位，就应立即回退到当前稳定配置。"
        )
    else:
        recommendation_text = (
            "当前已经通过了 aligned checkpoint 的 Z0 门禁，但训练阶段还没有出现满足 stable 条件的候选。 "
            "这说明主要矛盾已经不是 loader，而是微调稳定性本身。 "
            "建议继续围绕更小学习率、freeze 策略和 preservation 权重做修正，而不要扩大搜索范围。 "
            "在 stable candidate 出现之前，不建议进入 StageB-Refine-Tail，也不建议进入 StageC small full training。 "
            "本阶段生成的 drift_metrics 和 checkpoint_eval_trace 可以作为下一轮稳定性修复的硬比较基线。 "
            "尤其要优先降低 bit flip 与 high-confidence sign flip，再观察 gate 和 D4 是否同步回稳。"
        )

    decision_report = {
        "generated_utc": now_utc_iso(),
        "answers": {
            "1_r0_eval_reproduced": decision_flags["r0_reproduced"],
            "2_z0_aligned_no_train_reproduced": decision_flags["z0_aligned_reproduced"],
            "3_aligned_loader_stable": decision_flags["aligned_loader_ok"],
            "4_original_loss_low_lr_stable": decision_flags["original_low_lr_stable"],
            "5_freeze_bn_helped": decision_flags["freeze_bn_helped"],
            "6_freeze_backbone_helped": decision_flags["freeze_backbone_helped"],
            "7_preservation_helped": decision_flags["preserve_helped"],
            "8_sign_preservation_helped": decision_flags["sign_preserve_helped"],
            "9_light_tail_helped_without_breaking_d4": decision_flags["light_tail_helped"],
            "10_stable_candidate_available": decision_flags["stable_candidate_available"],
            "11_tail_ready_candidate_available": decision_flags["tail_ready_candidate_available"],
            "12_deploy_candidate_available": decision_flags["deploy_candidate_available"],
            "13_next_step": (
                "back_to_loader_align"
                if decision_flags["recommend_back_to_loader_align"]
                else "StageC_small_full_training"
                if decision_flags["recommend_stageC_small_full_training"]
                else "StageB_Refine_Tail"
                if decision_flags["recommend_stageB_refine_tail"]
                else "continue_training_stability_fix"
            ),
        },
        "decision_flags": decision_flags,
        "recommendation_text": recommendation_text,
    }

    aligned_candidate = stageB_loader_align_refs["best_aligned_candidate_json"]
    best_payload = {
        "generated_utc": now_utc_iso(),
        "aligned_checkpoint_path": aligned_candidate.get("best_checkpoint_path"),
        "stable_candidate_available": bool(stable_rows or tail_ready_rows or deploy_rows),
        "tail_ready_candidate_available": bool(tail_ready_rows or deploy_rows),
        "deploy_candidate_available": bool(deploy_rows),
        "best_group_name": None if best_candidate is None else best_candidate["group_name"],
        "best_checkpoint_tag": None if best_candidate is None else best_candidate["checkpoint_tag"],
        "candidate_status": None if best_candidate is None else best_candidate["candidate_status"],
        "best_candidate": best_candidate,
    }
    summary_payload = {
        "generated_utc": now_utc_iso(),
        "stageA_refs": stageA_refs,
        "stageB_refs": stageB_refs,
        "stageB_refine_refs": stageB_refine_refs,
        "stageB_loader_align_refs": stageB_loader_align_refs,
        "summary_rows": rows,
        "training_reports": training_reports,
        "skipped_items": skipped_items,
        "checkpoint_trace_rows": checkpoint_trace_rows,
        "best_candidate": best_payload,
        "decision_flags": decision_flags,
    }

    write_csv(Path(RESULTS_DIR) / "stageB_refine_v2_summary.csv", rows)
    write_json(Path(RESULTS_DIR) / "stageB_refine_v2_summary.json", summary_payload)
    write_json(Path(RESULTS_DIR) / "stageB_refine_v2_decision_report.json", decision_report)
    write_json(Path(RESULTS_DIR) / "best_stable_candidate.json", best_payload)
    write_csv(Path(RESULTS_DIR) / "checkpoint_eval_trace.csv", checkpoint_trace_rows)
    write_text(Path(REPORTS_DIR) / "stageB_refine_v2_report.md", _build_markdown(summary_payload, aligned_candidate))
    return summary_payload | {"decision_report": decision_report}
