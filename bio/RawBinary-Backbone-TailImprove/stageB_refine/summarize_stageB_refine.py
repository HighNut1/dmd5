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


def _best_candidate_status(row: dict[str, Any], thresholds: dict[str, Any]) -> str:
    if row["group_name"] == "R0_eval":
        return "reference"
    if row["group_name"] == "Z0_load_extract_no_train" and not bool(row.get("z0_reproduced", False)):
        return "loader_mismatch"
    if row.get("skipped", False):
        return "skipped"
    gate = _float(row.get("full1024_gate_eer"))
    d4 = _float(row.get("frozen_d4_stolen_eer"))
    unknown = _float(row.get("unknown_key_eer"))
    rev = _float(row.get("revocation"))
    bit_flip = _float(row.get("bit_flip_vs_R0"))
    high_conf_flip = _float(row.get("high_conf_bit_flip_020_vs_R0"))
    allpairs = _float(row.get("allpairs_eer"))
    overlap = _float(row.get("overlap_proxy"))
    if None in (gate, d4, unknown, rev, bit_flip, high_conf_flip):
        return "not_candidate"
    deploy_ok = (
        gate <= float(thresholds["deploy"]["full1024_gate_eer"])
        and (allpairs is not None and allpairs <= float(thresholds["deploy"]["allpairs_eer"]))
        and (overlap is not None and overlap <= float(thresholds["deploy"]["overlap_proxy"]))
        and d4 <= float(thresholds["deploy"]["frozen_d4_stolen_eer"])
        and unknown <= float(thresholds["deploy"]["unknown_key_eer"])
        and rev >= float(thresholds["deploy"]["revocation"])
    )
    if deploy_ok:
        return "deploy_candidate"
    strong_ok = (
        gate <= float(thresholds["strong"]["full1024_gate_eer"])
        and d4 <= float(thresholds["strong"]["frozen_d4_stolen_eer"])
        and unknown <= float(thresholds["strong"]["unknown_key_eer"])
        and rev >= float(thresholds["strong"]["revocation"])
        and bit_flip <= float(thresholds["strong"]["bit_flip_vs_R0"])
        and high_conf_flip <= float(thresholds["strong"]["high_conf_bit_flip_020_vs_R0"])
    )
    if strong_ok:
        return "strong_stable_candidate"
    stable_ok = (
        gate <= float(thresholds["stable"]["full1024_gate_eer"])
        and d4 <= float(thresholds["stable"]["frozen_d4_stolen_eer"])
        and unknown <= float(thresholds["stable"]["unknown_key_eer"])
        and rev >= float(thresholds["stable"]["revocation"])
        and bit_flip <= float(thresholds["stable"]["bit_flip_vs_R0"])
        and high_conf_flip <= float(thresholds["stable"]["high_conf_bit_flip_020_vs_R0"])
    )
    if stable_ok:
        return "stable_candidate"
    return "not_candidate"


def _sort_key(row: dict[str, Any]) -> tuple:
    rank = {
        "deploy_candidate": 0,
        "strong_stable_candidate": 1,
        "stable_candidate": 2,
        "not_candidate": 3,
        "loader_mismatch": 4,
        "skipped": 5,
        "reference": 6,
    }
    return (
        rank.get(str(row["candidate_status"]), 9),
        _float(row.get("frozen_d4_stolen_eer")) or math.inf,
        _float(row.get("unknown_key_eer")) or math.inf,
        -(_float(row.get("revocation")) or -math.inf),
        _float(row.get("bit_flip_vs_R0")) or math.inf,
        _float(row.get("full1024_gate_eer")) or math.inf,
    )


def _build_markdown(summary_payload: dict[str, Any]) -> str:
    lines = []
    for row in summary_payload["summary_rows"]:
        lines.append(
            f"- {row['group_name']}[{row['checkpoint_tag']}]: status={row['candidate_status']}, gate={row.get('full1024_gate_eer')}, "
            f"frozenD4={row.get('frozen_d4_stolen_eer')}, unknown={row.get('unknown_key_eer')}, revocation={row.get('revocation')}, "
            f"bit_flip={row.get('bit_flip_vs_R0')}, high_conf_flip020={row.get('high_conf_bit_flip_020_vs_R0')}"
        )
    return f"""# RawBinary-Backbone-TailImprove StageB-Refine Report

## 1. 目的

本阶段聚焦 fine-tuning stability repair，不是最终优化，不改 Final D4，不写旧目录。

## 2. Stage B 失败回顾

- R0 baseline 和 Stage A 一致
- Stage B 的 original / tail-aware fine-tune 一启动就出现 gate、D4、unknown、revocation 明显劣化

## 3. 方法

- low lr + beta fixed=1
- freeze BN
- freeze backbone / hash-only
- teacher preservation / cosine preservation / sign preservation
- 轻量 tail loss 仅作为附加诊断

## 4. Loader / No-train 检查

- Z0_load_extract_no_train: {summary_payload['decision_flags']['z0_no_train_reproduced']}
- loader_export_ok: {summary_payload['decision_flags']['loader_export_ok']}

## 5. Stability 结果

{chr(10).join(lines)}

## 6. Preservation 结果

- preserve_helped={summary_payload['decision_flags']['preserve_helped']}
- sign_preserve_helped={summary_payload['decision_flags']['sign_preserve_helped']}

## 7. Light-tail 结果

- recommend_stageB_refine_tail={summary_payload['decision_flags']['recommend_stageB_refine_tail']}

## 8. 最佳稳定候选

- stable_candidate_available={summary_payload['decision_flags']['stable_candidate_available']}
- strong_stable_candidate_available={summary_payload['decision_flags']['strong_stable_candidate_available']}
- deploy_candidate_available={summary_payload['decision_flags']['deploy_candidate_available']}
- best_candidate={summary_payload['best_candidate']}

## 9. 下一步建议

- recommend_stageC_full_training={summary_payload['decision_flags']['recommend_stageC_full_training']}
- need_manual_loader_fix={summary_payload['decision_flags']['need_manual_loader_fix']}
- need_manual_training_fix={summary_payload['decision_flags']['need_manual_training_fix']}

## 10. 结论

StageB-Refine {'成立' if summary_payload['decision_flags']['stageB_refine_valid'] else '不成立'}。
"""


def build_stageB_refine_outputs(
    *,
    config: dict[str, Any],
    stageA_refs: dict[str, Any],
    stageB_refs: dict[str, Any],
    r0_result: dict[str, Any],
    z0_result: dict[str, Any] | None,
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
    ordered_groups = [("R0_eval", "baseline"), ("Z0_load_extract_no_train", "no_train")]
    for group_cfg in config["groups"]:
        ordered_groups.append((str(group_cfg["group_name"]), "last"))

    for group_name, checkpoint_tag in ordered_groups:
        result = eval_map.get((group_name, checkpoint_tag))
        report = report_map.get(group_name, {})
        drift = drift_map.get((group_name, checkpoint_tag, "test"), {})
        row = {
            "group_name": group_name,
            "checkpoint_tag": checkpoint_tag,
            "epochs": report.get("epochs_ran", 0),
            "max_batches": report.get("train_batches_run", 0),
            "lr": report.get("group_config", {}).get("lr"),
            "beta_mode": report.get("group_config", {}).get("beta_mode", "fixed1") if report else "fixed1",
            "freeze_mode": report.get("freeze_mode", report.get("group_config", {}).get("freeze_mode", "none")),
            "bn_eval_mode": report.get("bn_eval_mode", report.get("group_config", {}).get("bn_eval_mode", False)),
            "num_trainable_params": report.get("num_trainable_params"),
            "loss_config": report.get("group_config", {}).get("loss_config"),
            "full1024_gate_eer": result["full_row"]["eer"] if result else None,
            "allpairs_eer": result["allpairs_row"]["eer"] if result else None,
            "genuine_p95": result["allpairs_row"]["genuine_p95"] if result else None,
            "impostor_p5": result["allpairs_row"]["impostor_p5"] if result else None,
            "overlap_proxy": result["allpairs_row"]["overlap_proxy"] if result else None,
            "frozen_d4_stolen_eer": result["frozen_row"]["large_100_stolen_key_eer"] if result else None,
            "recomputed_d4_stolen_eer": result["recomputed_row"]["large_100_stolen_key_eer"] if result else None,
            "unknown_key_eer": result["frozen_row"]["unknown_key_eer"] if result else None,
            "revocation": result["frozen_row"]["revocation"] if result else None,
            "z_mse_vs_R0": drift.get("z_mse_vs_R0"),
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
            "skipped": bool(not result and group_name not in {"R0_eval", "Z0_load_extract_no_train"}),
            "z0_reproduced": bool(z0_result and z0_result["full_row"]["reproduced"] and z0_result["allpairs_row"]["reproduced"] and z0_result["frozen_row"]["reproduced"]) if group_name == "Z0_load_extract_no_train" else None,
        }
        row["candidate_status"] = _best_candidate_status(row, thresholds)
        rows.append(row)

    stable_rows = [row for row in rows if row["candidate_status"] == "stable_candidate"]
    strong_rows = [row for row in rows if row["candidate_status"] == "strong_stable_candidate"]
    deploy_rows = [row for row in rows if row["candidate_status"] == "deploy_candidate"]
    candidate_pool = deploy_rows or strong_rows or stable_rows
    best_candidate = min(candidate_pool, key=_sort_key) if candidate_pool else None

    z0_reproduced = bool(z0_result and z0_result["full_row"]["reproduced"] and z0_result["allpairs_row"]["reproduced"] and z0_result["frozen_row"]["reproduced"] and float(z0_result["frozen_row"]["unknown_key_eer"]) <= 0.001 and float(z0_result["frozen_row"]["revocation"]) >= 0.396)
    loader_export_ok = bool(z0_reproduced)
    stageb_valid = bool(r0_result["full_row"]["reproduced"] and r0_result["allpairs_row"]["reproduced"] and r0_result["frozen_row"]["reproduced"] and z0_reproduced)

    def _row_by_name(name: str) -> dict[str, Any] | None:
        for row in rows:
            if row["group_name"] == name and row["checkpoint_tag"] == "last":
                return row
        return None

    s2 = _row_by_name("S2_original_lr1e7_beta1")
    s3 = _row_by_name("S3_freeze_bn_lr1e6")
    s4 = _row_by_name("S4_freeze_backbone_hashonly")
    p1 = _row_by_name("P1_preserve_only")
    p2 = _row_by_name("P2_sign_preserve")
    baseline_training = min(
        [row for row in (s2, s3, s4, p1, p2) if row and _float(row.get("bit_flip_vs_R0")) is not None],
        key=lambda item: _float(item["bit_flip_vs_R0"]) or math.inf,
        default=None,
    )

    decision_flags = {
        "stageB_refine_valid": stageb_valid,
        "r0_reproduced": bool(r0_result["full_row"]["reproduced"] and r0_result["allpairs_row"]["reproduced"] and r0_result["frozen_row"]["reproduced"]),
        "z0_no_train_reproduced": z0_reproduced,
        "loader_export_ok": loader_export_ok,
        "any_lr_stable": bool(s2 and s2["candidate_status"] in {"stable_candidate", "strong_stable_candidate", "deploy_candidate"}),
        "freeze_bn_helped": bool(s2 and s3 and (_float(s3.get("bit_flip_vs_R0")) or math.inf) < (_float(s2.get("bit_flip_vs_R0")) or math.inf)),
        "freeze_backbone_helped": bool(s2 and s4 and (_float(s4.get("bit_flip_vs_R0")) or math.inf) < (_float(s2.get("bit_flip_vs_R0")) or math.inf)),
        "preserve_helped": bool(baseline_training and p1 and (_float(p1.get("bit_flip_vs_R0")) or math.inf) < (_float(baseline_training.get("bit_flip_vs_R0")) or math.inf)),
        "sign_preserve_helped": bool(p1 and p2 and (_float(p2.get("bit_flip_vs_R0")) or math.inf) < (_float(p1.get("bit_flip_vs_R0")) or math.inf)),
        "stable_candidate_available": bool(stable_rows or strong_rows or deploy_rows),
        "strong_stable_candidate_available": bool(strong_rows or deploy_rows),
        "deploy_candidate_available": bool(deploy_rows),
        "recommend_stageB_refine_tail": bool(loader_export_ok and (stable_rows or strong_rows) and not deploy_rows),
        "recommend_stageC_full_training": bool(deploy_rows),
        "need_manual_loader_fix": bool(not loader_export_ok),
        "need_manual_training_fix": bool(loader_export_ok and not (stable_rows or strong_rows or deploy_rows)),
        "stageB_tail_ready": bool(loader_export_ok and (stable_rows or strong_rows or deploy_rows)),
    }

    if not decision_flags["loader_export_ok"]:
        recommendation_text = (
            "StageB-Refine 在 Z0_load_extract_no_train 门禁就没有复现成功。 "
            "这说明当前的问题更像出在 checkpoint 来源、model loader、embedding export 口径，或者训练/测试样本顺序对齐上。 "
            "在这种情况下，继续做低学习率、freeze BN 或 preservation 训练都没有意义，因为训练前基线已经不一致。 "
            "建议下一步先回到 loader / extractor 层面，确认当前 best_hashing_model.pth 是否真的是 Stage A baseline embeddings 的来源。 "
            "同时要确认导出的表示是否应使用 raw z，而不是 tanh 后的 soft binary。 "
            "只有当 Z0 可以稳定复现 R0 后，后续的 fine-tuning stability repair 才有诊断价值。 "
            "因此当前不建议进入 StageB-Refine-Tail，也不建议进入 Stage C full training。"
        )
    elif decision_flags["recommend_stageC_full_training"]:
        recommendation_text = (
            "StageB-Refine 已经验证 loader/export 一致，并且出现了满足 deploy 条件的候选。 "
            "这说明当前稳定性修复已经足够支撑更长训练。 "
            "建议在继续保持不改 Final D4、不写旧目录的前提下进入 Stage C full training。 "
            "同时仍要持续监控 gate、D4、unknown、revocation 和 high-confidence bit flip。 "
            "如果后续 tail loss 要恢复，也应建立在当前稳定配置之上。"
        )
    elif decision_flags["recommend_stageB_refine_tail"]:
        recommendation_text = (
            "StageB-Refine 已经证明 loader/export 是通的，并且至少出现了 stable 或 strong stable candidate。 "
            "这说明当前最核心的问题已经从“训练前不一致”转为“如何在稳定基础上继续找回 tail 改善”。 "
            "下一步更适合进入 StageB-Refine-Tail，而不是直接做长程 full training。 "
            "建议优先保留当前最稳定的 low-lr / freeze / preservation 组合，再轻量恢复 tail-aware 项。 "
            "后续仍然要把 unknown、revocation 和 high-confidence sign drift 当成硬约束，而不是只看 gate EER。"
        )
    else:
        recommendation_text = (
            "StageB-Refine 已经完成 loader/export 检查，但当前还没有出现满足 stable 条件的候选。 "
            "这说明问题虽然不在最前面的 extractor 口径，但训练配置本身仍不足以保护 binary / D4 结构。 "
            "下一步应继续围绕 low lr、freeze 策略、preservation 权重和 checkpoint 选择做更细的稳定性修复。 "
            "在出现 stable candidate 之前，不建议直接进入 StageB-Refine-Tail 或 Stage C。 "
            "同时建议保留本阶段的 drift metrics 作为后续所有训练实验的硬门禁。 "
            "一旦 bit flip 和 high-confidence sign flip 明显下降，再重新尝试轻量 tail loss。"
        )

    decision_report = {
        "generated_utc": now_utc_iso(),
        "answers": {
            "1_r0_eval_reproduced": decision_flags["r0_reproduced"],
            "2_z0_load_extract_no_train_reproduced": decision_flags["z0_no_train_reproduced"],
            "3_loader_export_causes_failure": not decision_flags["loader_export_ok"],
            "4_low_lr_improves_stability": decision_flags["any_lr_stable"],
            "5_freeze_bn_improves_stability": decision_flags["freeze_bn_helped"],
            "6_freeze_backbone_improves_stability": decision_flags["freeze_backbone_helped"],
            "7_embedding_preserve_improves_stability": decision_flags["preserve_helped"],
            "8_high_conf_sign_preserve_improves_stability": decision_flags["sign_preserve_helped"],
            "9_stable_candidate_available": decision_flags["stable_candidate_available"],
            "10_strong_stable_candidate_available": decision_flags["strong_stable_candidate_available"],
            "11_deploy_candidate_available": decision_flags["deploy_candidate_available"],
            "12_next_step": (
                "repair_loader"
                if decision_flags["need_manual_loader_fix"]
                else "StageC_full_training"
                if decision_flags["recommend_stageC_full_training"]
                else "StageB_Refine_Tail"
                if decision_flags["recommend_stageB_refine_tail"]
                else "repair_training_config"
            ),
        },
        "decision_flags": decision_flags,
        "recommendation_text": recommendation_text,
    }

    best_payload = {
        "generated_utc": now_utc_iso(),
        "stable_candidate_available": bool(stable_rows or strong_rows or deploy_rows),
        "strong_stable_candidate_available": bool(strong_rows or deploy_rows),
        "deploy_candidate_available": bool(deploy_rows),
        "best_candidate": best_candidate,
    }
    summary_payload = {
        "generated_utc": now_utc_iso(),
        "stageA_refs": stageA_refs,
        "stageB_refs": stageB_refs,
        "summary_rows": rows,
        "training_reports": training_reports,
        "skipped_items": skipped_items,
        "checkpoint_trace_rows": checkpoint_trace_rows,
        "best_candidate": best_payload,
        "decision_flags": decision_flags,
    }

    write_csv(Path(RESULTS_DIR) / "stageB_refine_summary.csv", rows)
    write_json(Path(RESULTS_DIR) / "stageB_refine_summary.json", summary_payload)
    write_json(Path(RESULTS_DIR) / "stageB_refine_decision_report.json", decision_report)
    write_json(Path(RESULTS_DIR) / "best_stable_candidate.json", best_payload)
    write_csv(Path(RESULTS_DIR) / "checkpoint_eval_trace.csv", checkpoint_trace_rows)
    write_text(Path(REPORTS_DIR) / "stageB_refine_report.md", _build_markdown(summary_payload))
    return summary_payload | {"decision_report": decision_report}

