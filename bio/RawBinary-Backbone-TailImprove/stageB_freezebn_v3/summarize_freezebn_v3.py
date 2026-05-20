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
    if row.get("eval_failed", False):
        return "eval_failed"
    if row.get("skipped", False):
        return "skipped"
    gate = _float(row.get("full1024_gate_eer"))
    allpairs = _float(row.get("allpairs_eer"))
    overlap = _float(row.get("overlap_proxy"))
    d4 = _float(row.get("frozen_d4_stolen_eer"))
    unknown = _float(row.get("unknown_key_eer"))
    rev = _float(row.get("revocation"))
    bit_flip = _float(row.get("bit_flip_vs_R0"))
    high_conf = _float(row.get("high_conf_bit_flip_020_vs_R0"))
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
        and (allpairs is not None and allpairs <= float(thresholds["tail_ready"]["allpairs_eer"]))
    )
    if tail_ready_ok:
        return "tail_ready_candidate"
    stable_ok = bool(
        gate <= float(thresholds["stable"]["full1024_gate_eer"])
        and d4 <= float(thresholds["stable"]["frozen_d4_stolen_eer"])
        and unknown <= float(thresholds["stable"]["unknown_key_eer"])
        and rev >= float(thresholds["stable"]["revocation"])
        and bit_flip <= float(thresholds["stable"]["bit_flip_vs_R0"])
        and high_conf is not None
        and high_conf <= float(thresholds["stable"]["high_conf_bit_flip_020_vs_R0"])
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
        "aligned_gate_pass": 4,
        "aligned_gate_fail": 5,
        "eval_failed": 6,
        "skipped": 7,
        "reference": 8,
    }
    return (
        rank.get(str(row["candidate_status"]), 9),
        _float(row.get("frozen_d4_stolen_eer")) or math.inf,
        _float(row.get("full1024_gate_eer")) or math.inf,
        _float(row.get("unknown_key_eer")) or math.inf,
        -(_float(row.get("revocation")) or -math.inf),
        _float(row.get("bit_flip_vs_R0")) or math.inf,
        _float(row.get("overlap_proxy")) or math.inf,
        _float(row.get("allpairs_eer")) or math.inf,
    )


def _best_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    rows = [row for row in rows if row.get("candidate_status") not in {"reference", "aligned_gate_pass", "aligned_gate_fail", "skipped"}]
    return min(rows, key=_sort_key) if rows else None


def _best_per_group(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["group_name"]), []).append(row)
    output: dict[str, dict[str, Any]] = {}
    for group_name, items in grouped.items():
        best = min(items, key=_sort_key)
        output[group_name] = best
    return output


def _last_per_group(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in rows:
        if str(row.get("checkpoint_tag")) == "last":
            output[str(row["group_name"])] = row
    return output


def _build_markdown(summary_payload: dict[str, Any], aligned_candidate: dict[str, Any], s4_ref: dict[str, Any]) -> str:
    trace_lines = []
    for row in summary_payload["trace_rows"]:
        if row["group_name"] == "Trace_S4_like":
            trace_lines.append(
                f"- {row['checkpoint_tag']}: gate={row.get('full1024_gate_eer')}, frozenD4={row.get('frozen_d4_stolen_eer')}, "
                f"bit_flip={row.get('bit_flip_vs_R0')}, unknown={row.get('unknown_key_eer')}, revocation={row.get('revocation')}"
            )
    lower_lr_lines = []
    preserve_lines = []
    for row in summary_payload["summary_rows"]:
        if str(row["group_name"]).startswith("F"):
            lower_lr_lines.append(
                f"- {row['group_name']}[{row['checkpoint_tag']}]: gate={row.get('full1024_gate_eer')}, allpairs={row.get('allpairs_eer')}, "
                f"frozenD4={row.get('frozen_d4_stolen_eer')}, bit_flip={row.get('bit_flip_vs_R0')}"
            )
        if str(row["group_name"]).startswith("P"):
            preserve_lines.append(
                f"- {row['group_name']}[{row['checkpoint_tag']}]: gate={row.get('full1024_gate_eer')}, allpairs={row.get('allpairs_eer')}, "
                f"frozenD4={row.get('frozen_d4_stolen_eer')}, bit_flip={row.get('bit_flip_vs_R0')}"
            )
    best_candidate = summary_payload["best_candidate"]
    return f"""# StageB-FreezeBN-v3 Report

## 1. 目的

本阶段围绕 freeze BN 细化训练稳定性，目标是在 aligned checkpoint 基础上把 frozen D4 从 S4 参考值继续压低。

## 2. 背景

- aligned checkpoint: {aligned_candidate.get('best_checkpoint_path')}
- StageB-Refine-v2 S4_freeze_bn_50b: gate={s4_ref.get('full1024_gate_eer')}, allpairs={s4_ref.get('allpairs_eer')}, frozenD4={s4_ref.get('frozen_d4_stolen_eer')}, bit_flip={s4_ref.get('bit_flip_vs_R0')}

## 3. R0 / Z0 门禁

- R0 reproduced: {summary_payload['decision_flags']['r0_reproduced']}
- Z0_aligned_no_train reproduced: {summary_payload['decision_flags']['z0_aligned_reproduced']}

## 4. Trace_S4_like 中间 checkpoint

{chr(10).join(trace_lines) if trace_lines else '- no trace rows'}

## 5. Lower-lr FreezeBN 结果

{chr(10).join(lower_lr_lines) if lower_lr_lines else '- no lower-lr rows'}

## 6. FreezeBN + Preservation 结果

{chr(10).join(preserve_lines) if preserve_lines else '- no preservation rows'}

## 7. Candidate

- stable_candidate_available={summary_payload['decision_flags']['stable_candidate_available']}
- tail_ready_candidate_available={summary_payload['decision_flags']['tail_ready_candidate_available']}
- deploy_candidate_available={summary_payload['decision_flags']['deploy_candidate_available']}
- best_candidate={best_candidate}

## 8. 下一步建议

- recommend_stageB_refine_tail={summary_payload['decision_flags']['recommend_stageB_refine_tail']}
- recommend_stageC_small_full_training={summary_payload['decision_flags']['recommend_stageC_small_full_training']}
- need_more_freezebn_stability_fix={summary_payload['decision_flags']['need_more_freezebn_stability_fix']}
- recommend_stop_training={summary_payload['decision_flags']['recommend_stop_training']}

## 9. 结论

{'freeze BN refinement produced a usable next-step candidate.' if summary_payload['decision_flags']['stable_candidate_available'] else 'freeze BN 仍是最有希望方向，但这轮还没有把 frozen D4 压到稳定阈值以内。'}
"""


def build_freezebn_outputs(
    *,
    config: dict[str, Any],
    stageA_refs: dict[str, Any],
    stageB_loader_align_refs: dict[str, Any],
    stageB_refine_v2_refs: dict[str, Any],
    r0_result: dict[str, Any],
    z0_result: dict[str, Any] | None,
    z0_reproduced: bool,
    training_reports: list[dict[str, Any]],
    eval_results: list[dict[str, Any]],
    drift_rows: list[dict[str, Any]],
    trace_rows: list[dict[str, Any]],
    checkpoint_entries: list[dict[str, Any]],
    skipped_items: list[str],
) -> dict[str, Any]:
    thresholds = config["candidate_thresholds"]
    s4_ref = config["s4_reference"]
    eval_map = {(item["group_name"], item["checkpoint_tag"]): item for item in eval_results}
    drift_map = {(row["group_name"], row["checkpoint_tag"], row["split"]): row for row in drift_rows}
    meta_map = {(entry["group_name"], entry["checkpoint_tag"]): entry for entry in checkpoint_entries}
    report_map = {item["group_name"]: item for item in training_reports}

    rows: list[dict[str, Any]] = []
    seed_rows = [
        {
            "group_name": "R0_eval",
            "checkpoint_tag": "baseline",
            "batch_idx": 0,
            "lr": None,
            "beta_mode": "fixed",
            "freeze_bn": False,
            "bn_eval_mode": False,
            "bn_affine_trainable": False,
            "bn_module_count": 0,
            "num_trainable_params": None,
            "trainable_module_names_sample": [],
            "loss_config": "reference",
            "notes": "baseline embeddings only",
            "z0_reproduced": None,
            "eval_failed": False,
            "skipped": False,
        },
        {
            "group_name": "Z0_aligned_no_train",
            "checkpoint_tag": "no_train",
            "batch_idx": 0,
            "lr": None,
            "beta_mode": "fixed",
            "freeze_bn": False,
            "bn_eval_mode": False,
            "bn_affine_trainable": False,
            "bn_module_count": 0,
            "num_trainable_params": None,
            "trainable_module_names_sample": [],
            "loss_config": "no_train",
            "notes": "aligned checkpoint extracted with canonical baseline order",
            "z0_reproduced": bool(z0_reproduced),
            "eval_failed": False,
            "skipped": False,
        },
    ]

    for base_row in seed_rows:
        result = eval_map.get((base_row["group_name"], base_row["checkpoint_tag"]))
        drift = drift_map.get((base_row["group_name"], base_row["checkpoint_tag"], "test"), {})
        row = dict(base_row)
        if result is not None:
            row.update(
                {
                    "full1024_gate_eer": result["full_row"]["eer"],
                    "allpairs_eer": result["allpairs_row"]["eer"],
                    "genuine_p95": result["allpairs_row"]["genuine_p95"],
                    "impostor_p5": result["allpairs_row"]["impostor_p5"],
                    "overlap_proxy": result["allpairs_row"]["overlap_proxy"],
                    "frozen_d4_stolen_eer": result["frozen_row"]["large_100_stolen_key_eer"],
                    "recomputed_d4_stolen_eer": result["recomputed_row"]["large_100_stolen_key_eer"],
                    "unknown_key_eer": result["frozen_row"]["unknown_key_eer"],
                    "revocation": result["frozen_row"]["revocation"],
                    "z_cosine_mean_vs_R0": drift.get("z_cosine_mean_vs_R0"),
                    "bit_flip_vs_R0": drift.get("bit_flip_vs_R0"),
                    "high_conf_bit_flip_010_vs_R0": drift.get("high_conf_bit_flip_010_vs_R0"),
                    "high_conf_bit_flip_020_vs_R0": drift.get("high_conf_bit_flip_020_vs_R0"),
                    "near_zero_ratio_010": drift.get("near_zero_ratio_010"),
                    "abs_z_mean_ratio_vs_R0": drift.get("abs_z_mean_ratio_vs_R0"),
                    "z_std_ratio_vs_R0": drift.get("z_std_ratio_vs_R0"),
                    "delta_gate_vs_R0": None if base_row["group_name"] == "R0_eval" else float(result["full_row"]["eer"]) - float(r0_result["full_row"]["eer"]),
                    "delta_d4_vs_FinalD4": None if base_row["group_name"] == "R0_eval" else float(result["frozen_row"]["large_100_stolen_key_eer"]) - float(r0_result["frozen_row"]["large_100_stolen_key_eer"]),
                    "delta_d4_vs_S4_ref": None if base_row["group_name"] == "R0_eval" else float(result["frozen_row"]["large_100_stolen_key_eer"]) - float(s4_ref["frozen_d4_stolen_eer"]),
                }
            )
        row["candidate_status"] = _candidate_status(row, thresholds)
        rows.append(row)

    for entry in checkpoint_entries:
        result = eval_map.get((entry["group_name"], entry["checkpoint_tag"]))
        drift = drift_map.get((entry["group_name"], entry["checkpoint_tag"], "test"), {})
        report = report_map.get(entry["group_name"], {})
        row = {
            "group_name": entry["group_name"],
            "checkpoint_tag": entry["checkpoint_tag"],
            "batch_idx": entry.get("batch_idx"),
            "lr": entry.get("lr"),
            "beta_mode": entry.get("beta_mode", "fixed"),
            "freeze_bn": entry.get("freeze_bn"),
            "bn_eval_mode": entry.get("bn_eval_mode"),
            "bn_affine_trainable": entry.get("bn_affine_trainable"),
            "bn_module_count": report.get("bn_module_count"),
            "num_trainable_params": report.get("num_trainable_params"),
            "trainable_module_names_sample": report.get("trainable_module_names_sample", report.get("trainable_module_names", [])[:8]),
            "loss_config": entry.get("loss_config"),
            "notes": entry.get("notes", ""),
            "z0_reproduced": None,
            "eval_failed": bool(result is None),
            "skipped": False,
            "full1024_gate_eer": None if result is None else result["full_row"]["eer"],
            "allpairs_eer": None if result is None else result["allpairs_row"]["eer"],
            "genuine_p95": None if result is None else result["allpairs_row"]["genuine_p95"],
            "impostor_p5": None if result is None else result["allpairs_row"]["impostor_p5"],
            "overlap_proxy": None if result is None else result["allpairs_row"]["overlap_proxy"],
            "frozen_d4_stolen_eer": None if result is None else result["frozen_row"]["large_100_stolen_key_eer"],
            "recomputed_d4_stolen_eer": None if result is None else result["recomputed_row"]["large_100_stolen_key_eer"],
            "unknown_key_eer": None if result is None else result["frozen_row"]["unknown_key_eer"],
            "revocation": None if result is None else result["frozen_row"]["revocation"],
            "z_cosine_mean_vs_R0": drift.get("z_cosine_mean_vs_R0"),
            "bit_flip_vs_R0": drift.get("bit_flip_vs_R0"),
            "high_conf_bit_flip_010_vs_R0": drift.get("high_conf_bit_flip_010_vs_R0"),
            "high_conf_bit_flip_020_vs_R0": drift.get("high_conf_bit_flip_020_vs_R0"),
            "near_zero_ratio_010": drift.get("near_zero_ratio_010"),
            "abs_z_mean_ratio_vs_R0": drift.get("abs_z_mean_ratio_vs_R0"),
            "z_std_ratio_vs_R0": drift.get("z_std_ratio_vs_R0"),
            "delta_gate_vs_R0": None if result is None else float(result["full_row"]["eer"]) - float(r0_result["full_row"]["eer"]),
            "delta_d4_vs_FinalD4": None if result is None else float(result["frozen_row"]["large_100_stolen_key_eer"]) - float(r0_result["frozen_row"]["large_100_stolen_key_eer"]),
            "delta_d4_vs_S4_ref": None if result is None else float(result["frozen_row"]["large_100_stolen_key_eer"]) - float(s4_ref["frozen_d4_stolen_eer"]),
        }
        row["candidate_status"] = _candidate_status(row, thresholds)
        rows.append(row)

    disabled_groups = {str(group_cfg["group_name"]) for group_cfg in config["groups"] if not bool(group_cfg.get("enabled", False))}
    for group_name in sorted(disabled_groups):
        row = {
            "group_name": group_name,
            "checkpoint_tag": "last",
            "batch_idx": None,
            "lr": None,
            "beta_mode": "fixed",
            "freeze_bn": True,
            "bn_eval_mode": True,
            "bn_affine_trainable": False,
            "bn_module_count": None,
            "num_trainable_params": None,
            "trainable_module_names_sample": [],
            "loss_config": "",
            "notes": "not selected in current fallback priority set",
            "z0_reproduced": None,
            "eval_failed": False,
            "skipped": True,
        }
        row["candidate_status"] = "skipped"
        rows.append(row)

    stable_rows = [row for row in rows if row["candidate_status"] == "stable_candidate"]
    tail_ready_rows = [row for row in rows if row["candidate_status"] == "tail_ready_candidate"]
    deploy_rows = [row for row in rows if row["candidate_status"] == "deploy_candidate"]
    candidate_pool = deploy_rows or tail_ready_rows or stable_rows
    best_candidate = min(candidate_pool, key=_sort_key) if candidate_pool else None

    trace_rows_out: list[dict[str, Any]] = []
    status_map = {(row["group_name"], row["checkpoint_tag"]): row["candidate_status"] for row in rows}
    for trace_row in trace_rows:
        copied = dict(trace_row)
        copied["candidate_status"] = status_map.get((trace_row["group_name"], trace_row["checkpoint_tag"]), copied.get("candidate_status", ""))
        trace_rows_out.append(copied)

    trace_trace_rows = [row for row in rows if row["group_name"] == "Trace_S4_like" and row["candidate_status"] not in {"skipped", "eval_failed"}]
    trace_last = next((row for row in trace_trace_rows if row["checkpoint_tag"] == "last"), None)
    trace_better_than_last = bool(
        trace_last
        and any((_float(row.get("frozen_d4_stolen_eer")) or math.inf) < (_float(trace_last.get("frozen_d4_stolen_eer")) or math.inf) for row in trace_trace_rows if row["checkpoint_tag"] != "last")
    )
    lower_lr_rows = [row for row in rows if str(row["group_name"]).startswith("F") and _float(row.get("lr")) is not None]
    shorter_step_rows = [row for row in rows if _float(row.get("batch_idx")) is not None and float(row["batch_idx"]) < 50.0 and str(row["group_name"]).startswith(("Trace_", "F"))]
    preserve_rows = [row for row in rows if str(row["group_name"]).startswith("P")]
    best_original_freezebn = min(
        [row for row in rows if str(row["group_name"]).startswith(("Trace_", "F")) and _float(row.get("frozen_d4_stolen_eer")) is not None],
        key=lambda row: _float(row.get("frozen_d4_stolen_eer")) or math.inf,
        default=None,
    )
    lower_lr_helped = bool(
        any((_float(row.get("frozen_d4_stolen_eer")) or math.inf) < float(s4_ref["frozen_d4_stolen_eer"]) for row in lower_lr_rows)
    )
    shorter_step_helped = bool(
        any((_float(row.get("frozen_d4_stolen_eer")) or math.inf) < float(s4_ref["frozen_d4_stolen_eer"]) for row in shorter_step_rows)
    )
    preservation_helped = bool(
        best_original_freezebn
        and any((_float(row.get("frozen_d4_stolen_eer")) or math.inf) < (_float(best_original_freezebn.get("frozen_d4_stolen_eer")) or math.inf) for row in preserve_rows)
    )

    decision_flags = {
        "stageB_freezebn_v3_valid": bool(r0_result["full_row"]["reproduced"] and z0_reproduced),
        "r0_reproduced": bool(r0_result["full_row"]["reproduced"] and r0_result["allpairs_row"]["reproduced"] and r0_result["frozen_row"]["reproduced"]),
        "z0_aligned_reproduced": bool(z0_reproduced),
        "trace_s4_better_than_last": trace_better_than_last,
        "lower_lr_helped": lower_lr_helped,
        "shorter_step_helped": shorter_step_helped,
        "preservation_helped": preservation_helped,
        "stable_candidate_available": bool(stable_rows or tail_ready_rows or deploy_rows),
        "tail_ready_candidate_available": bool(tail_ready_rows or deploy_rows),
        "deploy_candidate_available": bool(deploy_rows),
        "recommend_stageB_refine_tail": bool(stable_rows or tail_ready_rows),
        "recommend_stageC_small_full_training": bool(deploy_rows),
        "need_more_freezebn_stability_fix": bool(z0_reproduced and not (stable_rows or tail_ready_rows or deploy_rows)),
        "recommend_stop_training": bool(
            z0_reproduced
            and not (stable_rows or tail_ready_rows or deploy_rows)
            and not trace_better_than_last
            and not lower_lr_helped
            and not shorter_step_helped
            and not preservation_helped
        ),
    }

    if not z0_reproduced:
        recommendation_text = (
            "本阶段在 Z0_aligned_no_train 门禁处就失败了，因此不能继续解释 freeze BN 的训练行为。 "
            "这说明当前问题已经回退到 checkpoint、loader、extractor 或样本顺序对齐层面。 "
            "在这种情况下继续做 freeze BN 细化试验没有意义，因为训练前基线已经不一致。 "
            "建议立即回到 LoaderAlign，重新确认 aligned checkpoint、prebinary export 和 canonical path order。 "
            "只有当 Z0 再次稳定复现后，freeze BN 的细化对比才有诊断价值。"
        )
    elif deploy_rows:
        recommendation_text = (
            "本阶段已经在 freeze BN 路线下找到了 deploy candidate。 "
            "这说明当前稳定性修复已经足以支撑下一阶段更长程的小规模 full training。 "
            "建议以本阶段最佳 checkpoint 作为下一步入口，同时继续保留 frozen D4、unknown 和 revocation 的硬门禁。 "
            "如果之后再恢复 tail-aware 项，也应从这个 freeze BN 最优点小步试探。"
        )
    elif stable_rows or tail_ready_rows:
        recommendation_text = (
            "本阶段已经证明 freeze BN 路线可以把指标压回到稳定候选区间。 "
            "下一步可以进入 StageB-Refine-Tail，但仍要保持 freeze BN、低学习率和 preservation 约束。 "
            "建议优先使用本阶段 best_freezebn_candidate 作为 tail 实验的初始化点。 "
            "后续只允许非常轻量的 tail 修正，并持续监控 frozen D4 与高置信符号位漂移。"
        )
    else:
        recommendation_text = (
            "本阶段再次确认 freeze BN 是当前最有希望的稳定化方向，但这一轮还没有把 frozen D4 压到 0.0745 以下。 "
            "Trace_S4_like、lower-lr 和 preservation 的对比已经给出了下一步排查顺序。 "
            "建议继续围绕更细的 step、lr 和 preservation 权重做 freeze BN 稳定性修复，而不是恢复强 tail loss。 "
            "在 stable candidate 出现之前，不建议进入 StageB-Refine-Tail，也不建议进入 StageC small full training。 "
            "后续应优先比较中间 checkpoint 的 frozen D4 走势，找出最早开始恶化的 step 区间。 "
            "同时继续把 unknown=0、revocation>=0.396 和 high_conf_bit_flip_020<=0.01 作为硬门禁。"
        )

    decision_report = {
        "generated_utc": now_utc_iso(),
        "answers": {
            "1_r0_eval_reproduced": decision_flags["r0_reproduced"],
            "2_z0_aligned_no_train_reproduced": decision_flags["z0_aligned_reproduced"],
            "3_trace_s4_has_intermediate_better_than_last": decision_flags["trace_s4_better_than_last"],
            "4_lower_lr_improves_d4": decision_flags["lower_lr_helped"],
            "5_shorter_step_improves_d4": decision_flags["shorter_step_helped"],
            "6_freeze_bn_plus_preservation_improves_d4": decision_flags["preservation_helped"],
            "7_stable_candidate_available": decision_flags["stable_candidate_available"],
            "8_tail_ready_candidate_available": decision_flags["tail_ready_candidate_available"],
            "9_deploy_candidate_available": decision_flags["deploy_candidate_available"],
            "10_next_step": (
                "StageC_small_full_training"
                if decision_flags["recommend_stageC_small_full_training"]
                else "StageB_Refine_Tail"
                if decision_flags["recommend_stageB_refine_tail"]
                else "continue_freezebn_stability_fix"
                if decision_flags["need_more_freezebn_stability_fix"]
                else "stop_training"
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
        "best_batch_idx": None if best_candidate is None else best_candidate.get("batch_idx"),
        "candidate_status": None if best_candidate is None else best_candidate["candidate_status"],
        "best_candidate": best_candidate,
    }

    group_best_rows = _best_per_group([row for row in rows if row["candidate_status"] not in {"reference", "aligned_gate_pass", "aligned_gate_fail", "skipped"}])
    group_last_rows = _last_per_group(rows)
    summary_payload = {
        "generated_utc": now_utc_iso(),
        "stageA_refs": stageA_refs,
        "stageB_loader_align_refs": stageB_loader_align_refs,
        "stageB_refine_v2_refs": stageB_refine_v2_refs,
        "summary_rows": rows,
        "trace_rows": trace_rows_out,
        "training_reports": training_reports,
        "checkpoint_entries": checkpoint_entries,
        "skipped_items": skipped_items,
        "group_best_rows": group_best_rows,
        "group_last_rows": group_last_rows,
        "best_candidate": best_payload,
        "decision_flags": decision_flags,
    }

    write_csv(Path(RESULTS_DIR) / "stageB_freezebn_v3_summary.csv", rows)
    write_json(Path(RESULTS_DIR) / "stageB_freezebn_v3_summary.json", summary_payload)
    write_json(Path(RESULTS_DIR) / "stageB_freezebn_v3_decision_report.json", decision_report)
    write_json(Path(RESULTS_DIR) / "best_freezebn_candidate.json", best_payload)
    write_csv(Path(RESULTS_DIR) / "checkpoint_trace_eval.csv", trace_rows_out)
    write_text(Path(REPORTS_DIR) / "stageB_freezebn_v3_report.md", _build_markdown(summary_payload, aligned_candidate, s4_ref))
    return summary_payload | {"decision_report": decision_report}
