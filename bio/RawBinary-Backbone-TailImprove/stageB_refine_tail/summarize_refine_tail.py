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
    if row["group_name"] == "B20_init_eval" and not bool(row.get("b20_reproduced", False)):
        return "b20_init_fail"
    if row.get("eval_failed", False):
        return "eval_failed"
    if row.get("skipped", False):
        return "skipped"
    gate = _float(row.get("full1024_gate_eer"))
    allpairs = _float(row.get("allpairs_eer"))
    overlap = _float(row.get("overlap_proxy"))
    frozen_d4 = _float(row.get("frozen_d4_stolen_eer"))
    unknown = _float(row.get("unknown_key_eer"))
    rev = _float(row.get("revocation"))
    bit_flip = _float(row.get("bit_flip_vs_R0"))
    high_conf = _float(row.get("high_conf_bit_flip_020_vs_R0"))
    if None in (gate, allpairs, frozen_d4, unknown, rev, bit_flip, high_conf):
        return "not_candidate"
    deploy_ok = bool(
        gate <= float(thresholds["deploy"]["full1024_gate_eer"])
        and allpairs <= float(thresholds["deploy"]["allpairs_eer"])
        and overlap is not None
        and overlap <= float(thresholds["deploy"]["overlap_proxy"])
        and frozen_d4 <= float(thresholds["deploy"]["frozen_d4_stolen_eer"])
        and unknown <= float(thresholds["deploy"]["unknown_key_eer"])
        and rev >= float(thresholds["deploy"]["revocation"])
        and bit_flip <= float(thresholds["deploy"]["bit_flip_vs_R0"])
        and abs(high_conf) <= 1e-12
    )
    if deploy_ok:
        return "deploy_candidate"
    strong_ok = bool(
        gate <= float(thresholds["strong"]["full1024_gate_eer"])
        and allpairs <= float(thresholds["strong"]["allpairs_eer"])
        and frozen_d4 <= float(thresholds["strong"]["frozen_d4_stolen_eer"])
        and unknown <= float(thresholds["strong"]["unknown_key_eer"])
        and rev >= float(thresholds["strong"]["revocation"])
        and bit_flip <= float(thresholds["strong"]["bit_flip_vs_R0"])
        and abs(high_conf) <= 1e-12
    )
    if strong_ok:
        return "strong_tail_candidate"
    safe_ok = bool(
        gate <= float(thresholds["safe"]["full1024_gate_eer"])
        and allpairs <= float(thresholds["safe"]["allpairs_eer"])
        and frozen_d4 <= float(thresholds["safe"]["frozen_d4_stolen_eer"])
        and unknown <= float(thresholds["safe"]["unknown_key_eer"])
        and rev >= float(thresholds["safe"]["revocation"])
        and bit_flip <= float(thresholds["safe"]["bit_flip_vs_R0"])
        and abs(high_conf) <= 1e-12
    )
    if safe_ok:
        return "safe_tail_candidate"
    return "not_candidate"


def _sort_key(row: dict[str, Any]) -> tuple:
    rank = {
        "deploy_candidate": 0,
        "strong_tail_candidate": 1,
        "safe_tail_candidate": 2,
        "not_candidate": 3,
        "b20_init_fail": 4,
        "aligned_gate_pass": 5,
        "aligned_gate_fail": 6,
        "eval_failed": 7,
        "skipped": 8,
        "reference": 9,
    }
    return (
        rank.get(str(row["candidate_status"]), 10),
        _float(row.get("frozen_d4_stolen_eer")) or math.inf,
        _float(row.get("full1024_gate_eer")) or math.inf,
        _float(row.get("allpairs_eer")) or math.inf,
        _float(row.get("overlap_proxy")) or math.inf,
        _float(row.get("recomputed_d4_stolen_eer")) or math.inf,
        _float(row.get("unknown_key_eer")) or math.inf,
        -(_float(row.get("revocation")) or -math.inf),
        _float(row.get("bit_flip_vs_R0")) or math.inf,
    )


def _best_per_group(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["group_name"]), []).append(row)
    return {group_name: min(items, key=_sort_key) for group_name, items in grouped.items()}


def _trace_best_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        row
        for row in rows
        if row.get("candidate_status")
        not in {"reference", "aligned_gate_pass", "aligned_gate_fail", "b20_init_fail", "eval_failed", "skipped"}
    ]
    return min(candidates, key=_sort_key) if candidates else None


def _bool_row_compare(row: dict[str, Any], b20_row: dict[str, Any], *, metric_keys: list[str], frozen_slack: float = 5e-4) -> bool:
    if row.get("candidate_status") in {"reference", "aligned_gate_pass", "aligned_gate_fail", "eval_failed", "skipped"}:
        return False
    if _float(row.get("unknown_key_eer")) is None or _float(row.get("revocation")) is None:
        return False
    if float(row.get("unknown_key_eer")) > 0.001 or float(row.get("revocation")) < 0.396:
        return False
    if _float(row.get("high_conf_bit_flip_020_vs_R0")) is None or abs(float(row.get("high_conf_bit_flip_020_vs_R0"))) > 1e-12:
        return False
    if _float(row.get("bit_flip_vs_R0")) is None or float(row.get("bit_flip_vs_R0")) > 0.015:
        return False
    b20_frozen = _float(b20_row.get("frozen_d4_stolen_eer"))
    row_frozen = _float(row.get("frozen_d4_stolen_eer"))
    if b20_frozen is None or row_frozen is None or row_frozen > b20_frozen + frozen_slack:
        return False
    improved = False
    for key in metric_keys:
        current = _float(row.get(key))
        baseline = _float(b20_row.get(key))
        if current is None or baseline is None:
            continue
        if key == "impostor_p5":
            improved = improved or (current > baseline + 1e-6)
        else:
            improved = improved or (current < baseline - 1e-6)
    return improved


def _build_markdown(summary_payload: dict[str, Any], aligned_candidate: dict[str, Any], b20_row: dict[str, Any] | None) -> str:
    def lines_for(prefixes: tuple[str, ...]) -> list[str]:
        items = []
        for group_name, row in summary_payload["group_best_rows"].items():
            if group_name.startswith(prefixes):
                items.append(
                    f"- {group_name}[{row.get('checkpoint_tag')}]: gate={row.get('full1024_gate_eer')}, "
                    f"allpairs={row.get('allpairs_eer')}, overlap={row.get('overlap_proxy')}, "
                    f"frozenD4={row.get('frozen_d4_stolen_eer')}, recomputedD4={row.get('recomputed_d4_stolen_eer')}, "
                    f"bit_flip={row.get('bit_flip_vs_R0')}, selected_flip={row.get('d4_selected_bit_flip_vs_R0')}"
                )
        return items

    selected_lines = []
    for row in summary_payload["group_best_rows"].values():
        if row["group_name"] in {"R0_eval", "Z0_aligned_no_train"}:
            continue
        if row.get("d4_selected_bit_flip_vs_R0") is None:
            continue
        selected_lines.append(
            f"- {row['group_name']}[{row.get('checkpoint_tag')}]: selected_flip={row.get('d4_selected_bit_flip_vs_R0')}, "
            f"selected_high_conf_flip={row.get('d4_selected_high_conf_flip_vs_R0')}, "
            f"selected_near_zero={row.get('d4_selected_near_zero_ratio')}, quality_gap={row.get('d4_selected_quality_gap')}, "
            f"interpretation={row.get('selected_drift_interpretation')}"
        )

    best_candidate = summary_payload["best_candidate"]
    return f"""# StageB-Refine-Tail Report

## 1. 目的

本阶段从 FreezeBN batch20 出发，做轻量 tail-aware 微调，目标是在不破坏 frozen D4 与高置信符号位的前提下继续压 gate、overlap 和 recomputed D4。

## 2. B20 初始化

- aligned checkpoint: {aligned_candidate.get('best_checkpoint_path')}
- B20 init checkpoint: {summary_payload['init_checkpoint_path']}
- B20 reproduced: {summary_payload['decision_flags']['b20_init_reproduced']}
- B20 reference row: {b20_row}

## 3. Original continuation

{chr(10).join(lines_for(('O',))) if lines_for(('O',)) else '- no original continuation rows'}

## 4. Genuine / rank light tail

{chr(10).join(lines_for(('T1', 'T2', 'T3'))) if lines_for(('T1', 'T2', 'T3')) else '- no genuine/rank rows'}

## 5. Impostor floor light tail

{chr(10).join(lines_for(('T4', 'T5', 'T6'))) if lines_for(('T4', 'T5', 'T6')) else '- no impostor-floor rows'}

## 6. D4-selected preservation

{chr(10).join(lines_for(('P',))) if lines_for(('P',)) else '- no D4 preservation rows'}

## 7. D4 selected-bit drift

{chr(10).join(selected_lines) if selected_lines else '- no selected-bit drift rows'}

## 8. Candidate

- safe_tail_candidate_available={summary_payload['decision_flags']['safe_tail_candidate_available']}
- strong_tail_candidate_available={summary_payload['decision_flags']['strong_tail_candidate_available']}
- deploy_candidate_available={summary_payload['decision_flags']['deploy_candidate_available']}
- best_candidate={best_candidate}

## 9. 下一步建议

- recommend_stageB_refine_tail_v2={summary_payload['decision_flags']['recommend_stageB_refine_tail_v2']}
- recommend_stageC_small_full_training={summary_payload['decision_flags']['recommend_stageC_small_full_training']}
- recommend_stop_tail_refine={summary_payload['decision_flags']['recommend_stop_tail_refine']}
- need_more_stability_fix={summary_payload['decision_flags']['need_more_stability_fix']}

## 10. 结论

{"tail refine produced a deploy-ready candidate." if summary_payload['decision_flags']['deploy_candidate_available'] else "tail refine did not reach deploy level; decisions should be based on whether any light-tail group beat B20 without harming D4."}
"""


def build_refine_tail_outputs(
    *,
    config: dict[str, Any],
    stageB_loader_align_refs: dict[str, Any],
    stageB_freezebn_refs: dict[str, Any],
    selected_mask_meta: dict[str, Any],
    r0_result: dict[str, Any],
    z0_result: dict[str, Any] | None,
    b20_result: dict[str, Any] | None,
    z0_reproduced: bool,
    b20_reproduced: bool,
    training_reports: list[dict[str, Any]],
    eval_results: list[dict[str, Any]],
    drift_rows: list[dict[str, Any]],
    trace_rows: list[dict[str, Any]],
    checkpoint_entries: list[dict[str, Any]],
    selected_drift_rows: list[dict[str, Any]],
    hard_negative_rows: list[dict[str, Any]],
    skipped_items: list[str],
) -> dict[str, Any]:
    thresholds = config["candidate_thresholds"]
    targets = config["targets"]
    r0_reproduced = bool(
        r0_result["full_row"]["reproduced"]
        and r0_result["allpairs_row"]["reproduced"]
        and r0_result["frozen_row"]["reproduced"]
        and r0_result["recomputed_row"]["reproduced"]
    )
    eval_map = {(item["group_name"], item["checkpoint_tag"]): item for item in eval_results}
    drift_map = {(row["group_name"], row["checkpoint_tag"], row["split"]): row for row in drift_rows}
    meta_map = {(entry["group_name"], entry["checkpoint_tag"]): entry for entry in checkpoint_entries}
    selected_map = {(row["group_name"], row["checkpoint_tag"]): row for row in selected_drift_rows}
    report_map = {item["group_name"]: item for item in training_reports}

    rows: list[dict[str, Any]] = []
    seed_rows = [
        {
            "group_name": "R0_eval",
            "checkpoint_tag": "baseline",
            "batch_idx": 0,
            "init_checkpoint": config["input_paths"]["baseline_test_embedding_path"],
            "lr": None,
            "beta_mode": "fixed",
            "freeze_bn": False,
            "bn_eval_mode": False,
            "bn_affine_trainable": False,
            "num_trainable_params": None,
            "loss_config": "reference",
            "hard_negative_enabled": False,
            "notes": "baseline embeddings only",
            "z0_reproduced": None,
            "b20_reproduced": None,
            "eval_failed": False,
            "skipped": False,
        },
        {
            "group_name": "Z0_aligned_no_train",
            "checkpoint_tag": "no_train",
            "batch_idx": 0,
            "init_checkpoint": config["input_paths"]["likely_main_checkpoint"],
            "lr": None,
            "beta_mode": "fixed",
            "freeze_bn": False,
            "bn_eval_mode": False,
            "bn_affine_trainable": False,
            "num_trainable_params": None,
            "loss_config": "no_train",
            "hard_negative_enabled": False,
            "notes": "aligned checkpoint extracted with canonical baseline order",
            "z0_reproduced": bool(z0_reproduced),
            "b20_reproduced": None,
            "eval_failed": False,
            "skipped": False,
        },
        {
            "group_name": "B20_init_eval",
            "checkpoint_tag": "init",
            "batch_idx": 20,
            "init_checkpoint": config["input_paths"]["tail_init_checkpoint"],
            "lr": None,
            "beta_mode": "fixed",
            "freeze_bn": True,
            "bn_eval_mode": True,
            "bn_affine_trainable": False,
            "num_trainable_params": None,
            "loss_config": "freezebn_batch20_reference",
            "hard_negative_enabled": False,
            "notes": "stageB_freezebn_v3 Trace_S4_like batch20 no-train extraction",
            "z0_reproduced": None,
            "b20_reproduced": bool(b20_reproduced),
            "eval_failed": False,
            "skipped": False,
        },
    ]
    for base_row in seed_rows:
        result = eval_map.get((base_row["group_name"], base_row["checkpoint_tag"]))
        drift = drift_map.get((base_row["group_name"], base_row["checkpoint_tag"], "test"), {})
        selected = selected_map.get((base_row["group_name"], base_row["checkpoint_tag"]), {})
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
                }
            )
        row.update(
            {
                "z_cosine_mean_vs_R0": drift.get("z_cosine_mean_vs_R0"),
                "bit_flip_vs_R0": drift.get("bit_flip_vs_R0"),
                "high_conf_bit_flip_010_vs_R0": drift.get("high_conf_bit_flip_010_vs_R0"),
                "high_conf_bit_flip_020_vs_R0": drift.get("high_conf_bit_flip_020_vs_R0"),
                "near_zero_ratio_010": drift.get("near_zero_ratio_010"),
                "abs_z_mean_ratio_vs_R0": drift.get("abs_z_mean_ratio_vs_R0"),
                "z_std_ratio_vs_R0": drift.get("z_std_ratio_vs_R0"),
                "d4_selected_bit_flip_vs_R0": selected.get("d4_selected_bit_flip_vs_R0"),
                "d4_selected_high_conf_flip_vs_R0": selected.get("d4_selected_high_conf_flip_vs_R0"),
                "d4_selected_near_zero_ratio": selected.get("d4_selected_near_zero_ratio"),
                "selected_drift_interpretation": selected.get("interpretation"),
                "d4_selected_quality_gap": selected.get("d4_selected_quality_gap"),
            }
        )
        row["candidate_status"] = _candidate_status(row, thresholds)
        rows.append(row)

    for trace_row in trace_rows:
        key = (trace_row["group_name"], trace_row["checkpoint_tag"])
        drift = drift_map.get((trace_row["group_name"], trace_row["checkpoint_tag"], "test"), {})
        meta = meta_map.get(key, {})
        selected = selected_map.get(key, {})
        report = report_map.get(trace_row["group_name"], {})
        row = {
            "group_name": trace_row["group_name"],
            "checkpoint_tag": trace_row["checkpoint_tag"],
            "batch_idx": trace_row.get("batch_idx"),
            "init_checkpoint": meta.get("init_checkpoint", report.get("init_checkpoint_path")),
            "lr": trace_row.get("lr"),
            "beta_mode": meta.get("beta_mode", "fixed"),
            "freeze_bn": trace_row.get("freeze_bn"),
            "bn_eval_mode": meta.get("bn_eval_mode"),
            "bn_affine_trainable": meta.get("bn_affine_trainable"),
            "num_trainable_params": report.get("num_trainable_params"),
            "loss_config": trace_row.get("loss_config"),
            "hard_negative_enabled": meta.get("hard_negative_enabled", False),
            "full1024_gate_eer": trace_row.get("full1024_gate_eer"),
            "allpairs_eer": trace_row.get("allpairs_eer"),
            "genuine_p95": trace_row.get("genuine_p95"),
            "impostor_p5": trace_row.get("impostor_p5"),
            "overlap_proxy": trace_row.get("overlap_proxy"),
            "frozen_d4_stolen_eer": trace_row.get("frozen_d4_stolen_eer"),
            "recomputed_d4_stolen_eer": trace_row.get("recomputed_d4_stolen_eer"),
            "unknown_key_eer": trace_row.get("unknown_key_eer"),
            "revocation": trace_row.get("revocation"),
            "z_cosine_mean_vs_R0": drift.get("z_cosine_mean_vs_R0", trace_row.get("z_cosine_vs_R0")),
            "bit_flip_vs_R0": drift.get("bit_flip_vs_R0", trace_row.get("bit_flip_vs_R0")),
            "high_conf_bit_flip_010_vs_R0": drift.get("high_conf_bit_flip_010_vs_R0", trace_row.get("high_conf_bit_flip_010_vs_R0")),
            "high_conf_bit_flip_020_vs_R0": drift.get("high_conf_bit_flip_020_vs_R0", trace_row.get("high_conf_bit_flip_020_vs_R0")),
            "d4_selected_bit_flip_vs_R0": selected.get("d4_selected_bit_flip_vs_R0", trace_row.get("d4_selected_bit_flip_vs_R0")),
            "d4_selected_high_conf_flip_vs_R0": selected.get("d4_selected_high_conf_flip_vs_R0", trace_row.get("d4_selected_high_conf_flip_vs_R0")),
            "near_zero_ratio_010": drift.get("near_zero_ratio_010", trace_row.get("near_zero_ratio_010")),
            "d4_selected_near_zero_ratio": selected.get("d4_selected_near_zero_ratio", trace_row.get("d4_selected_near_zero_ratio")),
            "abs_z_mean_ratio_vs_R0": drift.get("abs_z_mean_ratio_vs_R0", trace_row.get("abs_z_mean_ratio_vs_R0")),
            "z_std_ratio_vs_R0": drift.get("z_std_ratio_vs_R0", trace_row.get("z_std_ratio_vs_R0")),
            "d4_selected_quality_gap": selected.get("d4_selected_quality_gap"),
            "selected_drift_interpretation": selected.get("interpretation"),
            "z0_reproduced": None,
            "b20_reproduced": None,
            "eval_failed": trace_row.get("candidate_status") == "eval_failed",
            "skipped": False,
            "notes": trace_row.get("notes", ""),
        }
        row["candidate_status"] = _candidate_status(row, thresholds)
        rows.append(row)

    b20_row = next((row for row in rows if row["group_name"] == "B20_init_eval"), None)
    original_helped = False
    genuine_rank_helped = False
    impostor_helped = False
    d4_preserve_helped = False
    if b20_row is not None:
        for row in rows:
            group_name = str(row["group_name"])
            if group_name.startswith("O"):
                original_helped = original_helped or _bool_row_compare(row, b20_row, metric_keys=["full1024_gate_eer", "recomputed_d4_stolen_eer"])
            if group_name in {"T1_b20_genuine_light", "T2_b20_rank_light", "T3_b20_genuine_rank"}:
                genuine_rank_helped = genuine_rank_helped or _bool_row_compare(row, b20_row, metric_keys=["full1024_gate_eer", "allpairs_eer"])
            if group_name in {"T4_b20_imp005", "T5_b20_rank_imp005", "T6_b20_rank_imp010"}:
                impostor_helped = impostor_helped or _bool_row_compare(row, b20_row, metric_keys=["overlap_proxy", "impostor_p5"])
            if group_name.startswith("P"):
                d4_preserve_helped = d4_preserve_helped or _bool_row_compare(row, b20_row, metric_keys=["recomputed_d4_stolen_eer", "frozen_d4_stolen_eer"])

    best_candidate = _trace_best_row(rows)
    decision_flags = {
        "stageB_refine_tail_valid": bool(r0_reproduced and z0_reproduced and b20_reproduced),
        "r0_reproduced": bool(r0_reproduced),
        "z0_aligned_reproduced": bool(z0_reproduced),
        "b20_init_reproduced": bool(b20_reproduced),
        "original_continuation_helped": bool(original_helped),
        "genuine_rank_helped": bool(genuine_rank_helped),
        "impostor_floor_helped": bool(impostor_helped),
        "d4_preservation_helped": bool(d4_preserve_helped),
        "safe_tail_candidate_available": any(row.get("candidate_status") in {"safe_tail_candidate", "strong_tail_candidate", "deploy_candidate"} for row in rows),
        "strong_tail_candidate_available": any(row.get("candidate_status") in {"strong_tail_candidate", "deploy_candidate"} for row in rows),
        "deploy_candidate_available": any(row.get("candidate_status") == "deploy_candidate" for row in rows),
        "recommend_stageB_refine_tail_v2": False,
        "recommend_stageC_small_full_training": False,
        "recommend_stop_tail_refine": False,
        "need_more_stability_fix": False,
        "recommend_back_to_loader_align": not bool(z0_reproduced),
        "recommend_back_to_freezebn_v3": bool(z0_reproduced and not b20_reproduced),
    }
    if decision_flags["deploy_candidate_available"]:
        decision_flags["recommend_stageC_small_full_training"] = True
    elif decision_flags["stageB_refine_tail_valid"] and (
        original_helped or genuine_rank_helped or impostor_helped or d4_preserve_helped
    ):
        decision_flags["recommend_stageB_refine_tail_v2"] = True
    elif decision_flags["stageB_refine_tail_valid"]:
        decision_flags["recommend_stop_tail_refine"] = True
    else:
        decision_flags["need_more_stability_fix"] = True

    next_step = "Need_more_stability_fix"
    if decision_flags["recommend_stageC_small_full_training"]:
        next_step = "StageC_small_full_training"
    elif decision_flags["recommend_stageB_refine_tail_v2"]:
        next_step = "StageB_Refine_Tail_v2"
    elif decision_flags["recommend_stop_tail_refine"]:
        next_step = "Stop_tail_refine"

    recommendation_lines = []
    if not decision_flags["z0_aligned_reproduced"]:
        recommendation_lines = [
            "Z0 门禁未通过，当前不能继续做 tail refine。",
            "建议先回到 LoaderAlign，重新检查 aligned checkpoint、路径顺序和 prebinary 提取口径。",
            "在 Z0 未复现前，后续所有 tail loss 结论都不可信。",
            "本阶段结果只能作为失败排查记录，不应进入下一训练阶段。",
            "优先修复无训练复现，再重新启动 refine tail。",
        ]
    elif not decision_flags["b20_init_reproduced"]:
        recommendation_lines = [
            "B20 初始化门禁未通过，说明 stageB_freezebn_v3 的 batch20 checkpoint 在当前复现链路下不稳定。",
            "建议回到 StageB-FreezeBN-v3，重新检查 batch20 checkpoint、保存格式和 extraction 口径。",
            "在 B20 无法稳定复现前，不应继续做 tail refine。",
            "当前所有 tail 结果都应视为无效。",
            "下一步优先做 checkpoint 与 embedding 再对齐。",
        ]
    elif decision_flags["recommend_stageC_small_full_training"]:
        recommendation_lines = [
            "本阶段已经找到 deploy_candidate，可以考虑进入 StageC small full training。",
            "进入下一阶段时仍应保持 freeze BN、低学习率和 D4 selected-bit 保护。",
            "建议使用本阶段 best_tail_candidate 作为初始化点。",
            "继续监控 frozen D4、recomputed D4、selected-bit 高置信翻转和 unknown-key EER。",
            "如果 StageC 初期出现 D4 回弹，应立即回退到本阶段最佳 checkpoint。",
        ]
    elif decision_flags["recommend_stageB_refine_tail_v2"]:
        recommendation_lines = [
            "本阶段已经证明轻量 tail refine 仍有进一步优化空间，但还没有达到 deploy 级门槛。",
            "建议进入 StageB-Refine-Tail-v2，围绕当前最好组继续做更细的短步数和更小权重实验。",
            "下一轮仍应坚持 freeze BN、低学习率、短步数和 D4 selected-bit 保护。",
            "优先保留当前表现最稳的 group/checkpoint 作为新的初始化点。",
            "如果下一轮无法持续压低 gate、overlap 或 recomputed D4，就应停止 tail refine。",
        ]
    else:
        recommendation_lines = [
            "本阶段没有发现比 B20 初始化更可靠的 tail refine 方向。",
            "虽然当前仍保留 safe/strong candidate，但它主要来自初始化点本身，而不是新的 tail 更新。",
            "建议暂停继续叠加 tail loss，避免在 D4 安全边界附近反复扰动。",
            "如果后续还要继续，只应作为 StageB-Refine-Tail-v2 的小规模验证，不建议直接进入 StageC。",
            "当前更合理的选择是停止 tail refine，保留 B20 作为最稳参考点。",
        ]

    summary_rows = []
    for row in rows:
        enriched = dict(row)
        enriched["delta_gate_vs_R0"] = None if _float(row.get("full1024_gate_eer")) is None else float(row["full1024_gate_eer"]) - float(targets["full1024_gate_eer"])
        enriched["delta_allpairs_vs_R0"] = None if _float(row.get("allpairs_eer")) is None else float(row["allpairs_eer"]) - float(targets["allpairs_eer"])
        enriched["delta_overlap_vs_R0"] = None if _float(row.get("overlap_proxy")) is None else float(row["overlap_proxy"]) - float(targets["overlap_proxy"])
        enriched["delta_frozen_d4_vs_FinalD4"] = None if _float(row.get("frozen_d4_stolen_eer")) is None else float(row["frozen_d4_stolen_eer"]) - float(targets["frozen_d4_large100_stolen_key_eer"])
        enriched["delta_recomputed_d4_vs_FinalD4"] = None if _float(row.get("recomputed_d4_stolen_eer")) is None else float(row["recomputed_d4_stolen_eer"]) - float(targets["recomputed_d4_large100_stolen_key_eer"])
        summary_rows.append(enriched)

    trace_row_map = {(row["group_name"], row["checkpoint_tag"]): row for row in trace_rows}
    for row in summary_rows:
        key = (row["group_name"], row["checkpoint_tag"])
        if key in trace_row_map:
            trace_row_map[key]["candidate_status"] = row["candidate_status"]

    group_best_rows = _best_per_group(summary_rows)
    best_tail_candidate_json = {
        "generated_utc": now_utc_iso(),
        "aligned_checkpoint_path": stageB_loader_align_refs["best_aligned_candidate_json"]["best_checkpoint_path"],
        "init_checkpoint_path": config["input_paths"]["tail_init_checkpoint"],
        "safe_tail_candidate_available": decision_flags["safe_tail_candidate_available"],
        "strong_tail_candidate_available": decision_flags["strong_tail_candidate_available"],
        "deploy_candidate_available": decision_flags["deploy_candidate_available"],
        "best_group_name": None if best_candidate is None else best_candidate.get("group_name"),
        "best_checkpoint_tag": None if best_candidate is None else best_candidate.get("checkpoint_tag"),
        "best_batch_idx": None if best_candidate is None else best_candidate.get("batch_idx"),
        "candidate_status": None if best_candidate is None else best_candidate.get("candidate_status"),
        "best_candidate": best_candidate,
    }
    decision_report = {
        "generated_utc": now_utc_iso(),
        "answers": {
            "1_r0_eval_reproduced": bool(r0_reproduced),
            "2_z0_aligned_no_train_reproduced": bool(z0_reproduced),
            "3_b20_init_eval_reproduced": bool(b20_reproduced),
            "4_original_continuation_helped": bool(original_helped),
            "5_genuine_rank_light_helped": bool(genuine_rank_helped),
            "6_impostor_floor_light_helped": bool(impostor_helped),
            "7_d4_selected_preservation_helped": bool(d4_preserve_helped),
            "8_safe_tail_candidate_available": bool(decision_flags["safe_tail_candidate_available"]),
            "9_strong_tail_candidate_available": bool(decision_flags["strong_tail_candidate_available"]),
            "10_deploy_candidate_available": bool(decision_flags["deploy_candidate_available"]),
            "11_next_step": next_step,
        },
        "decision_flags": decision_flags,
        "recommendation_text": " ".join(recommendation_lines[:10]),
    }

    write_csv(Path(RESULTS_DIR) / "checkpoint_trace_eval.csv", list(trace_row_map.values()))
    write_csv(Path(RESULTS_DIR) / "d4_selected_bit_drift.csv", selected_drift_rows)
    write_csv(Path(RESULTS_DIR) / "hard_negative_report.csv", hard_negative_rows)
    write_csv(Path(RESULTS_DIR) / "stageB_refine_tail_summary.csv", summary_rows)
    write_json(
        Path(RESULTS_DIR) / "stageB_refine_tail_summary.json",
        {
            "generated_utc": now_utc_iso(),
            "selected_mask_meta": selected_mask_meta,
            "skipped_items": skipped_items,
            "summary_rows": summary_rows,
        },
    )
    write_json(Path(RESULTS_DIR) / "best_tail_candidate.json", best_tail_candidate_json)
    write_json(Path(RESULTS_DIR) / "stageB_refine_tail_decision_report.json", decision_report)
    write_text(
        Path(REPORTS_DIR) / "stageB_refine_tail_report.md",
        _build_markdown(summary_payload={
            "decision_flags": decision_flags,
            "group_best_rows": group_best_rows,
            "best_candidate": best_tail_candidate_json,
            "init_checkpoint_path": config["input_paths"]["tail_init_checkpoint"],
        }, aligned_candidate=stageB_loader_align_refs["best_aligned_candidate_json"], b20_row=b20_row),
    )

    return {
        "summary_rows": summary_rows,
        "trace_rows": list(trace_row_map.values()),
        "group_best_rows": group_best_rows,
        "best_candidate": best_tail_candidate_json,
        "decision_flags": decision_flags,
    }
