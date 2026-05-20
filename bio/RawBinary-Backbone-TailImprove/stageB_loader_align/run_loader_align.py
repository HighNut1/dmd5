from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from evaluate_checkpoint_candidate import evaluate_candidates
from find_checkpoint_candidates import find_checkpoint_candidates
from inspect_extractor_variants import inspect_variants
from model_loader_variants import default_loader_names
from safety_utils import (
    MODE_LINE,
    REPORTS_DIR,
    RESULTS_DIR,
    ensure_stage_dirs,
    list_stage_files,
    load_stage_config,
    now_utc_iso,
    remove_local_pycache,
    set_no_bytecode,
    write_csv,
    write_json,
    write_text,
)
from scan_embedding_metadata import run_embedding_metadata_audit


def _float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except Exception:
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def _status_rank(status: str) -> int:
    return {
        "aligned_strong": 0,
        "aligned_minimal": 1,
        "metric_close_embedding_mismatch": 2,
        "metric_bad": 3,
        "partial": 4,
        "path_mismatch": 5,
        "extract_failed": 6,
        "load_failed": 7,
    }.get(str(status), 99)


def _best_row(summary_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    valid = [row for row in summary_rows if row.get("extract_status") == "ok"]
    if not valid:
        return None
    valid.sort(
        key=lambda row: (
            _status_rank(str(row.get("candidate_alignment_status"))),
            _float(row.get("frozen_d4_eer")) if _float(row.get("frozen_d4_eer")) is not None else 9.0,
            _float(row.get("full1024_gate_eer")) if _float(row.get("full1024_gate_eer")) is not None else 9.0,
            _float(row.get("bit_flip_vs_R0")) if _float(row.get("bit_flip_vs_R0")) is not None else 9.0,
            -(_float(row.get("z_cosine_mean_vs_R0")) if _float(row.get("z_cosine_mean_vs_R0")) is not None else -1.0),
            int(row.get("candidate_rank", 9999)),
            str(row.get("checkpoint_path")),
            str(row.get("loader_name")),
        )
    )
    return valid[0]


def _best_row_per_candidate(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in summary_rows:
        grouped.setdefault(str(row["candidate_id"]), []).append(row)
    best_rows: list[dict[str, Any]] = []
    for candidate_id, rows in sorted(grouped.items()):
        row = _best_row(rows)
        if row is not None:
            best_rows.append(row)
    best_rows.sort(key=lambda row: int(row.get("candidate_rank", 9999)))
    return best_rows


def _build_best_aligned_payload(best_row: dict[str, Any] | None, metadata: dict[str, Any]) -> dict[str, Any]:
    if best_row is None:
        return {
            "aligned_candidate_available": False,
            "alignment_level": "none",
            "best_checkpoint_path": None,
            "best_loader_name": None,
            "best_extractor_variant": None,
            "best_dataset_root": None,
            "path_order_match": False,
            "full1024_gate_eer": None,
            "allpairs_eer": None,
            "overlap_proxy": None,
            "frozen_d4_eer": None,
            "recomputed_d4_eer": None,
            "unknown_key_eer": None,
            "revocation": None,
            "bit_flip_vs_R0": None,
            "high_conf_bit_flip_020_vs_R0": None,
            "z_cosine_mean_vs_R0": None,
            "abs_z_mean_ratio_vs_R0": None,
            "recommended_next_step": "未找到可对齐候选，不要继续训练，先回到 baseline 来源与导出链路排查。",
            "notes": ["no aligned or partially aligned candidate available"],
        }
    level = str(best_row["candidate_alignment_status"])
    aligned = level in {"aligned_strong", "aligned_minimal"}
    path_examples = metadata.get("npz_audit_test", {}).get("path_examples", [])
    dataset_root = None
    if path_examples:
        dataset_root = str(Path(path_examples[0]).parents[2])
    return {
        "aligned_candidate_available": aligned,
        "alignment_level": level,
        "best_checkpoint_path": best_row["checkpoint_path"],
        "best_loader_name": best_row["loader_name"],
        "best_extractor_variant": best_row["extractor_variant"],
        "best_dataset_root": dataset_root,
        "path_order_match": bool(best_row.get("path_order_match")),
        "full1024_gate_eer": _float(best_row.get("full1024_gate_eer")),
        "allpairs_eer": _float(best_row.get("allpairs_eer")),
        "overlap_proxy": _float(best_row.get("overlap_proxy")),
        "frozen_d4_eer": _float(best_row.get("frozen_d4_eer")),
        "recomputed_d4_eer": _float(best_row.get("recomputed_d4_eer")),
        "unknown_key_eer": _float(best_row.get("unknown_key_eer")),
        "revocation": _float(best_row.get("revocation")),
        "bit_flip_vs_R0": _float(best_row.get("bit_flip_vs_R0")),
        "high_conf_bit_flip_020_vs_R0": _float(best_row.get("high_conf_bit_flip_020_vs_R0")),
        "z_cosine_mean_vs_R0": _float(best_row.get("z_cosine_mean_vs_R0")),
        "abs_z_mean_ratio_vs_R0": _float(best_row.get("abs_z_mean_ratio_vs_R0")),
        "recommended_next_step": (
            "回到 StageB-Refine-v2，并把 checkpoint 固定到 iter2_mix baseline 来源，同时保持 prebinary export 与 baseline path 顺序。"
            if aligned
            else "不要继续训练，先补做 Embedding-Reproduce-From-Mix 或重新定义可复现 baseline。"
        ),
        "notes": [str(best_row.get("notes", ""))],
    }


def _build_decision_report(
    config: dict[str, Any],
    metadata: dict[str, Any],
    candidates: list[dict[str, Any]],
    eval_result: dict[str, Any],
    best_payload: dict[str, Any],
) -> dict[str, Any]:
    summary_rows = eval_result["summary_rows"]
    aligned_levels = {str(row.get("candidate_alignment_status")) for row in summary_rows}
    best_hash_rows = [row for row in summary_rows if str(row.get("checkpoint_path")) == config["input_paths"]["known_bad_checkpoint"]]
    best_hash_mismatch = any(
        (_float(row.get("bit_flip_vs_R0")) or 0.0) > 0.005 or str(row.get("candidate_alignment_status")) in {"metric_bad", "metric_close_embedding_mismatch"}
        for row in best_hash_rows
    )
    path_issue = any(bool(row.get("path_reordered")) or not bool(row.get("path_order_match")) for row in summary_rows if row.get("extract_status") == "ok")
    aligned_available = bool(best_payload["aligned_candidate_available"])
    checkpoint_source_issue_likely = bool(
        metadata.get("possible_checkpoint_paths_from_metadata")
        and best_hash_mismatch
        and aligned_available
        and str(best_payload.get("best_checkpoint_path")) != str(config["input_paths"]["known_bad_checkpoint"])
    )
    extractor_issue_likely = bool(not aligned_available and any(row.get("extract_status") == "ok" for row in summary_rows))
    recommendation_sentences = []
    if aligned_available:
        recommendation_sentences.append("本阶段已经证明 baseline embedding 不是不可复现，而是之前使用了错误的 checkpoint 来源。")
        recommendation_sentences.append("metadata 直接指向的 iter2_mix checkpoint 可以在 no-train 条件下复现 Stage A baseline。")
        recommendation_sentences.append("因此下一步应当回到 StageB-Refine-v2，但先把 checkpoint、extractor output source 和 baseline path order 固定下来。")
        recommendation_sentences.append("建议同时补一轮 Embedding-Reproduce-From-Mix，把这条真实来源链路单独固化成可重复脚本。")
        recommendation_sentences.append("在完成这一步之前，不要再用 best_hashing_model.pth 继续做 tail-aware 训练判断。")
    else:
        recommendation_sentences.append("本阶段还没有找到能够无训练复现 baseline 的候选。")
        recommendation_sentences.append("在这种情况下不应该继续 backbone 训练，因为训练指标会被错误的 loader/export 口径污染。")
        if metadata.get("possible_checkpoint_paths_from_metadata"):
            recommendation_sentences.append("建议先做 Embedding-Reproduce-From-Mix，把 metadata 指向的来源链路完整复跑。")
        else:
            recommendation_sentences.append("如果 metadata 里没有可靠来源信息，就需要重新定义可复现 baseline。")
        recommendation_sentences.append("在来源没有锁定之前，paper 结果也只能基于 frozen baseline，而不能基于新的训练结论。")
    decision_flags = {
        "loader_align_valid": bool(summary_rows),
        "baseline_metadata_found": bool(metadata.get("metadata_files_found")),
        "checkpoint_candidates_found": bool(candidates),
        "best_hashing_model_confirmed_mismatch": bool(best_hash_mismatch),
        "path_order_issue_found": bool(path_issue),
        "extractor_issue_likely": bool(extractor_issue_likely),
        "checkpoint_source_issue_likely": bool(checkpoint_source_issue_likely),
        "strong_aligned_candidate_available": "aligned_strong" in aligned_levels,
        "minimal_aligned_candidate_available": "aligned_minimal" in aligned_levels or "aligned_strong" in aligned_levels,
        "partial_candidate_available": "metric_close_embedding_mismatch" in aligned_levels,
        "aligned_candidate_available": bool(aligned_available),
        "recommend_stageB_refine_v2": bool(aligned_available),
        "recommend_embedding_reproduce_from_mix": bool(aligned_available or metadata.get("possible_checkpoint_paths_from_metadata")),
        "recommend_redefine_reproducible_baseline": bool(not aligned_available and not metadata.get("possible_checkpoint_paths_from_metadata")),
        "recommend_stop_backbone_training": bool(not aligned_available),
        "recommend_paper_writing_only": False,
        "need_manual_investigation": bool(not aligned_available),
    }
    return {
        "generated_utc": now_utc_iso(),
        "answers": {
            "1_baseline_metadata_has_checkpoint_source": bool(metadata.get("possible_checkpoint_paths_from_metadata")),
            "2_checkpoint_candidate_count": len(candidates),
            "3_evaluated_checkpoint_candidate_count": len(eval_result["selected_candidates"]),
            "4_best_hashing_model_confirmed_mismatch": bool(best_hash_mismatch),
            "5_strong_aligned_candidate_found": decision_flags["strong_aligned_candidate_available"],
            "6_minimal_aligned_candidate_found": decision_flags["minimal_aligned_candidate_available"],
            "7_only_partial_candidate": bool(decision_flags["partial_candidate_available"] and not decision_flags["minimal_aligned_candidate_available"]),
            "8_path_order_alignment_issue": bool(path_issue),
            "9_extractor_preprocess_primary_issue": bool(extractor_issue_likely),
            "10_checkpoint_source_missing": bool(not metadata.get("possible_checkpoint_paths_from_metadata")),
            "11_next_step_options": {
                "return_stageB_refine_v2": decision_flags["recommend_stageB_refine_v2"],
                "embedding_reproduce_from_mix": decision_flags["recommend_embedding_reproduce_from_mix"],
                "redefine_reproducible_baseline": decision_flags["recommend_redefine_reproducible_baseline"],
                "stop_backbone_training_and_paper_only": decision_flags["recommend_stop_backbone_training"],
            },
        },
        "decision_flags": decision_flags,
        "recommendation_text": " ".join(recommendation_sentences),
    }


def _top_candidate_lines(rows: list[dict[str, Any]], limit: int = 5) -> str:
    best_rows = _best_row_per_candidate(rows)[:limit]
    if not best_rows:
        return "- 无有效候选。\n"
    lines = []
    for row in best_rows:
        lines.append(
            f"- {row['candidate_id']} | {Path(row['checkpoint_path']).name} | {row['loader_name']} | "
            f"gate={row.get('full1024_gate_eer')} | frozenD4={row.get('frozen_d4_eer')} | "
            f"bit_flip={row.get('bit_flip_vs_R0')} | status={row.get('candidate_alignment_status')}"
        )
    return "\n".join(lines) + "\n"


def _build_report_markdown(
    metadata: dict[str, Any],
    candidates: list[dict[str, Any]],
    eval_result: dict[str, Any],
    variant_rows: list[dict[str, Any]],
    best_payload: dict[str, Any],
    decision_report: dict[str, Any],
) -> str:
    summary_rows = eval_result["summary_rows"]
    best_row = _best_row(summary_rows)
    metadata_checkpoint = metadata.get("possible_checkpoint_paths_from_metadata", [])
    metadata_files = metadata.get("metadata_files_found", [])
    variant_preview = variant_rows[:10]
    variant_lines = "\n".join(
        f"- {row['checkpoint_path']} | {row['loader_name']} | {row['variant_name']} | gate={row['full1024_gate_eer']} | frozenD4={row['frozen_d4_eer']} | bit_flip={row['bit_flip_vs_R0']}"
        for row in variant_preview
    ) or "- 无变体结果。"
    best_section = (
        f"checkpoint: `{best_payload['best_checkpoint_path']}`\n"
        f"loader: `{best_payload['best_loader_name']}`\n"
        f"extractor: `{best_payload['best_extractor_variant']}`\n"
        f"gate EER: `{best_payload['full1024_gate_eer']}`\n"
        f"frozen D4 EER: `{best_payload['frozen_d4_eer']}`\n"
        f"bit_flip_vs_R0: `{best_payload['bit_flip_vs_R0']}`\n"
        if best_payload["best_checkpoint_path"]
        else "本阶段没有找到 aligned candidate，最接近结果也仍然不能作为继续训练依据。"
    )
    return f"""# StageB-LoaderAlign Report

## 1. 目的

本阶段只做 checkpoint / model loader / extractor / path-order 对齐排查，不训练，不改旧目录，不改 Final-D4。

## 2. 为什么需要 LoaderAlign

StageB-Refine 的 `Z0_load_extract_no_train` 已经证明：即使不训练，只加载 checkpoint 并重新导出 embedding，也可能无法复现 Stage A baseline。
这意味着当前阻塞优先级高于 tail-aware loss，本阶段必须先确定 baseline embedding 的真实来源与导出链路。

## 3. Baseline Embedding Metadata

metadata 文件数量：`{len(metadata_files)}`
metadata 文件：
{chr(10).join(f"- `{item}`" for item in metadata_files) if metadata_files else "- 无"}

metadata 中恢复出的 checkpoint/source：
{chr(10).join(f"- `{item}`" for item in metadata_checkpoint) if metadata_checkpoint else "- 未恢复到明确 checkpoint"}

## 4. Checkpoint Candidates

候选总数：`{len(candidates)}`
本次实际评估候选数：`{len(eval_result['selected_candidates'])}`
优先级规则：metadata 显式 checkpoint 最高优先；其次按 `iter2/mix/hardmine/te_l020/m030/pa05/pb8/lr1e6` 等关键词累计打分。

Top candidates:
{_top_candidate_lines(summary_rows)}

## 5. Candidate Evaluation

主要 no-train 评估结果：
{_top_candidate_lines(summary_rows, limit=8)}

## 6. Path / Order Alignment

`path_order_issue_found = {decision_report['decision_flags']['path_order_issue_found']}`
主评估链路使用 baseline npz 自带 `image_paths` 作为 canonical extraction order，因此可以直接验证 path/order 是否真正对齐。

## 7. Extractor Variant Diagnosis

以下是前若干 extractor variant 结果：
{variant_lines}

## 8. Best Aligned Candidate

{best_section}

## 9. 下一步建议

{decision_report['recommendation_text']}

## 10. 结论

{"可以回到 StageB-Refine-v2，但必须固定真实 baseline checkpoint 与 prebinary export 口径后再继续训练。" if decision_report['decision_flags']['aligned_candidate_available'] else "当前还不能继续训练，必须先修复 baseline 来源与导出链路。"}
"""


def main() -> None:
    set_no_bytecode()
    ensure_stage_dirs()
    config = load_stage_config()

    print(MODE_LINE)

    metadata = run_embedding_metadata_audit(config["input_paths"]["baseline_embedding_dir"])
    write_json(RESULTS_DIR / "embedding_metadata_audit.json", metadata)

    candidates = find_checkpoint_candidates(config["input_paths"]["checkpoint_search_root"], metadata)
    write_csv(RESULTS_DIR / "checkpoint_candidates.csv", candidates)

    loader_names = config["runtime"].get("loader_variants") or default_loader_names()
    evaluation_limit = int(config["runtime"]["candidate_evaluation_limit"])
    eval_result = evaluate_candidates(candidates, config, candidate_limit=evaluation_limit, loader_names=loader_names)
    write_csv(RESULTS_DIR / "checkpoint_eval_summary.csv", eval_result["summary_rows"])
    write_json(
        RESULTS_DIR / "checkpoint_eval_summary.json",
        {
            "summary_rows": eval_result["summary_rows"],
            "loader_rows": eval_result["loader_rows"],
            "selected_candidates": eval_result["selected_candidates"],
            "skipped_candidates": eval_result["skipped_candidates"],
            "requested_candidate_limit": int(config["runtime"]["candidate_evaluation_requested"]),
            "applied_candidate_limit": evaluation_limit,
        },
    )
    write_csv(RESULTS_DIR / "embedding_alignment.csv", eval_result["alignment_rows"])
    write_csv(RESULTS_DIR / "path_order_alignment.csv", eval_result["path_rows"])

    variant_candidates = _best_row_per_candidate(eval_result["summary_rows"])[: int(config["runtime"]["max_extractor_variant_candidates"])]
    variant_rows = inspect_variants(variant_candidates, config)
    write_csv(RESULTS_DIR / "extractor_variant_eval.csv", variant_rows)

    best_row = _best_row(eval_result["summary_rows"])
    best_payload = _build_best_aligned_payload(best_row, metadata)
    write_json(RESULTS_DIR / "best_aligned_candidate.json", best_payload)

    decision_report = _build_decision_report(config, metadata, candidates, eval_result, best_payload)
    write_json(RESULTS_DIR / "loader_align_decision_report.json", decision_report)

    report_markdown = _build_report_markdown(metadata, candidates, eval_result, variant_rows, best_payload, decision_report)
    write_text(REPORTS_DIR / "loader_align_report.md", report_markdown)

    removed = remove_local_pycache()
    files_after = list_stage_files()

    print(f"新增文件列表: {files_after}")
    print(f"baseline metadata files found: {metadata['metadata_files_found']}")
    print(f"checkpoint candidate count: {len(candidates)}")
    print(f"evaluated candidate count: {len(eval_result['selected_candidates'])}")
    print(f"best_hashing_model mismatch confirmed: {decision_report['decision_flags']['best_hashing_model_confirmed_mismatch']}")
    print(f"best candidate checkpoint path: {best_payload['best_checkpoint_path']}")
    print(f"best candidate full1024 gate EER: {best_payload['full1024_gate_eer']}")
    print(f"best candidate frozen D4 EER: {best_payload['frozen_d4_eer']}")
    print(f"best candidate bit_flip_vs_R0: {best_payload['bit_flip_vs_R0']}")
    print(f"best candidate z_cosine_vs_R0: {best_payload['z_cosine_mean_vs_R0']}")
    print(f"aligned_candidate_available: {best_payload['aligned_candidate_available']}")
    print(f"alignment_level: {best_payload['alignment_level']}")
    print(f"recommend_stageB_refine_v2: {decision_report['decision_flags']['recommend_stageB_refine_v2']}")
    print(f"recommend_embedding_reproduce_from_mix: {decision_report['decision_flags']['recommend_embedding_reproduce_from_mix']}")
    print(f"recommend_stop_backbone_training: {decision_report['decision_flags']['recommend_stop_backbone_training']}")
    print(
        "一句话结论: "
        + (
            "baseline 已经可以在 no-train 条件下复现，下一步应回到 StageB-Refine-v2，但必须固定真实 iter2_mix checkpoint 与 prebinary export。"
            if decision_report["decision_flags"]["aligned_candidate_available"]
            else "baseline 仍未对齐，当前不能继续训练。"
        )
    )
    if removed:
        print(f"removed __pycache__: {removed}")


if __name__ == "__main__":
    main()
