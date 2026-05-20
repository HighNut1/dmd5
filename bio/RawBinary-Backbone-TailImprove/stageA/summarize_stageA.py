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


def _bool(value: Any) -> bool:
    return bool(value)


def _format_float(value: Any, digits: int = 12) -> str:
    numeric = _float(value)
    return "N/A" if numeric is None else f"{numeric:.{digits}f}"


def _build_recommendation_text(flags: dict[str, bool], blocking_reasons: list[str], smoke_status: str) -> str:
    sentences = [
        "Stage A 的核心目标是把 baseline reproduction、D4 评估和训练资源定位闭环先搭起来，而不是改模型。",
        f"当前 embeddings 读取状态为 {'成功' if flags['embedding_loaded'] else '失败'}，full1024 gate 复现状态为 {'成功' if flags['full1024_reproduced'] else '失败'}。",
        f"all-pairs 与 frozen D4 的复现状态分别是 {'成功' if flags['allpairs_reproduced'] else '失败'} 和 {'成功' if flags['frozen_d4_reproduced'] else '失败或仅部分成功'}。",
        f"recomputed D4 评估链路 {'已经可运行' if flags['recomputed_d4_available'] else '尚未可用'}，这决定了后续 Stage B 是否能持续做 train-only selector 验证。",
        f"训练资源 {'已经定位到位' if flags['training_resources_found'] else '仍需人工复核'}，train-smoke 状态是 {smoke_status}。",
        "如果 Stage B 要启动，建议继续保持所有输出只写新目录，并沿用 stageA 的 wrapper 方式调用旧 backbone 代码。",
    ]
    if blocking_reasons:
        sentences.append("当前阻塞项包括：" + "；".join(blocking_reasons) + "。")
    else:
        sentences.append("当前没有硬阻塞项，可以在保持 frozen protocol 与 Final D4 不变的前提下进入后续 tail-aware loss 设计。")
    return " ".join(sentences)


def _build_markdown_report(summary_payload: dict[str, Any]) -> str:
    input_audit = summary_payload["input_resource_audit"]
    baseline = summary_payload["baseline_reproduction_summary"]
    training = summary_payload["training_resource_audit"]
    smoke = summary_payload["train_smoke_report"]
    flags = summary_payload["decision_flags"]

    full_gate = baseline.get("observed_full1024") or {}
    allpairs = baseline.get("observed_allpairs") or {}
    frozen = baseline.get("observed_frozen_d4") or {}
    recomputed = baseline.get("observed_recomputed_d4") or {}

    training_lines = []
    for key in ("likely_train_script", "likely_main_checkpoint", "likely_dataset_root"):
        if training.get(key):
            training_lines.append(f"- `{key}`: {training[key]}")
    for path in training.get("found_model_files", [])[:5]:
        training_lines.append(f"- model: `{path}`")
    for path in training.get("found_dataset_files", [])[:5]:
        training_lines.append(f"- dataset: `{path}`")

    smoke_text = (
        f"train-smoke 成功，运行了 {smoke.get('num_batches_run', 0)} 个 batch，"
        f"loss 从 {_format_float(smoke.get('loss_initial'), 6)} 到 {_format_float(smoke.get('loss_final'), 6)}，"
        f"smoke full1024 EER 为 {_format_float(smoke.get('smoke_full1024_eer'))}。"
        if smoke.get("train_smoke_status") == "success"
        else f"train-smoke 状态为 {smoke.get('train_smoke_status')}，原因：{smoke.get('failure_reason') or '未提供'}。"
    )

    return f"""# RawBinary-Backbone-TailImprove Stage A Report

## 1. 目的

本阶段只做 baseline reproduction、评估适配器重建和训练资源审计，不做 tail-aware loss，不改模型结构，不改 Final D4，不写旧目录。

## 2. 输入资源

- train embeddings: `{input_audit['train_embedding_path']}`
- test embeddings: `{input_audit['test_embedding_path']}`
- Final D4 frozen config/results/audit: 由 stageA 只读读取并在本目录内重建评估
- 训练资源审计结果: training_resources_found=`{training.get('training_resources_found')}`

{chr(10).join(training_lines) if training_lines else '- 未发现可报告的训练资源路径'}

## 3. Full1024 复现

- gate EER: {_format_float(full_gate.get('eer'))}，target={_format_float(full_gate.get('target_eer'))}，reproduced=`{full_gate.get('reproduced')}`
- all-pairs EER: {_format_float(allpairs.get('eer'))}，target={_format_float(allpairs.get('target_eer'))}，reproduced=`{allpairs.get('reproduced')}`
- overlap_proxy: {_format_float(allpairs.get('overlap_proxy'))}
- genuine/impostor gap: gate={_format_float(full_gate.get('gap'))}，all-pairs={_format_float(allpairs.get('gap'))}

## 4. Final D4 复现

- frozen D4 large_100 stolen-key EER: {_format_float(frozen.get('large_100_stolen_key_eer'))}，target={_format_float(frozen.get('large_100_stolen_key_eer_target'))}，reproduced=`{frozen.get('reproduced')}`
- recomputed D4 large_100 stolen-key EER: {_format_float(recomputed.get('large_100_stolen_key_eer'))}
- unknown-key EER: frozen={_format_float(frozen.get('unknown_key_eer'))}，recomputed={_format_float(recomputed.get('unknown_key_eer'))}
- revocation: frozen={_format_float(frozen.get('revocation'))}，recomputed={_format_float(recomputed.get('revocation'))}

## 5. Per-bit 质量

- per-bit 文件已输出到 `results/per_bit_quality.csv`
- train/test 都包含 `near_zero_ratio_010`、`genuine_flip_rate`、`impostor_diff_rate` 和 `quality_gap`
- 这些指标可直接作为 Stage B tail-aware loss 设计的参考基线

## 6. 训练资源审计

- training_resources_found=`{training.get('training_resources_found')}`
- likely_train_script=`{training.get('likely_train_script')}`
- likely_main_checkpoint=`{training.get('likely_main_checkpoint')}`
- likely_dataset_root=`{training.get('likely_dataset_root')}`
- import 风险: {"; ".join(training.get('import_risk_notes', []))}

## 7. Train-smoke

{smoke_text}

## 8. Stage B 准备情况

- eval_loop_ready=`{flags.get('eval_loop_ready')}`
- training_resources_found=`{flags.get('training_resources_found')}`
- stageB_ready=`{flags.get('stageB_ready')}`
- blocking_reasons=`{summary_payload['blocking_reasons']}`

## 9. 结论

Stage A {'通过' if flags.get('stageA_valid') else '未通过'}，{'可以' if flags.get('stageB_ready') else '暂不能'}进入 Stage B。
"""


def build_stageA_outputs(
    reproduction_payload: dict[str, Any],
    training_audit: dict[str, Any],
    smoke_report: dict[str, Any],
) -> dict[str, Any]:
    input_audit = reproduction_payload["input_audit"]
    baseline_summary = reproduction_payload["baseline_summary"]
    full_eval = reproduction_payload["full1024_eval"] or {}
    d4_eval = reproduction_payload["d4_eval"] or {}
    gate_row = full_eval.get("gate_row", {})
    allpairs_row = full_eval.get("allpairs_row", {})
    frozen_row = d4_eval.get("frozen_row", {})
    recomputed_row = d4_eval.get("recomputed_row", {})

    embedding_loaded = bool(input_audit.get("stageA_valid"))
    full1024_reproduced = bool(gate_row.get("reproduced"))
    allpairs_reproduced = bool(allpairs_row.get("reproduced"))
    frozen_d4_reproduced = bool(frozen_row.get("reproduced"))
    recomputed_d4_available = bool(recomputed_row.get("status") == "ok")
    eval_loop_ready = bool(embedding_loaded and full1024_reproduced and allpairs_reproduced and recomputed_d4_available)
    training_resources_found = bool(training_audit.get("training_resources_found"))
    train_smoke_attempted = bool(smoke_report.get("train_smoke_attempted"))
    train_smoke_passed = bool(smoke_report.get("train_smoke_status") == "success")

    blocking_reasons: list[str] = []
    if not embedding_loaded:
        blocking_reasons.append("embeddings 未成功读取")
    if not full1024_reproduced:
        blocking_reasons.append("full1024 gate 未复现")
    if not allpairs_reproduced:
        blocking_reasons.append("all-pairs 未复现")
    if not frozen_d4_reproduced:
        blocking_reasons.append("frozen D4 未复现")
    if not recomputed_d4_available:
        blocking_reasons.append("recomputed D4 不可用")
    if not training_resources_found:
        blocking_reasons.append("训练资源未完全定位")

    stageA_valid = bool(embedding_loaded and full1024_reproduced and allpairs_reproduced and frozen_d4_reproduced)
    stageB_ready = bool(stageA_valid and recomputed_d4_available and training_resources_found)
    need_manual_training_resource_check = bool(not training_resources_found or smoke_report.get("train_smoke_status") in {"failed", "skipped"})

    decision_flags = {
        "stageA_valid": stageA_valid,
        "embedding_loaded": embedding_loaded,
        "full1024_reproduced": full1024_reproduced,
        "allpairs_reproduced": allpairs_reproduced,
        "frozen_d4_reproduced": frozen_d4_reproduced,
        "recomputed_d4_available": recomputed_d4_available,
        "eval_loop_ready": eval_loop_ready,
        "training_resources_found": training_resources_found,
        "train_smoke_attempted": train_smoke_attempted,
        "train_smoke_passed": train_smoke_passed,
        "stageB_ready": stageB_ready,
        "need_manual_training_resource_check": need_manual_training_resource_check,
    }

    summary_row = {
        "stage": "StageA",
        "train_samples": input_audit.get("train_num_samples"),
        "test_samples": input_audit.get("test_num_samples"),
        "train_users": input_audit.get("train_num_users"),
        "test_users": input_audit.get("test_num_users"),
        "embedding_dim": input_audit.get("embedding_dim"),
        "full1024_gate_eer_observed": gate_row.get("eer"),
        "full1024_gate_eer_target": gate_row.get("target_eer"),
        "full1024_gate_reproduced": gate_row.get("reproduced"),
        "allpairs_eer_observed": allpairs_row.get("eer"),
        "allpairs_eer_target": allpairs_row.get("target_eer"),
        "allpairs_reproduced": allpairs_row.get("reproduced"),
        "overlap_proxy_observed": allpairs_row.get("overlap_proxy"),
        "frozen_d4_eer_observed": frozen_row.get("large_100_stolen_key_eer"),
        "frozen_d4_eer_target": frozen_row.get("large_100_stolen_key_eer_target"),
        "frozen_d4_reproduced": frozen_row.get("reproduced"),
        "recomputed_d4_eer_observed": recomputed_row.get("large_100_stolen_key_eer"),
        "unknown_key_eer": frozen_row.get("unknown_key_eer"),
        "revocation": frozen_row.get("revocation"),
        "eval_loop_ready": eval_loop_ready,
        "training_resources_found": training_resources_found,
        "train_smoke_status": smoke_report.get("train_smoke_status"),
        "stageB_ready": stageB_ready,
        "notes": " | ".join(blocking_reasons) if blocking_reasons else "Stage A baseline reproduction and train/eval audit passed",
    }

    decision_report = {
        "generated_utc": now_utc_iso(),
        "answers": {
            "1_embeddings_successfully_loaded": embedding_loaded,
            "2_full1024_gate_reproduced": full1024_reproduced,
            "3_all_pairs_reproduced": allpairs_reproduced,
            "4_frozen_d4_reproduced": frozen_d4_reproduced,
            "5_recomputed_d4_runnable": recomputed_d4_available,
            "6_training_resources_found": training_resources_found,
            "7_train_smoke_status": smoke_report.get("train_smoke_status"),
            "8_stageB_can_start": stageB_ready,
            "9_blocking_reasons": blocking_reasons,
        },
        "decision_flags": decision_flags,
        "recommendation_text": _build_recommendation_text(decision_flags, blocking_reasons, str(smoke_report.get("train_smoke_status"))),
    }

    summary_payload = {
        "generated_utc": now_utc_iso(),
        "input_resource_audit": input_audit,
        "baseline_reproduction_summary": baseline_summary,
        "training_resource_audit": training_audit,
        "train_smoke_report": smoke_report,
        "decision_flags": decision_flags,
        "blocking_reasons": blocking_reasons,
        "summary_row": summary_row,
    }

    write_json(Path(RESULTS_DIR) / "stageA_summary.json", summary_payload)
    write_csv(Path(RESULTS_DIR) / "stageA_summary.csv", [summary_row])
    write_json(Path(RESULTS_DIR) / "stageA_decision_report.json", decision_report)
    write_text(Path(REPORTS_DIR) / "stageA_report.md", _build_markdown_report(summary_payload))
    return summary_payload | {"decision_report": decision_report}

