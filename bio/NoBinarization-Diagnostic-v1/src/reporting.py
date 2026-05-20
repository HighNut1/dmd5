from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_security_scope_note(config: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "security_eval_mode": "reused_anchor_for_reference_only",
        "continuous_representation_is_protected_binary_template": False,
        "soft_or_continuous_deploy_candidate": False,
        "unknown_revocation_binary_anchor_reusable_for_continuous": False,
        "deploy_candidate": False,
        "notes": [
            "Continuous representation is not the original binary protected template.",
            "Soft, continuous, weighted, and ternary results are diagnostic upper bounds only.",
            "Unknown-key and revocation metrics cannot be inherited from hard binary CTM anchors.",
            "Checkpoint-specific security would be required before any protected-template deployment claim."
        ],
    }
    write_json(Path(config["experiment_root"]) / "results" / "security_scope_note.json", payload)
    return payload


def _fmt(value: Any) -> str:
    return "None" if value is None else str(value)


def _f(value: Any, default: float = 999.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _best(rows: list[dict[str, Any]], pred) -> dict[str, Any] | None:
    filtered = [row for row in rows if pred(row)]
    if not filtered:
        return None
    return min(filtered, key=lambda row: _f(row.get("EER")))


def build_report(config: dict[str, Any], embeddings: list[Any], rows: list[dict[str, Any]], selected_rows: list[dict[str, Any]], decision: dict[str, Any], security_note: dict[str, Any], resource: dict[str, Any]) -> None:
    r0_hard = _best(rows, lambda r: r.get("source_family") == "r0" and r.get("representation_type") == "hard_binary_sign" and not bool(r.get("selected_dims_used")))
    r0_cont = _best(rows, lambda r: r.get("source_family") == "r0" and r.get("representation_type") in {"continuous_raw_cosine", "continuous_l2norm_cosine", "continuous_euclidean"})
    best_hard = _best(rows, lambda r: r.get("representation_type") == "hard_binary_sign")
    best_soft = _best(rows, lambda r: r.get("representation_type") == "soft_tanh_beta")
    best_cont = _best(rows, lambda r: r.get("representation_type") in {"continuous_raw_cosine", "continuous_l2norm_cosine", "continuous_euclidean"})
    best_weighted = _best(rows, lambda r: r.get("representation_type") == "confidence_weighted_hamming")
    best_ternary = _best(rows, lambda r: r.get("representation_type") == "ternary_code")
    best_selected_cont = _best(selected_rows, lambda r: r.get("representation_type") in {"continuous_raw_cosine", "continuous_l2norm_cosine", "continuous_euclidean"})
    ofg_cont = _best(rows, lambda r: r.get("source_family") == "ofg_v1" and r.get("representation_type") in {"continuous_raw_cosine", "continuous_l2norm_cosine", "continuous_euclidean"})
    external_cont = _best(rows, lambda r: r.get("source_family") == "external_v1" and r.get("representation_type") in {"continuous_raw_cosine", "continuous_l2norm_cosine", "continuous_euclidean"})
    lines: list[str] = []
    lines.append("# NoBinarization-Diagnostic-v1 Report")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append("- 本轮没有训练模型，只读取已有 embeddings 并做 verification diagnostics。")
    lines.append(f"- Evaluated embeddings: `{len(embeddings)}`")
    lines.append(f"- Final-D4 selected resources available: `{resource.get('final_d4_selected_resources_available')}`")
    lines.append(f"- Best method: `{decision.get('best_method')}`")
    lines.append(f"- Best EER: `{decision.get('best_eer')}`")
    lines.append(f"- Deploy candidate: `{decision.get('deploy_candidate')}`")
    lines.append(f"- Recommend next experiment: `{decision.get('recommend_next_experiment')}`")
    lines.append("")
    lines.append("## Evaluated Checkpoints")
    lines.append("")
    for item in embeddings:
        lines.append(f"- `{item.method_id}` from `{item.source_experiment}` / `{item.checkpoint_tag}`")
    lines.append("")
    lines.append("## Best By Representation")
    lines.append("")
    lines.append("| family | method | representation | EER | AUC | allpairs EER | overlap |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for name, row in [("hard", best_hard), ("soft", best_soft), ("continuous", best_cont), ("weighted", best_weighted), ("ternary", best_ternary), ("selected_continuous", best_selected_cont)]:
        lines.append(f"| {name} | {_fmt(None if row is None else row.get('method_id'))} | {_fmt(None if row is None else row.get('representation_type'))} | {_fmt(None if row is None else row.get('EER'))} | {_fmt(None if row is None else row.get('AUC'))} | {_fmt(None if row is None else row.get('allpairs_eer'))} | {_fmt(None if row is None else row.get('overlap_proxy'))} |")
    lines.append("")
    lines.append("## Security Scope")
    lines.append("")
    for note in security_note.get("notes", []):
        lines.append(f"- {note}")
    lines.append("")
    lines.append("## Answers")
    lines.append("")
    lines.append("1. 本轮没有训练，只做评估诊断；`actually_trained=false`。")
    lines.append(f"2. 评估 checkpoint / embedding 数量：`{len(embeddings)}`，详见 `embedding_inventory.csv`。")
    lines.append(f"3. hard best `{_fmt(None if best_hard is None else best_hard.get('EER'))}`；soft best `{_fmt(None if best_soft is None else best_soft.get('EER'))}`；continuous best `{_fmt(None if best_cont is None else best_cont.get('EER'))}`；weighted best `{_fmt(None if best_weighted is None else best_weighted.get('EER'))}`；ternary best `{_fmt(None if best_ternary is None else best_ternary.get('EER'))}`。")
    lines.append(f"4. R0 continuous 是否优于 R0 hard binary：`{bool(r0_cont and r0_hard and _f(r0_cont.get('EER')) < _f(r0_hard.get('EER')))}`；R0 hard `{_fmt(None if r0_hard is None else r0_hard.get('EER'))}`，R0 continuous `{_fmt(None if r0_cont is None else r0_cont.get('EER'))}`。")
    lines.append(f"5. OFG-v1 continuous/soft 是否能弥补 hard sign 失败：`{decision.get('ofg_continuous_recovers_failure')}`；best OFG continuous `{_fmt(None if ofg_cont is None else ofg_cont.get('EER'))}`。")
    lines.append(f"6. ExternalPretrain continuous/soft 是否能弥补 hard sign 失败：`{decision.get('external_continuous_recovers_failure')}`；best external continuous `{_fmt(None if external_cont is None else external_cont.get('EER'))}`。")
    lines.append(f"7. Final-D4 selected dims 在 continuous/soft 下是否仍有优势：selected continuous helpful `{decision.get('selected_continuous_helpful')}`；best selected continuous `{_fmt(None if best_selected_cont is None else best_selected_cont.get('EER'))}`。")
    lines.append(f"8. soft / ternary / weighted 哪个最值得继续：soft `{decision.get('recommend_soft_ctm')}`，ternary `{decision.get('recommend_ternary_ctm')}`，weighted `{decision.get('recommend_confidence_weighted_ctm')}`。")
    lines.append("9. 如果 continuous 最好，仍不能直接 deploy，因为 continuous/soft 不是原 hard binary protected template，unknown/revocation 不能沿用 binary anchor。")
    lines.append(f"10. 下一步是否建议 Soft-CTM / Ternary-CTM：Soft `{decision.get('recommend_soft_ctm')}`，Ternary `{decision.get('recommend_ternary_ctm')}`。")
    lines.append(f"11. 如果所有方式都没超过 R0 hard Final-D4，是否建议停止去二值化方向：`{decision.get('recommend_stop_no_binarization')}`；stop reason `{decision.get('stop_reason')}`。")
    lines.append("")
    Path(config["experiment_root"], "reports", "no_binarization_diagnostic_report.md").write_text("\n".join(lines), encoding="utf-8")
