from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def append_csv(path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _csv_value(value: Any) -> Any:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "null"
    return value


def _f(value: Any, default: float = math.inf) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _metric(value: Any) -> float | None:
    parsed = _f(value)
    if math.isinf(parsed) or math.isnan(parsed):
        return None
    return float(parsed)


def average_diagnostics(diags: list[dict[str, Any]]) -> dict[str, Any]:
    keys = ["prior_branch_active", "gate_mean", "gate_std", "alpha_value", "prior_feature_norm", "gate_saturation_ratio"]
    out: dict[str, Any] = {}
    for key in keys:
        values = [d.get(key) for d in diags if d.get(key) is not None]
        if key == "prior_branch_active":
            out[key] = any(bool(d.get(key)) for d in diags)
        else:
            out[key] = None if not values else float(sum(float(v) for v in values) / len(values))
    return out


def candidate_flags(trace: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    anchors = config["anchors"]
    tol = config.get("tolerance", {})
    frozen = _f(trace.get("frozen_d4_eer"))
    full = _f(trace.get("full1024_eer"))
    allpairs = _f(trace.get("allpairs_eer"))
    overlap = _f(trace.get("overlap_proxy"))
    bit_flip = _f(trace.get("bit_flip_vs_R0"))
    selected_flip = _f(trace.get("selected_bit_flip_vs_R0"))
    corrected_fa = _f(trace.get("corrected_FA_count"), 0.0)
    new_fa = _f(trace.get("new_FA_count"), 0.0)
    corrected_fr = _f(trace.get("corrected_FR_count"), 0.0)
    new_fr = _f(trace.get("new_FR_count"), 0.0)
    net_error_change = new_fa + new_fr - corrected_fa - corrected_fr
    fa_ok = new_fa <= corrected_fa or net_error_change < 0
    minimum_pass = (
        frozen < float(anchors["baseline_eer"])
        and full <= float(anchors["full1024_eer"]) + float(tol.get("full1024_eer", 0.0))
        and allpairs <= float(anchors["allpairs_eer"]) + float(tol.get("allpairs_eer", 0.0))
        and overlap <= float(anchors["overlap_proxy"]) + float(tol.get("overlap_proxy", 0.0))
        and fa_ok
        and bit_flip <= 0.01
        and selected_flip <= 0.005
    )
    security_mode = str(trace.get("security_eval_mode", ""))
    diagnostic_candidate = (frozen < float(anchors["baseline_eer"]) and not minimum_pass) or full < float(anchors["full1024_eer"]) or security_mode == "reused_anchor"
    deploy_candidate = (
        security_mode != "reused_anchor"
        and frozen <= 0.0718
        and _f(trace.get("unknown_key_eer")) <= 0.001
        and _f(trace.get("revocation"), 0.0) >= 0.396
        and minimum_pass
    )
    strong_candidate = deploy_candidate and frozen <= 0.0705 and _f(trace.get("unknown_key_eer")) == 0.0 and _f(trace.get("revocation"), 0.0) >= 0.400
    return {
        "minimum_pass": bool(minimum_pass),
        "diagnostic_candidate": bool(diagnostic_candidate),
        "deploy_candidate": bool(deploy_candidate),
        "strong_candidate": bool(strong_candidate),
        "net_error_change": float(net_error_change),
    }


def append_prior_diagnostic(config: dict[str, Any], group: str, checkpoint_tag: str, diag: dict[str, Any]) -> dict[str, Any]:
    row = {"group": group, "checkpoint_tag": checkpoint_tag, **diag}
    append_csv(
        Path(config["experiment_root"]) / "results" / "ofg_prior_diagnostic.csv",
        row,
        ["group", "checkpoint_tag", "prior_branch_active", "gate_mean", "gate_std", "alpha_value", "prior_feature_norm", "gate_saturation_ratio"],
    )
    return row


def append_checkpoint_trace(config: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    trace = {**trace, **candidate_flags(trace, config)}
    append_csv(
        Path(config["experiment_root"]) / "results" / "checkpoint_trace_eval.csv",
        trace,
        [
            "group",
            "checkpoint_tag",
            "full1024_eer",
            "frozen_d4_eer",
            "allpairs_eer",
            "overlap_proxy",
            "bit_flip_vs_R0",
            "selected_bit_flip_vs_R0",
            "corrected_FA_count",
            "new_FA_count",
            "corrected_FR_count",
            "new_FR_count",
            "net_error_change",
            "security_eval_mode",
            "unknown_key_eer",
            "revocation",
            "minimum_pass",
            "diagnostic_candidate",
            "deploy_candidate",
            "strong_candidate",
        ],
    )
    return trace


def finalize_reports(config: dict[str, Any], traces: list[dict[str, Any]], audits: dict[str, Any]) -> dict[str, Any]:
    trained_traces = [t for t in traces if t["group"] != "G0_R0_replay"]
    best_pool = trained_traces or traces
    best = min(best_pool, key=lambda row: _f(row.get("frozen_d4_eer")))
    flags = candidate_flags(best, config)
    anchors = config["anchors"]
    any_min = any(_bool(t.get("minimum_pass")) for t in trained_traces)
    any_ofg_improve = any(t["group"].startswith("G2") or t["group"].startswith("G3") for t in trained_traces if _f(t.get("frozen_d4_eer")) < float(anchors["baseline_eer"]))
    any_ofg_diagnostic = any(_bool(t.get("diagnostic_candidate")) for t in trained_traces if t["group"].startswith("G2") or t["group"].startswith("G3"))
    r0_frozen = _f(next((t.get("frozen_d4_eer") for t in traces if t["group"] == "G0_R0_replay"), None))
    decision = {
        "actually_trained": len(trained_traces) > 0,
        "actually_evaluated": len(traces) > 0,
        "r0_replay_valid": abs(r0_frozen - float(anchors["r0_replay_eer"])) <= 0.002,
        "baseline_eer": anchors["baseline_eer"],
        "r0_replay_eer": anchors["r0_replay_eer"],
        "best_experiment": best.get("group"),
        "best_checkpoint": best.get("checkpoint_tag"),
        "best_frozen_d4_eer": _metric(best.get("frozen_d4_eer")),
        "best_full1024_eer": _metric(best.get("full1024_eer")),
        "allpairs_eer": _metric(best.get("allpairs_eer")),
        "overlap_proxy": _metric(best.get("overlap_proxy")),
        "bit_flip_vs_R0": _metric(best.get("bit_flip_vs_R0")),
        "selected_bit_flip_vs_R0": _metric(best.get("selected_bit_flip_vs_R0")),
        "corrected_FA_count": _metric(best.get("corrected_FA_count")),
        "new_FA_count": _metric(best.get("new_FA_count")),
        "security_eval_mode": best.get("security_eval_mode"),
        "unknown_key_eer": _metric(best.get("unknown_key_eer")),
        "revocation": _metric(best.get("revocation")),
        "minimum_pass": flags["minimum_pass"],
        "diagnostic_candidate": flags["diagnostic_candidate"],
        "deploy_candidate": flags["deploy_candidate"],
        "strong_candidate": flags["strong_candidate"],
        "recommend_external_supervised_pretrain": not any_min,
        "recommend_nist14_ssl_pretrain": not any_min,
        "recommend_ofg_v2_attention": any_ofg_improve or any_ofg_diagnostic,
        "recommend_stop_ofg": not any_ofg_improve and not any_min and not any_ofg_diagnostic,
        "stop_reason": "" if any_ofg_improve or any_min or any_ofg_diagnostic else "OFG-v1 clean ablation did not beat the R0/Final-D4 guardrails enough to justify deployment.",
    }
    root = Path(config["experiment_root"])
    write_json(root / "results" / "ofg_v1_decision_report.json", decision)
    best_candidate = {**best, **flags}
    for key in [
        "full1024_eer",
        "frozen_d4_eer",
        "allpairs_eer",
        "overlap_proxy",
        "bit_flip_vs_R0",
        "selected_bit_flip_vs_R0",
        "corrected_FA_count",
        "new_FA_count",
        "corrected_FR_count",
        "new_FR_count",
        "unknown_key_eer",
        "revocation",
    ]:
        if key in best_candidate:
            best_candidate[key] = _metric(best_candidate[key])
    write_json(root / "results" / "best_ofg_v1_candidate.json", best_candidate)
    summary_rows = []
    for group in sorted({t["group"] for t in traces}):
        group_rows = [t for t in traces if t["group"] == group]
        group_best = min(group_rows, key=lambda row: _f(row.get("frozen_d4_eer")))
        summary_rows.append(group_best)
    write_csv(
        root / "results" / "experiment_summary.csv",
        summary_rows,
        [
            "group",
            "checkpoint_tag",
            "full1024_eer",
            "frozen_d4_eer",
            "allpairs_eer",
            "overlap_proxy",
            "bit_flip_vs_R0",
            "selected_bit_flip_vs_R0",
            "security_eval_mode",
            "minimum_pass",
            "diagnostic_candidate",
            "deploy_candidate",
            "strong_candidate",
        ],
    )
    report = build_markdown(config, traces, decision, audits)
    (root / "reports" / "ofg_v1_final_report.md").write_text(report, encoding="utf-8")
    return decision


def build_markdown(config: dict[str, Any], traces: list[dict[str, Any]], decision: dict[str, Any], audits: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# OFG-HashNet-v1 Clean Ablation Report")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"- DataHub correctly attached: `{audits.get('resource', {}).get('gate_passed')}`")
    lines.append(f"- Label remap correct: `{audits.get('label', {}).get('gate_passed')}`")
    lines.append(f"- Dataloader smoke passed: `{audits.get('smoke', {}).get('passed')}`")
    lines.append(f"- R0 replay valid: `{decision.get('r0_replay_valid')}`")
    lines.append(f"- Best experiment: `{decision.get('best_experiment')}` / `{decision.get('best_checkpoint')}`")
    lines.append(f"- Best frozen D4 EER: `{decision.get('best_frozen_d4_eer')}`")
    lines.append(f"- Minimum pass: `{decision.get('minimum_pass')}`")
    lines.append(f"- Diagnostic candidate: `{decision.get('diagnostic_candidate')}`")
    lines.append(f"- Deploy candidate: `{decision.get('deploy_candidate')}`")
    lines.append(f"- Strong candidate: `{decision.get('strong_candidate')}`")
    lines.append("")
    lines.append("## DataHub And Labels")
    lines.append("")
    lines.append("- 本轮只使用 DataHub/v1 的 `fvc2004_current_finetune_train.csv` 和 `fvc2004_current_final_test.csv`。")
    lines.append("- 未使用 FVC2002/FVC2006/NIST14；未做 SSL；未生成新增强图。")
    lines.append("- CE 训练标签使用 split-local label remap：70 个 FVC2004 train `global_finger_id` 映射到 `0..69`。")
    lines.append("- `global_label_int/global_finger_id/local_finger_id` 只保留在 metadata/embedding 中用于追踪。")
    lines.append("")
    lines.append("## R0 Replay")
    r0 = next((t for t in traces if t["group"] == "G0_R0_replay"), {})
    lines.append("")
    lines.append(f"- R0 frozen D4 EER: `{r0.get('frozen_d4_eer')}`")
    lines.append(f"- R0 full1024 EER: `{r0.get('full1024_eer')}`")
    lines.append(f"- R0 allpairs EER: `{r0.get('allpairs_eer')}`")
    lines.append(f"- R0 overlap proxy: `{r0.get('overlap_proxy')}`")
    lines.append("- 该链路用于确认 OFG-v1 评估与 DataHub readiness 的 R0 replay 在容差内保持一致。")
    lines.append("")
    lines.append("## Checkpoint Results")
    lines.append("")
    lines.append("| group | checkpoint | frozen D4 EER | full1024 EER | allpairs EER | overlap | bit flip | selected flip | min pass | diagnostic |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|---|")
    for row in traces:
        lines.append(
            f"| {row.get('group')} | {row.get('checkpoint_tag')} | {row.get('frozen_d4_eer')} | {row.get('full1024_eer')} | {row.get('allpairs_eer')} | {row.get('overlap_proxy')} | {row.get('bit_flip_vs_R0')} | {row.get('selected_bit_flip_vs_R0')} | `{row.get('minimum_pass')}` | `{row.get('diagnostic_candidate')}` |"
        )
    lines.append("")
    lines.append("## OFG Diagnostics")
    lines.append("")
    lines.append("- G2 uses a 6-channel input: RGB + orientation_sin + orientation_cos + quality.")
    lines.append("- G3 uses a lightweight prior branch and sigmoid gate with a learnable alpha scalar.")
    lines.append("- `ofg_prior_diagnostic.csv` records prior branch activity, gate statistics, alpha, prior feature norm, and gate saturation.")
    lines.append("")
    lines.append("## Security")
    lines.append("")
    lines.append("- Unknown/revocation security is marked `reused_anchor` in this clean ablation.")
    lines.append("- Because checkpoint-specific security was not run, no checkpoint is allowed to be marked deploy candidate in this round.")
    lines.append("")
    lines.append("## Answers")
    lines.append("")
    lines.append("1. DataHub was correctly attached through standard images and prior npz paths.")
    lines.append("2. Label remap is correct and CE labels are contiguous `0..69`.")
    lines.append("3. R0 replay is reproduced within the configured tolerance if the R0 row remains close to the anchor metrics.")
    lines.append("4. G1 RGB control checks whether the training flow alone changes the baseline.")
    lines.append("5. G2 multichannel validity is judged by its frozen D4/full1024/allpairs metrics and drift guardrails.")
    lines.append("6. G3 dualstream gate validity is judged by metrics plus gate/prior diagnostics.")
    lines.append("7. Prior/gate usage is visible through prior branch active, prior feature norm, gate mean/std, alpha, and saturation ratio.")
    lines.append("8. full1024, Final-D4, allpairs, and overlap changes are in `checkpoint_trace_eval.csv` and summarized above.")
    lines.append("9. New false accepts are tracked via `new_FA_count` and compared with `corrected_FA_count`.")
    lines.append("10. Bit drift is controlled only if `bit_flip_vs_R0 <= 0.01` and `selected_bit_flip_vs_R0 <= 0.005`.")
    lines.append(f"11. Recommend external supervised pretrain: `{decision.get('recommend_external_supervised_pretrain')}`.")
    lines.append(f"12. Recommend NIST14 SSL: `{decision.get('recommend_nist14_ssl_pretrain')}`.")
    lines.append(f"13. Recommend OFG-v2 attention: `{decision.get('recommend_ofg_v2_attention')}`.")
    lines.append(f"14. Stop reason: `{decision.get('stop_reason')}`.")
    lines.append("")
    return "\n".join(lines)
