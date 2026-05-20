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


def _best(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    return min(rows, key=lambda row: _f(row.get("frozen_d4_eer")))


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
    diagnostic_candidate = (
        (frozen < float(anchors["baseline_eer"]) and not minimum_pass)
        or full < float(anchors["full1024_eer"])
        or allpairs < float(anchors["allpairs_eer"])
        or security_mode == "reused_anchor"
    )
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


def finalize_reports(config: dict[str, Any], traces: list[dict[str, Any]], audits: dict[str, Any], external_runs: dict[str, Any]) -> dict[str, Any]:
    trained_traces = [t for t in traces if t["group"] != "G0_R0_DataHub_Replay"]
    best_pool = trained_traces or traces
    best = _best(best_pool) or {}
    flags = candidate_flags(best, config) if best else {}
    anchors = config["anchors"]
    r0 = next((t for t in traces if t["group"] == "G0_R0_DataHub_Replay"), {})
    g2_best = _best([t for t in trained_traces if t["group"] == "G2_RGB_External_Pretrain_FVC2004_Finetune"])
    ofg_rows = [t for t in trained_traces if t["group"].startswith("G3_") or t["group"].startswith("G4_")]
    ofg_best = _best(ofg_rows)
    rgb_external_pretrain_helpful = bool(g2_best and _f(g2_best.get("frozen_d4_eer")) < float(anchors["baseline_eer"]))
    ofg_external_pretrain_helpful = bool(
        ofg_best
        and g2_best
        and (
            _f(ofg_best.get("frozen_d4_eer")) < _f(g2_best.get("frozen_d4_eer"))
            or _f(ofg_best.get("full1024_eer")) < _f(g2_best.get("full1024_eer"))
            or _f(ofg_best.get("allpairs_eer")) < _f(g2_best.get("allpairs_eer"))
        )
    )
    any_min = any(_bool(t.get("minimum_pass")) for t in trained_traces)
    any_ofg_diagnostic = any(_bool(t.get("diagnostic_candidate")) for t in ofg_rows)
    r0_frozen = _f(r0.get("frozen_d4_eer"))
    decision = {
        "actually_trained": bool(external_runs or trained_traces),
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
        "minimum_pass": flags.get("minimum_pass", False),
        "diagnostic_candidate": flags.get("diagnostic_candidate", False),
        "deploy_candidate": flags.get("deploy_candidate", False),
        "strong_candidate": flags.get("strong_candidate", False),
        "rgb_external_pretrain_helpful": rgb_external_pretrain_helpful,
        "ofg_external_pretrain_helpful": ofg_external_pretrain_helpful,
        "recommend_nist14_ssl_pretrain": bool(not flags.get("deploy_candidate", False) and (rgb_external_pretrain_helpful or any_min)),
        "recommend_ofg_v2_attention": bool(ofg_external_pretrain_helpful or any_ofg_diagnostic),
        "recommend_stop_ofg": bool(ofg_rows and not ofg_external_pretrain_helpful and not any_ofg_diagnostic),
        "stop_reason": "",
    }
    if decision["recommend_stop_ofg"]:
        decision["stop_reason"] = "OFG external-pretrain groups did not beat the RGB external-pretrain finetune baseline or produce a useful diagnostic candidate."
    elif not decision["deploy_candidate"] and decision["security_eval_mode"] == "reused_anchor":
        decision["stop_reason"] = "Checkpoint-specific security was not run; deploy labels are blocked even if biometric metrics improve."
    root = Path(config["experiment_root"])
    write_json(root / "results" / "external_pretrain_v1_decision_report.json", decision)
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
    write_json(root / "results" / "best_external_pretrain_candidate.json", best_candidate)
    summary_rows = []
    for group in sorted({t["group"] for t in traces}):
        group_rows = [t for t in traces if t["group"] == group]
        group_best = _best(group_rows)
        if group_best:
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
    report = build_markdown(config, traces, decision, audits, external_runs)
    (root / "reports" / "external_pretrain_v1_final_report.md").write_text(report, encoding="utf-8")
    return decision


def build_markdown(config: dict[str, Any], traces: list[dict[str, Any]], decision: dict[str, Any], audits: dict[str, Any], external_runs: dict[str, Any]) -> str:
    resource = audits.get("resource", {})
    label = audits.get("label", {})
    smoke = audits.get("smoke", {})
    r0 = next((t for t in traces if t["group"] == "G0_R0_DataHub_Replay"), {})
    g2 = _best([t for t in traces if t.get("group") == "G2_RGB_External_Pretrain_FVC2004_Finetune"])
    g3 = _best([t for t in traces if t.get("group") == "G3_OFG_Multichannel_External_Pretrain_FVC2004_Finetune"])
    g4 = _best([t for t in traces if t.get("group") == "G4_OFG_Dualstream_External_Pretrain_FVC2004_Finetune"])
    g4_help = "not_run" if g4 is None else str(bool(decision.get("ofg_external_pretrain_helpful")))
    lines: list[str] = []
    lines.append("# OFG-ExternalPretrain-v1 Final Report")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"- DataHub correctly attached: `{resource.get('gate_passed')}`")
    lines.append(f"- External supervised only FVC2002/FVC2006: `{resource.get('external_supervised_only_fvc2002_fvc2006')}`")
    lines.append(f"- NIST14 excluded from supervised: `{resource.get('nist14_supervised_forbidden')}`")
    lines.append(f"- Label remap passed: `{label.get('gate_passed')}`")
    lines.append(f"- Dataloader smoke passed: `{smoke.get('passed')}`")
    lines.append(f"- R0 replay valid: `{decision.get('r0_replay_valid')}`")
    lines.append(f"- Best experiment/checkpoint: `{decision.get('best_experiment')}` / `{decision.get('best_checkpoint')}`")
    lines.append(f"- Best frozen D4 EER: `{decision.get('best_frozen_d4_eer')}`")
    lines.append(f"- Minimum pass / deploy / strong: `{decision.get('minimum_pass')}` / `{decision.get('deploy_candidate')}` / `{decision.get('strong_candidate')}`")
    lines.append("")
    lines.append("## Data And Labels")
    lines.append("")
    lines.append("- External supervised pretrain used only `external_supervised_train_split.csv` and `external_supervised_val_split.csv`.")
    lines.append("- FVC2004 final test was used only in replay/final checkpoint evaluation, never in external supervised training.")
    lines.append("- CE labels used split-local remaps: external train+val share one map; FVC2004 finetune train uses an independent 70-class map.")
    lines.append("- `global_label_int`, `global_finger_id`, `local_finger_id`, and `dataset_name` are preserved as metadata, not CE targets.")
    lines.append("- SSL, CTM selected-bit loss, RAB hard-pair, NCT, OFG-v2 attention, and new augmentation generation were not used.")
    lines.append("")
    lines.append("## R0 Replay")
    lines.append("")
    lines.append(f"- Frozen D4 EER: `{r0.get('frozen_d4_eer')}`")
    lines.append(f"- Full1024 EER: `{r0.get('full1024_eer')}`")
    lines.append(f"- Allpairs EER: `{r0.get('allpairs_eer')}`")
    lines.append(f"- Overlap proxy: `{r0.get('overlap_proxy')}`")
    lines.append("")
    lines.append("## Checkpoint Results")
    lines.append("")
    lines.append("| group | checkpoint | frozen D4 EER | full1024 EER | allpairs EER | overlap | bit flip | selected flip | new FA | corrected FA | min pass | diagnostic |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for row in traces:
        lines.append(
            f"| {row.get('group')} | {row.get('checkpoint_tag')} | {row.get('frozen_d4_eer')} | {row.get('full1024_eer')} | {row.get('allpairs_eer')} | {row.get('overlap_proxy')} | {row.get('bit_flip_vs_R0')} | {row.get('selected_bit_flip_vs_R0')} | {row.get('new_FA_count')} | {row.get('corrected_FA_count')} | `{row.get('minimum_pass')}` | `{row.get('diagnostic_candidate')}` |"
        )
    lines.append("")
    lines.append("## External Pretrain")
    lines.append("")
    for group, run in sorted(external_runs.items()):
        best = run.get("best", {})
        lines.append(f"- `{group}` best external checkpoint: `{best.get('checkpoint_tag')}` with val loss `{best.get('val_loss')}` and val acc `{best.get('val_acc')}`.")
    if "G4_OFG_Dualstream_External_Pretrain_FVC2004_Finetune" not in config.get("groups", []):
        lines.append("- `G4_OFG_Dualstream_External_Pretrain_FVC2004_Finetune` was implemented but not run in the default group list.")
    lines.append("")
    lines.append("## Answers")
    lines.append("")
    lines.append(f"1. DataHub 是否正确接入：`{resource.get('gate_passed')}`。")
    lines.append(f"2. external supervised 数据是否只包含 FVC2002/FVC2006：`{resource.get('external_supervised_only_fvc2002_fvc2006')}`。")
    lines.append(f"3. NIST14 是否被排除出 supervised：`{resource.get('nist14_supervised_forbidden')}`。")
    lines.append(f"4. label remap 是否正确：`{label.get('gate_passed')}`；external 类数 `{label.get('external', {}).get('num_classes')}`，FVC2004 类数 `{label.get('fvc2004', {}).get('num_classes')}`。")
    lines.append(f"5. R0 是否复现：`{decision.get('r0_replay_valid')}`。")
    lines.append(f"6. RGB external pretrain 是否有帮助：`{decision.get('rgb_external_pretrain_helpful')}`；G2 best frozen D4 `{None if g2 is None else g2.get('frozen_d4_eer')}`。")
    lines.append(f"7. OFG multichannel external pretrain 是否有帮助：`{bool(g3 and decision.get('ofg_external_pretrain_helpful'))}`；G3 best frozen D4 `{None if g3 is None else g3.get('frozen_d4_eer')}`。")
    lines.append(f"8. OFG dualstream external pretrain 是否有帮助：`{g4_help}`；G4 best frozen D4 `{None if g4 is None else g4.get('frozen_d4_eer')}`。")
    lines.append(f"9. full1024 / Final-D4 / allpairs / overlap 是否改善：best full1024 `{decision.get('best_full1024_eer')}`，Final-D4 `{decision.get('best_frozen_d4_eer')}`，allpairs `{decision.get('allpairs_eer')}`，overlap `{decision.get('overlap_proxy')}`。")
    lines.append(f"10. bit drift 是否受控：bit flip `{decision.get('bit_flip_vs_R0')}`，selected flip `{decision.get('selected_bit_flip_vs_R0')}`。")
    lines.append(f"11. 是否引入 new_FA：best new_FA `{decision.get('new_FA_count')}`，corrected_FA `{decision.get('corrected_FA_count')}`。")
    lines.append(f"12. 是否建议继续 NIST14 SSL：`{decision.get('recommend_nist14_ssl_pretrain')}`。")
    lines.append(f"13. 是否建议继续 OFG-v2 attention：`{decision.get('recommend_ofg_v2_attention')}`。")
    lines.append(f"14. 是否建议停止 OFG 方向：`{decision.get('recommend_stop_ofg')}`；原因 `{decision.get('stop_reason')}`。")
    lines.append("")
    return "\n".join(lines)
