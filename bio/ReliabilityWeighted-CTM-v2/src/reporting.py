from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_first_csv(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[0] if rows else {}


def _float(value: Any) -> float | None:
    if value in {None, "", "None", "null"}:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _bool(value: Any) -> bool:
    return str(value).lower() in {"1", "true", "yes"}


def build_decision_report(config: dict[str, Any]) -> dict[str, Any]:
    root = Path(config["experiment_root"])
    selected = _read_json(root / "results" / "selected_frozen_config.json")
    final_eval = _read_first_csv(root / "results" / "final_test_eval.csv")
    nested = _read_first_csv(root / "results" / "nested_cv_summary.csv")
    bootstrap = _read_json(root / "results" / "bootstrap_ci.json")
    security = _read_json(root / "results" / "security_eval.json")
    leakage = _read_json(root / "results" / "split_leakage_check.json")
    baseline = float(config["anchors"]["baseline_eer"])
    final_eer = _float(final_eval.get("final_test_eer"))
    nested_mean = _float(nested.get("nested_cv_mean_eer"))
    nested_std = _float(nested.get("nested_cv_std_eer"))
    p_improve = _float(bootstrap.get("p_improve"))
    ci_low = _float(bootstrap.get("ci95_low"))
    ci_high = _float(bootstrap.get("ci95_high"))
    selected_before = bool(selected.get("selected_before_final_test"))
    final_used = _bool(selected.get("final_test_used_for_config_selection")) or _bool(leakage.get("final_test_used_for_config_selection"))
    leakage_free = _bool(leakage.get("leakage_free"))
    effective_dim = int(float(final_eval.get("effective_dim") or selected.get("effective_dim") or 0))
    minimum_pass = bool(final_eer is not None and final_eer < baseline and selected_before and not final_used and leakage_free)
    corrected_fa = int(float(final_eval.get("corrected_FA_count") or 0))
    new_fa = int(float(final_eval.get("new_FA_count") or 0))
    net_error_change = int(float(final_eval.get("net_error_change") or 0))
    ci_crosses_zero = bool(ci_low is not None and ci_high is not None and ci_low <= 0.0 <= ci_high)
    strong_diagnostic = bool(
        final_eer is not None
        and final_eer <= 0.0718
        and nested_mean is not None
        and nested_mean < baseline
        and nested_std is not None
        and nested_std < 0.015
        and p_improve is not None
        and p_improve > 0.6
        and not (ci_crosses_zero and p_improve <= 0.6)
        and (new_fa <= corrected_fa or net_error_change < 0)
        and effective_dim >= 512
    )
    security_available = bool(security.get("security_eval_available"))
    unknown_key_eer = _float(security.get("unknown_key_eer"))
    revocation = _float(security.get("revocation"))
    allpairs_eer = _float(final_eval.get("allpairs_eer"))
    allpairs_ok = bool(allpairs_eer is not None and allpairs_eer <= float(config["anchors"]["allpairs_eer"]) + 0.005)
    deploy_candidate = bool(
        final_eer is not None
        and final_eer <= 0.0718
        and security_available
        and unknown_key_eer is not None
        and unknown_key_eer <= 0.001
        and revocation is not None
        and revocation >= 0.396
        and bool(security.get("cross_version_distance_pass"))
        and allpairs_ok
        and selected_before
        and not final_used
        and leakage_free
    )
    nested_unstable = bool(nested_mean is None or nested_mean >= baseline or (nested_std is not None and nested_std >= 0.015))
    boot_unstable = bool(p_improve is None or p_improve <= 0.6 or ci_crosses_zero)
    recommend_stop = bool(final_eer is not None and final_eer >= baseline and (nested_unstable or boot_unstable))
    recommend_security_v2 = bool(final_eer is not None and final_eer < baseline and not security_available)
    recommend_promote = bool(final_eer is not None and final_eer <= 0.0718 and strong_diagnostic)
    recommend_try_ternary = bool(recommend_stop or (final_eer is not None and final_eer >= baseline))
    recommend_stop_posthoc = bool(recommend_stop and not strong_diagnostic)
    if recommend_stop:
        stop_reason = "calibrated final_test_eer did not beat Final-D4 baseline and nested/bootstrap stability was insufficient"
    elif final_eer is not None and final_eer < baseline and not security_available:
        stop_reason = "accuracy passed baseline but checkpoint-specific weighted security audit is unavailable"
    else:
        stop_reason = ""
    report = {
        "actually_trained": False,
        "actually_evaluated": True,
        "selected_before_final_test": selected_before,
        "final_test_used_for_config_selection": final_used,
        "leakage_free": leakage_free,
        "selected_source": selected.get("source_id"),
        "selected_weight_config_id": selected.get("weight_config_id"),
        "selected_formula": selected.get("formula"),
        "selected_threshold": _float(selected.get("threshold")),
        "effective_dim": effective_dim,
        "calibration_eer_random": _float(selected.get("calibration_eer_random")),
        "calibration_eer_hard": _float(selected.get("calibration_eer_hard")),
        "validation_eer_random": _float(selected.get("validation_eer_random")),
        "validation_eer_hard": _float(selected.get("validation_eer_hard")),
        "final_test_eer": final_eer,
        "final_test_auc": _float(final_eval.get("final_test_auc")),
        "final_test_allpairs_eer": allpairs_eer,
        "final_test_overlap_proxy": _float(final_eval.get("overlap_proxy")),
        "corrected_FA_count": corrected_fa,
        "new_FA_count": new_fa,
        "net_error_change": net_error_change,
        "nested_cv_mean_eer": nested_mean,
        "nested_cv_std_eer": nested_std,
        "bootstrap_ci95": [ci_low, ci_high],
        "bootstrap_p_improve": p_improve,
        "security_eval_available": security_available,
        "security_eval_mode": security.get("security_eval_mode"),
        "unknown_key_eer": unknown_key_eer,
        "revocation": revocation,
        "cross_version_distance": security.get("cross_version_distance"),
        "stolen_key_eer": _float(security.get("stolen_key_eer")),
        "minimum_pass": minimum_pass,
        "strong_diagnostic": strong_diagnostic,
        "diagnostic_candidate": bool((minimum_pass or strong_diagnostic) and not deploy_candidate),
        "deploy_candidate": deploy_candidate,
        "recommend_promote_to_v3": recommend_promote,
        "recommend_security_v2": recommend_security_v2,
        "recommend_try_ternary_calibrated": recommend_try_ternary,
        "recommend_stop_reliability_weighted": recommend_stop,
        "recommend_stop_posthoc_weighting": recommend_stop_posthoc,
        "stop_reason": stop_reason,
    }
    (root / "results" / "reliability_weighted_v2_decision_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def write_final_report(config: dict[str, Any], decision: dict[str, Any]) -> None:
    root = Path(config["experiment_root"])
    selected = _read_json(root / "results" / "selected_frozen_config.json")
    security = _read_json(root / "results" / "security_eval.json")
    lines = [
        "# ReliabilityWeighted-CTM-v2 Final Report",
        "",
        "## Executive Summary",
        "",
        "- 本轮没有训练模型，没有修改 backbone，没有修改 checkpoint，也没有修改 DataHub/v1。",
        f"- Frozen config: `{decision.get('selected_source')}` / `{decision.get('selected_weight_config_id')}`。",
        f"- Calibration random / hard EER: `{decision.get('calibration_eer_random')}` / `{decision.get('calibration_eer_hard')}`。",
        f"- Validation random / hard EER: `{decision.get('validation_eer_random')}` / `{decision.get('validation_eer_hard')}`。",
        f"- Final test EER: `{decision.get('final_test_eer')}`；Final test AUC: `{decision.get('final_test_auc')}`。",
        f"- Minimum pass: `{decision.get('minimum_pass')}`；Strong diagnostic: `{decision.get('strong_diagnostic')}`；Deploy candidate: `{decision.get('deploy_candidate')}`。",
        f"- Security mode: `{security.get('security_eval_mode')}`。",
        "",
        "## Protocol",
        "",
        "- pair-wise confidence weighted Hamming 使用 `min(|z1_i|, |z2_i|)` 动态权重，test sweep 很强但 calibration 后不稳定。",
        "- v2 改成 train calibration split 上统计的静态 per-bit reliability weights；权重在 final test 前冻结。",
        "- hard calibration 在 random pairs 外增加 R0 full1024 Hamming 难度 top-K pairs，并把 validation hard EER 纳入 objective；本轮 hard split 仍然 EER=0，说明 train calibration/validation 依然过易。",
        "- final test 没有参与 source、weight formula、threshold 或超参选择。",
        "",
        "## Bit Reliability",
        "",
        "- 使用 genuine_mismatch、impostor_mismatch、stability、separation、confidence mean/median、near-zero ratios、bit balance、orig/aug stability 和 hard-pair stability。",
        "- 权重在 1024 bit 空间生成，匹配时只取 Final-D4 selected dims 上的子集。",
        "",
        "## Selected Config",
        "",
        f"- Source: `{selected.get('source_id')}`",
        f"- Weight config: `{selected.get('weight_config_id')}`",
        f"- Formula type: `{selected.get('formula_type')}`",
        f"- Formula: `{selected.get('formula')}`",
        f"- Threshold: `{selected.get('threshold')}` from `{selected.get('threshold_source')}`",
        f"- Effective dim: `{decision.get('effective_dim')}`",
        "",
        "## Results",
        "",
        f"- Final-D4 reference baseline EER: `{config['anchors']['baseline_eer']}`",
        f"- ReliabilityWeighted final test EER: `{decision.get('final_test_eer')}`",
        f"- Final allpairs EER: `{decision.get('final_test_allpairs_eer')}`",
        f"- Final overlap proxy: `{decision.get('final_test_overlap_proxy')}`",
        f"- Corrected FA / new FA / net error change: `{decision.get('corrected_FA_count')}` / `{decision.get('new_FA_count')}` / `{decision.get('net_error_change')}`",
        "",
        "## Comparisons",
        "",
        f"- Weighted diagnostic best: `{config['anchors']['diagnostic_weighted_best']}`",
        f"- ConfidenceWeighted calibrated final: `{config['anchors']['calibrated_weighted_final']}`",
        f"- Ternary diagnostic best: `{config['anchors']['diagnostic_ternary_best']}`",
        "",
        "## Stability",
        "",
        f"- Nested CV mean EER: `{decision.get('nested_cv_mean_eer')}`",
        f"- Nested CV std EER: `{decision.get('nested_cv_std_eer')}`",
        f"- Bootstrap improvement CI95: `{decision.get('bootstrap_ci95')}`",
        f"- Bootstrap p_improve: `{decision.get('bootstrap_p_improve')}`",
        "",
        "## Security",
        "",
        f"- security_eval_available: `{decision.get('security_eval_available')}`",
        f"- unknown_key_eer: `{decision.get('unknown_key_eer')}`",
        f"- revocation: `{decision.get('revocation')}`",
        f"- cross_version_distance: `{decision.get('cross_version_distance')}`",
        f"- stolen_key_eer: `{decision.get('stolen_key_eer')}`",
        "",
        "## Answers",
        "",
        "1. 本轮是否训练模型：否；`actually_trained=false`。",
        "2. 从 pair-wise confidence weighted 改成 static reliability weighted，是因为动态 pair 权重在 test sweep 强但 calibration 后不稳定；静态权重可在 train calibration 中冻结。",
        "3. hard calibration 通过 R0 hard difficulty top-K genuine/impostor pairs，把难 pair 纳入 validation objective；但本轮 hard calibration/validation 仍为 0，说明它没有充分消除 easy split 误导。",
        "4. bit reliability 使用 genuine/impostor mismatch、stability、separation、confidence、near-zero、balance、orig/aug 和 hard-pair stability。",
        f"5. selected config 是 `{selected.get('source_id')}` / `{selected.get('weight_config_id')}` / threshold `{selected.get('threshold')}`。",
        f"6. calibration / validation / final test 结果：random `{decision.get('calibration_eer_random')}`，hard `{decision.get('calibration_eer_hard')}`；validation random `{decision.get('validation_eer_random')}`，hard `{decision.get('validation_eer_hard')}`；final `{decision.get('final_test_eer')}`。",
        f"7. final test 是否超过 Final-D4 baseline：`{decision.get('minimum_pass')}`。",
        f"8. 与 0.067 diagnostic、0.077 calibrated weighted、ternary diagnostic 的对比见上方 Comparisons 和 `results/baseline_comparison.csv`。",
        f"9. nested CV 和 bootstrap 是否支持稳定收益：strong_diagnostic `{decision.get('strong_diagnostic')}`。",
        f"10. security 是否可用：`{decision.get('security_eval_available')}`，mode `{decision.get('security_eval_mode')}`。",
        f"11. 是否可以 deploy：`{decision.get('deploy_candidate')}`。",
        f"12. 是否继续 v3 / security v2 / ternary calibrated：promote_to_v3 `{decision.get('recommend_promote_to_v3')}`；security_v2 `{decision.get('recommend_security_v2')}`；ternary `{decision.get('recommend_try_ternary_calibrated')}`。",
        f"13. 如果失败，是否停止后处理 weighting 方向：`{decision.get('recommend_stop_posthoc_weighting')}`；stop reason `{decision.get('stop_reason')}`。",
        "",
        "## Artifacts",
        "",
        "- `results/reliability_weighted_v2_decision_report.json`",
        "- `results/selected_frozen_config.json`",
        "- `results/final_test_eval.csv`",
        "- `results/nested_cv_summary.csv`",
        "- `results/bootstrap_ci.json`",
        "- `results/security_eval.json`",
        "- `results/baseline_comparison.csv`",
    ]
    (root / "reports" / "reliability_weighted_v2_final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
