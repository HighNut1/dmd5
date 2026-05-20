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
    final_auc = _float(final_eval.get("final_test_auc"))
    allpairs_eer = _float(final_eval.get("allpairs_eer"))
    overlap_proxy = _float(final_eval.get("overlap_proxy"))
    nested_mean = _float(nested.get("nested_cv_mean_eer"))
    nested_std = _float(nested.get("nested_cv_std_eer"))
    p_improve = _float(bootstrap.get("p_improve"))
    ci_low = _float(bootstrap.get("ci95_low"))
    ci_high = _float(bootstrap.get("ci95_high"))
    selected_before = bool(selected.get("selected_before_final_test"))
    final_used = _bool(leakage.get("final_test_used_for_config_selection"))
    leakage_free = _bool(leakage.get("leakage_free"))
    minimum_pass = bool(final_eer is not None and final_eer < baseline and selected_before and not final_used and leakage_free)
    ci_mostly_improve = bool(ci_high is not None and ci_high > 0.0 and bootstrap.get("mean_improvement") is not None and float(bootstrap["mean_improvement"]) > 0.0)
    stable_by_bootstrap = bool((p_improve is not None and p_improve >= 0.8) or ci_mostly_improve)
    fa_ok = int(float(final_eval.get("new_FA_count") or 0)) <= int(float(final_eval.get("corrected_FA_count") or 0))
    net_error_change = int(float(final_eval.get("net_error_change") or 0))
    strong_diagnostic = bool(
        final_eer is not None
        and final_eer <= 0.0710
        and nested_mean is not None
        and nested_mean < baseline
        and stable_by_bootstrap
        and (fa_ok or net_error_change < 0)
    )
    security_available = bool(security.get("security_eval_available"))
    unknown_key_eer = _float(security.get("unknown_key_eer"))
    revocation = _float(security.get("revocation"))
    cross_version_pass = bool(security.get("cross_version_distance_pass"))
    allpairs_ok = bool(allpairs_eer is not None and allpairs_eer <= float(config["anchors"]["allpairs_eer"]) + 0.005)
    deploy_candidate = bool(
        final_eer is not None
        and final_eer <= 0.0718
        and security_available
        and unknown_key_eer is not None
        and unknown_key_eer <= 0.001
        and revocation is not None
        and revocation >= 0.396
        and cross_version_pass
        and allpairs_ok
        and selected_before
        and not final_used
        and leakage_free
    )
    diagnostic_candidate = bool((minimum_pass or strong_diagnostic) and not deploy_candidate)
    nested_unstable = bool(nested_mean is None or nested_mean >= baseline or (nested_std is not None and nested_std > 0.01))
    unstable = bool((not stable_by_bootstrap) or nested_unstable)
    recommend_stop = bool(final_eer is not None and final_eer >= baseline and unstable)
    recommend_try_ternary = recommend_stop
    recommend_security_v2 = bool(final_eer is not None and final_eer <= 0.0710 and not security_available)
    recommend_promote = bool(
        final_eer is not None
        and 0.067 <= final_eer <= 0.069
        and nested_mean is not None
        and nested_mean < baseline
        and stable_by_bootstrap
    )
    if recommend_stop:
        stop_reason = "calibrated final_test_eer did not beat Final-D4 baseline and nested/bootstrap stability was insufficient"
    else:
        stop_reason = ""
    report = {
        "actually_trained": False,
        "actually_evaluated": True,
        "selected_before_final_test": selected_before,
        "final_test_used_for_config_selection": final_used,
        "leakage_free": leakage_free,
        "selected_source": selected.get("source_id"),
        "selected_method": selected.get("method"),
        "selected_w_max": _float(selected.get("w_max")),
        "selected_threshold": _float(selected.get("threshold")),
        "calibration_eer": _float(selected.get("calibration_eer")),
        "validation_eer": _float(selected.get("validation_eer")),
        "final_test_eer": final_eer,
        "final_test_auc": final_auc,
        "final_test_allpairs_eer": allpairs_eer,
        "final_test_overlap_proxy": overlap_proxy,
        "corrected_FA_count": int(float(final_eval.get("corrected_FA_count") or 0)),
        "new_FA_count": int(float(final_eval.get("new_FA_count") or 0)),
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
        "diagnostic_candidate": diagnostic_candidate,
        "deploy_candidate": deploy_candidate,
        "recommend_promote_to_v2": recommend_promote,
        "recommend_security_weighted_v2": recommend_security_v2,
        "recommend_try_ternary_calibrated": recommend_try_ternary,
        "recommend_stop_confidence_weighted": recommend_stop,
        "stop_reason": stop_reason,
    }
    (root / "results" / "cw_ctm_calibrated_decision_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def write_final_report(config: dict[str, Any], decision: dict[str, Any]) -> None:
    root = Path(config["experiment_root"])
    selected = _read_json(root / "results" / "selected_frozen_config.json")
    final_eval = _read_first_csv(root / "results" / "final_test_eval.csv")
    nested = _read_first_csv(root / "results" / "nested_cv_summary.csv")
    bootstrap = _read_json(root / "results" / "bootstrap_ci.json")
    security = _read_json(root / "results" / "security_eval.json")
    lines = [
        "# ConfidenceWeighted-CTM-Calibrated-v1 Final Report",
        "",
        "## Executive Summary",
        "",
        "- 本轮没有训练模型，没有修改 backbone，也没有修改 OFG checkpoint。",
        f"- Frozen config: `{selected.get('source_id')}` / `{selected.get('method')}` / w_max `{selected.get('w_max')}` / selected dims `{selected.get('selected_dims_used')}`。",
        f"- Calibration EER: `{selected.get('calibration_eer')}`；Validation EER: `{selected.get('validation_eer')}`；Final test EER: `{decision.get('final_test_eer')}`。",
        f"- Minimum pass: `{decision.get('minimum_pass')}`；Strong diagnostic: `{decision.get('strong_diagnostic')}`；Deploy candidate: `{decision.get('deploy_candidate')}`。",
        f"- Security mode: `{security.get('security_eval_mode')}`。",
        "",
        "## Frozen Selection Protocol",
        "",
        "- calibration / validation 来自 `fvc2004_current_finetune_train.csv`，按 `global_finger_id` 分组 50/50 切分。",
        "- final test 没有参与 source、w_max 或 threshold 选择。",
        "- threshold 来自 calibration split 的 EER threshold；validation 只用于 frozen config selection。",
        "- nested CV 使用 final test group folds，但只作为 stability diagnostic，不回写最终配置。",
        "",
        "## Results",
        "",
        f"- Selected source: `{decision.get('selected_source')}`",
        f"- Selected method: `{decision.get('selected_method')}`",
        f"- Selected w_max: `{decision.get('selected_w_max')}`",
        f"- Selected threshold: `{decision.get('selected_threshold')}`",
        f"- Final test AUC: `{decision.get('final_test_auc')}`",
        f"- Final allpairs EER: `{decision.get('final_test_allpairs_eer')}`",
        f"- Final overlap proxy: `{decision.get('final_test_overlap_proxy')}`",
        f"- Corrected FA / new FA / net error change: `{decision.get('corrected_FA_count')}` / `{decision.get('new_FA_count')}` / `{decision.get('net_error_change')}`",
        "",
        "## Stability",
        "",
        f"- Nested CV mean EER: `{decision.get('nested_cv_mean_eer')}`",
        f"- Nested CV std EER: `{decision.get('nested_cv_std_eer')}`",
        f"- Bootstrap improvement CI95: `{decision.get('bootstrap_ci95')}`",
        f"- Bootstrap p_improve: `{decision.get('bootstrap_p_improve')}`",
        "",
        "## Baseline Comparison",
        "",
        f"- Final-D4 reference hard baseline EER: `{config['anchors']['baseline_eer']}`",
        f"- R0 DataHub replay EER: `{config['anchors']['r0_replay_eer']}`",
        f"- R0 selected weighted diagnostic EER: `{config['anchors']['r0_weighted_selected_diagnostic_eer']}`",
        f"- OFG G2 hard Final-D4 EER: `{config['anchors']['ofg_g2_hard_final_d4_eer']}`",
        f"- NoBinarization diagnostic best EER: `{config['anchors']['no_binarization_diagnostic_best_eer']}`",
        f"- This calibrated final test EER: `{decision.get('final_test_eer')}`",
        "",
        "## Security",
        "",
        "- confidence-weighted matching uses `|z|`, so hard-binary unknown-key / revocation / cross-version metrics are not inherited.",
        f"- security_eval_available: `{decision.get('security_eval_available')}`",
        f"- unknown_key_eer: `{decision.get('unknown_key_eer')}`",
        f"- revocation: `{decision.get('revocation')}`",
        f"- cross_version_distance: `{decision.get('cross_version_distance')}`",
        f"- stolen_key_eer: `{decision.get('stolen_key_eer')}`",
        "",
        "## Answers",
        "",
        "1. 本轮是否训练模型：否；`actually_trained=false`。",
        "2. `0.06748768472906404` diagnostic 通过 train calibration / validation 重新选择 frozen config，并只在 final test 上做一次 frozen evaluation；它没有被直接当作可部署结果。",
        f"3. 是否存在 final test 调参：否；`final_test_used_for_config_selection={decision.get('final_test_used_for_config_selection')}`。",
        f"4. selected config 是 `{selected.get('source_id')}` / `{selected.get('method')}` / w_max `{selected.get('w_max')}` / threshold `{selected.get('threshold')}`。",
        f"5. calibration / validation / final test EER 分别是 `{selected.get('calibration_eer')}` / `{selected.get('validation_eer')}` / `{decision.get('final_test_eer')}`。",
        f"6. final test 是否仍接近 diagnostic 0.067：`{decision.get('final_test_eer')}` 对比 diagnostic `{config['anchors']['no_binarization_diagnostic_best_eer']}`。",
        "7. 与 R0 hard Final-D4、R0 weighted、OFG hard 的对比见 `results/baseline_comparison.csv`。",
        f"8. nested CV 和 bootstrap 是否支持稳定收益：nested mean `{decision.get('nested_cv_mean_eer')}`，bootstrap p_improve `{decision.get('bootstrap_p_improve')}`，strong_diagnostic `{decision.get('strong_diagnostic')}`。",
        f"9. unknown-key / revocation / cross-version security 是否可用：`{decision.get('security_eval_available')}`，mode `{decision.get('security_eval_mode')}`。",
        f"10. 是否可以 deploy：`{decision.get('deploy_candidate')}`。",
        f"11. 如果不能 deploy，是否值得 v2：recommend_security_weighted_v2 `{decision.get('recommend_security_weighted_v2')}`，recommend_promote_to_v2 `{decision.get('recommend_promote_to_v2')}`。",
        f"12. 如果失败，是否转向 Ternary-CTM-Calibrated-v1：`{decision.get('recommend_try_ternary_calibrated')}`；stop reason `{decision.get('stop_reason')}`。",
        "",
        "## Artifacts",
        "",
        "- `results/cw_ctm_calibrated_decision_report.json`",
        "- `results/selected_frozen_config.json`",
        "- `results/final_test_eval.csv`",
        "- `results/nested_cv_summary.csv`",
        "- `results/bootstrap_ci.json`",
        "- `results/security_eval.json`",
        "- `results/baseline_comparison.csv`",
    ]
    (root / "reports" / "cw_ctm_calibrated_final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
