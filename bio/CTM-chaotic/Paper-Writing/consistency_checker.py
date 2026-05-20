from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from paper_writing_common import (
    CORE_INPUT_FILES,
    FINAL_D4_REFERENCE,
    OUTPUT_ROOT,
    PAPER_RESULTS_ROOT,
    FINAL_D4_ROOT,
    ensure_output_dirs,
    read_json,
    safe_float,
    safe_text,
    write_json,
)


ERROR_SEVERITIES = {"error", "critical"}


def _row_by_value(df: pd.DataFrame, column: str, value: str) -> pd.Series:
    if column not in df.columns:
        raise KeyError(f"Column {column} not found in dataframe.")
    matches = df[df[column].astype(str).str.strip() == value]
    if matches.empty:
        raise KeyError(f"Value {value!r} not found in column {column!r}.")
    return matches.iloc[0]


def _rows_by_value(df: pd.DataFrame, column: str, value: str) -> pd.DataFrame:
    if column not in df.columns:
        raise KeyError(f"Column {column} not found in dataframe.")
    matches = df[df[column].astype(str).str.strip() == value]
    if matches.empty:
        raise KeyError(f"Value {value!r} not found in column {column!r}.")
    return matches


def _row_by_any_alias(df: pd.DataFrame, column: str, aliases: list[str]) -> pd.Series:
    normalized = df[column].astype(str).str.strip()
    matches = df[normalized.isin(aliases)]
    if matches.empty:
        raise KeyError(f"Aliases {aliases!r} not found in column {column!r}.")
    return matches.iloc[0]


def _find_latex_row(latex_text: str, anchor: str) -> str:
    for line in latex_text.splitlines():
        if anchor in line:
            return line.strip()
    raise KeyError(f"Anchor {anchor!r} not found in LaTeX text.")


def _format_observed(value: Any) -> Any:
    if isinstance(value, float):
        return float(value)
    return value


def run_consistency_checks(
    output_root: Path = OUTPUT_ROOT,
    paper_results_root: Path = PAPER_RESULTS_ROOT,
    final_d4_root: Path = FINAL_D4_ROOT,
) -> dict[str, Any]:
    ensure_output_dirs(output_root)
    results_dir = output_root / "results"

    checks: list[dict[str, Any]] = []
    warnings: list[str] = []

    def add_check(
        check_id: str,
        check_name: str,
        source_file: Path | str,
        field_name: str,
        expected_value: Any,
        observed_value: Any,
        tolerance: float | str,
        passed: bool,
        severity: str,
        notes: str,
    ) -> None:
        checks.append(
            {
                "check_id": check_id,
                "check_name": check_name,
                "source_file": str(source_file),
                "field_name": field_name,
                "expected_value": expected_value,
                "observed_value": _format_observed(observed_value),
                "tolerance": tolerance,
                "passed": bool(passed),
                "severity": severity,
                "notes": notes,
            }
        )
        if not passed and severity == "warning":
            warnings.append(f"{check_id}: {notes}")

    final_d4_results = read_json(CORE_INPUT_FILES["final_d4_results_json"])
    final_d4_config = read_json(CORE_INPUT_FILES["final_d4_config_json"])
    frozen_d4_summary = read_json(CORE_INPUT_FILES["frozen_d4_summary_json"])
    paper_results_summary = read_json(CORE_INPUT_FILES["paper_results_summary_json"])
    source_audit_json = read_json(CORE_INPUT_FILES["result_source_audit_json"])

    write_json(
        results_dir / "final_d4_reference_values.json",
        {
            "canonical_reference": FINAL_D4_REFERENCE,
            "observed_final_d4_config_json": final_d4_config,
            "observed_final_d4_results_json": final_d4_results,
            "observed_frozen_d4_summary_json": frozen_d4_summary,
            "paper_results_mode_source": paper_results_summary.get("config", {}),
        },
    )

    table_main_results = pd.read_csv(CORE_INPUT_FILES["main_results_csv"])
    table_method_evolution = pd.read_csv(CORE_INPUT_FILES["method_evolution_csv"])
    table_security_metrics = pd.read_csv(CORE_INPUT_FILES["security_metrics_csv"])
    table_stability_prefix = pd.read_csv(CORE_INPUT_FILES["stability_prefix_results_csv"])
    table_final_d4_freeze = pd.read_csv(CORE_INPUT_FILES["final_d4_freeze_summary_csv"])
    audit_csv = pd.read_csv(CORE_INPUT_FILES["result_source_audit_csv"])

    plot_main = pd.read_csv(CORE_INPUT_FILES["plot_main_stolen_eer_bar_csv"])
    plot_security = pd.read_csv(CORE_INPUT_FILES["plot_security_metrics_csv"])
    plot_method = pd.read_csv(CORE_INPUT_FILES["plot_method_evolution_csv"])
    plot_prefix = pd.read_csv(CORE_INPUT_FILES["plot_prefix_stability_csv"])

    latex_main = CORE_INPUT_FILES["table_main_results_tex"].read_text(encoding="utf-8")
    latex_method = CORE_INPUT_FILES["table_method_evolution_tex"].read_text(encoding="utf-8")
    latex_security = CORE_INPUT_FILES["table_security_metrics_tex"].read_text(encoding="utf-8")
    latex_binarization = CORE_INPUT_FILES["table_binarization_ablation_tex"].read_text(encoding="utf-8")
    latex_stability = CORE_INPUT_FILES["table_stability_prefix_tex"].read_text(encoding="utf-8")

    ref_metrics = FINAL_D4_REFERENCE["metrics"]
    ref_params = FINAL_D4_REFERENCE["parameters"]
    alias_notes = (
        "Canonical mapping: 'Ours / Final D4' <-> 'Final D4' <-> "
        "'D4_hard_binary_CTM_final'."
    )

    def check_float(
        check_id: str,
        check_name: str,
        source_file: Path | str,
        field_name: str,
        expected_value: float,
        observed_value: Any,
        tolerance: float = 1e-12,
        severity: str = "error",
        notes: str = "",
    ) -> None:
        observed_float = safe_float(observed_value)
        passed = observed_float is not None and abs(observed_float - expected_value) <= tolerance
        add_check(
            check_id,
            check_name,
            source_file,
            field_name,
            expected_value,
            observed_float,
            tolerance,
            passed,
            severity,
            notes,
        )

    def check_text(
        check_id: str,
        check_name: str,
        source_file: Path | str,
        field_name: str,
        expected_value: str,
        observed_value: Any,
        severity: str = "error",
        notes: str = "",
    ) -> None:
        observed_text = safe_text(observed_value)
        passed = observed_text == expected_value
        add_check(
            check_id,
            check_name,
            source_file,
            field_name,
            expected_value,
            observed_text,
            "exact",
            passed,
            severity,
            notes,
        )

    for field_name, expected_value in {
        "candidate_name": FINAL_D4_REFERENCE["candidate_name"],
        "short_name": FINAL_D4_REFERENCE["short_name"],
    }.items():
        check_text(
            f"final_json_{field_name}",
            "Frozen Final D4 identity",
            CORE_INPUT_FILES["final_d4_results_json"],
            field_name,
            expected_value,
            final_d4_results.get(field_name),
            notes=alias_notes,
        )

    param_sources = {
        "w_conf": final_d4_config.get("reliability", {}).get("w_conf"),
        "w_stab": final_d4_config.get("reliability", {}).get("w_stab"),
        "eta": final_d4_config.get("selector", {}).get("eta"),
        "G": final_d4_config.get("selector", {}).get("G"),
        "map_type": final_d4_config.get("selector", {}).get("map_type"),
        "order": final_d4_config.get("selector", {}).get("order"),
        "burn_in": final_d4_config.get("selector", {}).get("burn_in"),
        "fix_mode": final_d4_config.get("selector", {}).get("fix_mode"),
        "binarization": final_d4_config.get("binarization", {}).get("binarization_type"),
        "distance": final_d4_config.get("matching", {}).get("distance"),
        "confidence_power": final_d4_config.get("matching", {}).get("confidence_power"),
        "normalize_method": final_d4_config.get("reliability", {}).get("normalize_method"),
    }
    for field_name, expected_value in ref_params.items():
        observed_value = param_sources.get(field_name)
        if isinstance(expected_value, str):
            check_text(
                f"final_json_param_{field_name}",
                "Frozen Final D4 parameter",
                CORE_INPUT_FILES["final_d4_config_json"],
                field_name,
                expected_value,
                observed_value,
            )
        else:
            check_float(
                f"final_json_param_{field_name}",
                "Frozen Final D4 parameter",
                CORE_INPUT_FILES["final_d4_config_json"],
                field_name,
                float(expected_value),
                observed_value,
            )

    check_float(
        "final_json_large100",
        "Final D4 stolen-key EER decimal",
        CORE_INPUT_FILES["final_d4_results_json"],
        "stability_large100_stolen_key_eer",
        ref_metrics["large_100_stolen_key_eer"],
        final_d4_results.get("stability_large100_stolen_key_eer"),
        notes="Authoritative frozen decimal for the final protected-template metric.",
    )
    check_float(
        "final_json_unknown",
        "Final D4 unknown-key EER decimal",
        CORE_INPUT_FILES["final_d4_results_json"],
        "stability_unknown_key_eer",
        ref_metrics["unknown_key_eer"],
        final_d4_results.get("stability_unknown_key_eer"),
        notes="Unknown-key must remain 0.0 in the frozen final result.",
    )
    check_float(
        "final_json_revocation",
        "Final D4 revocation decimal",
        CORE_INPUT_FILES["final_d4_results_json"],
        "stability_revocation_unlinkability",
        ref_metrics["revocation_unlinkability"],
        final_d4_results.get("stability_revocation_unlinkability"),
        notes="Table display may round to 0.409, but the frozen decimal is exact here.",
    )
    check_float(
        "final_json_full1024",
        "Final D4 full1024 hard-binary EER decimal",
        CORE_INPUT_FILES["final_d4_results_json"],
        "full1024_eer",
        ref_metrics["full1024_eer"],
        final_d4_results.get("full1024_eer"),
        notes="Full1024 is frozen and unchanged across paper writing outputs.",
    )
    check_float(
        "final_json_prefix_mean",
        "Final D4 multi-prefix mean large_100",
        CORE_INPUT_FILES["final_d4_results_json"],
        "prefix_mean_large100",
        ref_metrics["prefix_mean_large100"],
        final_d4_results.get("prefix_mean_large100"),
    )

    main_final = _row_by_value(table_main_results, "method_id", "final_d4_hard_binary_ctm")
    check_text(
        "main_results_final_name",
        "Final D4 name alias in main_results.csv",
        CORE_INPUT_FILES["main_results_csv"],
        "method_name",
        FINAL_D4_REFERENCE["method_name"],
        main_final["method_name"],
        notes=alias_notes,
    )
    check_float(
        "main_results_final_stolen",
        "Final D4 stolen-key EER in main_results.csv",
        CORE_INPUT_FILES["main_results_csv"],
        "stolen_key_EER",
        ref_metrics["large_100_stolen_key_eer"],
        main_final["stolen_key_EER"],
    )
    check_float(
        "main_results_final_unknown",
        "Final D4 unknown-key EER in main_results.csv",
        CORE_INPUT_FILES["main_results_csv"],
        "unknown_key_EER",
        ref_metrics["unknown_key_eer"],
        main_final["unknown_key_EER"],
    )
    check_float(
        "main_results_final_revocation",
        "Final D4 revocation in main_results.csv",
        CORE_INPUT_FILES["main_results_csv"],
        "revocation",
        ref_metrics["revocation_unlinkability"],
        main_final["revocation"],
    )
    check_float(
        "main_results_final_full1024",
        "Final D4 full1024 EER in main_results.csv",
        CORE_INPUT_FILES["main_results_csv"],
        "full1024_EER",
        ref_metrics["full1024_eer"],
        main_final["full1024_EER"],
    )

    method_final = _row_by_value(table_method_evolution, "method_name", "Final D4")
    method_random = _row_by_value(table_method_evolution, "method_name", "Random CTM")
    method_a_best = _row_by_value(table_method_evolution, "method_name", "A-best pure chaos")
    method_train = _row_by_value(table_method_evolution, "method_name", "Train confidence_mean")
    method_r7 = _row_by_value(table_method_evolution, "method_name", "R7 original")
    check_float(
        "method_evolution_final_stolen",
        "Final D4 stolen-key EER in method_evolution.csv",
        CORE_INPUT_FILES["method_evolution_csv"],
        "stolen_key_EER",
        ref_metrics["large_100_stolen_key_eer"],
        method_final["stolen_key_EER"],
    )
    check_float(
        "method_evolution_final_unknown",
        "Final D4 unknown-key EER in method_evolution.csv",
        CORE_INPUT_FILES["method_evolution_csv"],
        "unknown_key_EER",
        ref_metrics["unknown_key_eer"],
        method_final["unknown_key_EER"],
    )
    check_float(
        "method_evolution_final_revocation",
        "Final D4 revocation in method_evolution.csv",
        CORE_INPUT_FILES["method_evolution_csv"],
        "revocation",
        ref_metrics["revocation_unlinkability"],
        method_final["revocation"],
    )

    computed_delta_random = safe_float(method_final["stolen_key_EER"]) - safe_float(method_random["stolen_key_EER"])
    computed_delta_a_best = safe_float(method_final["stolen_key_EER"]) - safe_float(method_a_best["stolen_key_EER"])
    computed_delta_train = safe_float(method_final["stolen_key_EER"]) - safe_float(method_train["stolen_key_EER"])
    computed_delta_r7 = safe_float(method_final["stolen_key_EER"]) - safe_float(method_r7["stolen_key_EER"])

    check_float(
        "method_evolution_delta_random",
        "Final D4 delta vs Random CTM",
        CORE_INPUT_FILES["method_evolution_csv"],
        "delta_vs_random",
        FINAL_D4_REFERENCE["method_evolution_deltas"]["delta_vs_random"],
        method_final["delta_vs_random"],
        notes="Compared against the Random CTM row inside method_evolution.csv.",
    )
    check_float(
        "method_evolution_delta_random_computed",
        "Computed Final D4 delta vs Random CTM",
        CORE_INPUT_FILES["method_evolution_csv"],
        "stolen_key_EER(Final D4) - stolen_key_EER(Random CTM)",
        FINAL_D4_REFERENCE["method_evolution_deltas"]["delta_vs_random"],
        computed_delta_random,
        notes="Computed from method_evolution.csv stage rows.",
    )
    check_float(
        "method_evolution_delta_a_best",
        "Computed Final D4 delta vs A-best",
        CORE_INPUT_FILES["method_evolution_csv"],
        "stolen_key_EER(Final D4) - stolen_key_EER(A-best pure chaos)",
        FINAL_D4_REFERENCE["method_evolution_deltas"]["delta_vs_a_best"],
        computed_delta_a_best,
        notes="Computed from method_evolution.csv stage rows.",
    )
    check_float(
        "method_evolution_delta_train",
        "Computed Final D4 delta vs Train confidence_mean",
        CORE_INPUT_FILES["method_evolution_csv"],
        "stolen_key_EER(Final D4) - stolen_key_EER(Train confidence_mean)",
        FINAL_D4_REFERENCE["method_evolution_deltas"]["delta_vs_train_confidence_mean"],
        computed_delta_train,
        notes="Computed from method_evolution.csv stage rows.",
    )
    check_float(
        "method_evolution_delta_r7",
        "Computed Final D4 delta vs R7",
        CORE_INPUT_FILES["method_evolution_csv"],
        "stolen_key_EER(Final D4) - stolen_key_EER(R7 original)",
        FINAL_D4_REFERENCE["method_evolution_deltas"]["delta_vs_r7"],
        computed_delta_r7,
        notes="Computed from method_evolution.csv stage rows.",
    )

    security_final = _row_by_value(table_security_metrics, "method_name", "Final D4")
    check_float(
        "security_metrics_final_stolen",
        "Final D4 stolen-key EER in security_metrics.csv",
        CORE_INPUT_FILES["security_metrics_csv"],
        "stolen_key_EER",
        ref_metrics["large_100_stolen_key_eer"],
        security_final["stolen_key_EER"],
    )
    check_float(
        "security_metrics_final_unknown",
        "Final D4 unknown-key EER in security_metrics.csv",
        CORE_INPUT_FILES["security_metrics_csv"],
        "unknown_key_EER",
        ref_metrics["unknown_key_eer"],
        security_final["unknown_key_EER"],
    )
    check_float(
        "security_metrics_final_revocation",
        "Final D4 revocation in security_metrics.csv",
        CORE_INPUT_FILES["security_metrics_csv"],
        "revocation",
        ref_metrics["revocation_unlinkability"],
        security_final["revocation"],
    )

    stability_final_rows = _rows_by_value(table_stability_prefix, "method_name", "Final D4")
    expected_prefix_rows = {
        "stability": ref_metrics["large_100_stolen_key_eer"],
        "stability_alt1": ref_metrics["prefix_alt1_large100"],
        "stability_alt2": ref_metrics["prefix_alt2_large100"],
        "stability_alt3": ref_metrics["prefix_alt3_large100"],
    }
    for prefix_name, expected_value in expected_prefix_rows.items():
        row = _row_by_value(stability_final_rows, "seed_prefix", prefix_name)
        check_float(
            f"stability_prefix_{prefix_name}",
            "Final D4 large_100 in stability_prefix_results.csv",
            CORE_INPUT_FILES["stability_prefix_results_csv"],
            f"{prefix_name}.large_100",
            expected_value,
            row["large_100"],
        )
        check_float(
            f"stability_prefix_unknown_{prefix_name}",
            "Final D4 unknown-key EER in stability_prefix_results.csv",
            CORE_INPUT_FILES["stability_prefix_results_csv"],
            f"{prefix_name}.unknown_key_EER",
            ref_metrics["unknown_key_eer"],
            row["unknown_key_EER"],
            tolerance=1e-5,
            notes="Tiny nonzero prefix values are allowed when they still round to 0.00% in report tables.",
        )

    freeze_row = table_final_d4_freeze.iloc[0]
    check_text(
        "freeze_summary_candidate_name",
        "Final D4 candidate_name in final_d4_freeze_summary.csv",
        CORE_INPUT_FILES["final_d4_freeze_summary_csv"],
        "candidate_name",
        FINAL_D4_REFERENCE["candidate_name"],
        freeze_row["candidate_name"],
    )
    check_text(
        "freeze_summary_method_name",
        "Final D4 method name in final_d4_freeze_summary.csv",
        CORE_INPUT_FILES["final_d4_freeze_summary_csv"],
        "method_name",
        FINAL_D4_REFERENCE["method_name"],
        freeze_row["method_name"],
        notes=alias_notes,
    )
    for column_name, expected_value in {
        "full1024_EER": ref_metrics["full1024_eer"],
        "large_30": ref_metrics["large_30_stolen_key_eer"],
        "large_50": ref_metrics["large_50_stolen_key_eer"],
        "large_100": ref_metrics["large_100_stolen_key_eer"],
        "unknown_key_EER": ref_metrics["unknown_key_eer"],
        "revocation": ref_metrics["revocation_unlinkability"],
        "prefix_mean_large100": ref_metrics["prefix_mean_large100"],
    }.items():
        check_float(
            f"freeze_summary_{column_name}",
            "Final D4 values in final_d4_freeze_summary.csv",
            CORE_INPUT_FILES["final_d4_freeze_summary_csv"],
            column_name,
            expected_value,
            freeze_row[column_name],
        )

    plot_main_final = _row_by_any_alias(plot_main, "method_name", ["Ours / Final D4"])
    check_float(
        "plot_main_final_percent",
        "Final D4 percent in plot_main_stolen_eer_bar.csv",
        CORE_INPUT_FILES["plot_main_stolen_eer_bar_csv"],
        "stolen_key_EER_percent",
        ref_metrics["large_100_stolen_key_eer"] * 100.0,
        plot_main_final["stolen_key_EER_percent"],
        tolerance=1e-10,
    )
    plot_security_final = _row_by_value(plot_security, "method_name", "Final D4")
    check_float(
        "plot_security_final_stolen",
        "Final D4 stolen-key percent in plot_security_metrics.csv",
        CORE_INPUT_FILES["plot_security_metrics_csv"],
        "stolen_key_EER_percent",
        ref_metrics["large_100_stolen_key_eer"] * 100.0,
        plot_security_final["stolen_key_EER_percent"],
        tolerance=1e-10,
    )
    check_float(
        "plot_security_final_unknown",
        "Final D4 unknown-key percent in plot_security_metrics.csv",
        CORE_INPUT_FILES["plot_security_metrics_csv"],
        "unknown_key_EER_percent",
        ref_metrics["unknown_key_eer"] * 100.0,
        plot_security_final["unknown_key_EER_percent"],
        tolerance=1e-10,
    )
    check_float(
        "plot_security_final_revocation",
        "Final D4 revocation in plot_security_metrics.csv",
        CORE_INPUT_FILES["plot_security_metrics_csv"],
        "revocation",
        ref_metrics["revocation_unlinkability"],
        plot_security_final["revocation"],
    )
    plot_method_final = _row_by_value(plot_method, "method_name", "Final D4")
    check_float(
        "plot_method_final_percent",
        "Final D4 percent in plot_method_evolution.csv",
        CORE_INPUT_FILES["plot_method_evolution_csv"],
        "stolen_key_EER_percent",
        ref_metrics["large_100_stolen_key_eer"] * 100.0,
        plot_method_final["stolen_key_EER_percent"],
        tolerance=1e-10,
    )

    plot_prefix_final_rows = _rows_by_value(plot_prefix, "method_name", "Final D4")
    for prefix_name, expected_value in expected_prefix_rows.items():
        row = _row_by_value(plot_prefix_final_rows, "seed_prefix", prefix_name)
        check_float(
            f"plot_prefix_{prefix_name}",
            "Final D4 percent in plot_prefix_stability.csv",
            CORE_INPUT_FILES["plot_prefix_stability_csv"],
            f"{prefix_name}.large_100_percent",
            expected_value * 100.0,
            row["large_100_percent"],
            tolerance=1e-10,
        )

    latex_row_main = _find_latex_row(latex_main, "Ours / Final D4")
    add_check(
        "latex_main_final_percent",
        "Final D4 LaTeX row in table_main_results.tex",
        CORE_INPUT_FILES["table_main_results_tex"],
        "final_d4_row",
        "contains 7.29\\%, 0.00\\%, 0.409, 7.82\\%",
        latex_row_main,
        "string-contains",
        all(token in latex_row_main for token in ["7.29\\%", "0.00\\%", "0.409", "7.82\\%"]),
        "error",
        "Rounded LaTeX display for the main paper table.",
    )
    latex_row_method = _find_latex_row(latex_method, "6 & Final D4")
    add_check(
        "latex_method_final_percent",
        "Final D4 LaTeX row in table_method_evolution.tex",
        CORE_INPUT_FILES["table_method_evolution_tex"],
        "final_d4_row",
        "contains 7.29\\%, -0.11\\%, -0.65\\%, 0.409",
        latex_row_method,
        "string-contains",
        all(token in latex_row_method for token in ["7.29\\%", "-0.11\\%", "-0.65\\%", "0.409"]),
        "error",
        "Rounded LaTeX display for the evolution table.",
    )
    latex_row_security = _find_latex_row(latex_security, "Final D4")
    add_check(
        "latex_security_final_percent",
        "Final D4 LaTeX row in table_security_metrics.tex",
        CORE_INPUT_FILES["table_security_metrics_tex"],
        "final_d4_row",
        "contains 7.29\\%, 0.00\\%, 0.409",
        latex_row_security,
        "string-contains",
        all(token in latex_row_security for token in ["7.29\\%", "0.00\\%", "0.409"]),
        "error",
        "Rounded LaTeX display for the security table.",
    )
    latex_row_binarization = _find_latex_row(latex_binarization, "D4 hard-binary CTM")
    add_check(
        "latex_binarization_final_percent",
        "Final D4 LaTeX row in table_binarization_ablation.tex",
        CORE_INPUT_FILES["table_binarization_ablation_tex"],
        "d4_hard_binary_row",
        "contains 7.29\\%, 0.00\\%, 0.409",
        latex_row_binarization,
        "string-contains",
        all(token in latex_row_binarization for token in ["7.29\\%", "0.00\\%", "0.409"]),
        "error",
        "Context-specific row label is used here, but the underlying numbers must match Final D4.",
    )

    stability_required_tokens = [
        "Final D4 & stability & 7.29\\%",
        "Final D4 & stability\\_alt1 & 7.31\\%",
        "Final D4 & stability\\_alt2 & 7.31\\%",
        "Final D4 & stability\\_alt3 & 7.30\\%",
    ]
    add_check(
        "latex_stability_final_percent",
        "Final D4 LaTeX rows in table_stability_prefix.tex",
        CORE_INPUT_FILES["table_stability_prefix_tex"],
        "final_d4_prefix_rows",
        "contains Final D4 rows with 7.29/7.31/7.30 percent displays",
        " | ".join(line.strip() for line in latex_stability.splitlines() if "Final D4" in line),
        "string-contains",
        all(token in latex_stability for token in stability_required_tokens),
        "error",
        "Rounded multi-prefix LaTeX display for Final D4.",
    )

    if isinstance(source_audit_json, dict):
        audit_summary = source_audit_json.get("summary", {})
    else:
        audit_summary = {
            "total_sources": len(source_audit_json),
            "ok_count": sum(1 for row in source_audit_json if str(row.get("status", "")).strip() == "ok"),
            "missing_count": sum(1 for row in source_audit_json if str(row.get("status", "")).strip() == "missing"),
            "required_missing_count": sum(
                1
                for row in source_audit_json
                if bool(row.get("required")) and str(row.get("status", "")).strip() == "missing"
            ),
        }
    check_float(
        "source_audit_total_sources",
        "Source audit total source count",
        CORE_INPUT_FILES["result_source_audit_json"],
        "summary.total_sources",
        68.0,
        audit_summary.get("total_sources"),
        tolerance=0.0,
    )
    check_float(
        "source_audit_ok_count",
        "Source audit ok source count",
        CORE_INPUT_FILES["result_source_audit_json"],
        "summary.ok_count",
        68.0,
        audit_summary.get("ok_count"),
        tolerance=0.0,
    )
    check_float(
        "source_audit_missing_count",
        "Source audit missing source count",
        CORE_INPUT_FILES["result_source_audit_json"],
        "summary.missing_count",
        0.0,
        audit_summary.get("missing_count"),
        tolerance=0.0,
    )
    check_float(
        "source_audit_required_missing_count",
        "Source audit required missing source count",
        CORE_INPUT_FILES["result_source_audit_json"],
        "summary.required_missing_count",
        0.0,
        audit_summary.get("required_missing_count"),
        tolerance=0.0,
    )
    add_check(
        "source_audit_csv_status",
        "Source audit CSV all rows ok",
        CORE_INPUT_FILES["result_source_audit_csv"],
        "status",
        "68 rows all ok",
        audit_csv["status"].value_counts().to_dict(),
        "exact",
        len(audit_csv) == 68 and set(audit_csv["status"].astype(str)) == {"ok"},
        "error",
        "CSV audit should mirror the JSON 68/68 ok summary.",
    )

    main_random = _row_by_value(table_main_results, "method_id", "random_ctm_baseline")
    evolution_random = _row_by_value(table_method_evolution, "method_name", "Random CTM")
    add_check(
        "warning_random_baseline_source_gap",
        "Random baseline source gap between tables",
        "main_results.csv vs method_evolution.csv",
        "random_ctm_stolen_key_EER",
        safe_float(main_random["stolen_key_EER"]),
        safe_float(evolution_random["stolen_key_EER"]),
        1e-12,
        abs(safe_float(main_random["stolen_key_EER"]) - safe_float(evolution_random["stolen_key_EER"])) <= 1e-12,
        "warning",
        "Random CTM differs slightly across source tables; keep as a read-only warning rather than rewriting old results.",
    )

    main_prng = _row_by_value(table_main_results, "method_id", "prng_ctm_control")
    evolution_prng = _row_by_value(table_method_evolution, "method_name", "PRNG CTM")
    add_check(
        "warning_prng_baseline_source_gap",
        "PRNG baseline source gap between tables",
        "main_results.csv vs method_evolution.csv",
        "prng_ctm_stolen_key_EER",
        safe_float(main_prng["stolen_key_EER"]),
        safe_float(evolution_prng["stolen_key_EER"]),
        1e-12,
        abs(safe_float(main_prng["stolen_key_EER"]) - safe_float(evolution_prng["stolen_key_EER"])) <= 1e-12,
        "warning",
        "PRNG CTM uses different reported source rows in old paper tables; this stage records the mismatch but does not rewrite it.",
    )

    report_csv_path = results_dir / "numeric_consistency_report.csv"
    report_json_path = results_dir / "numeric_consistency_report.json"
    pd.DataFrame(checks).to_csv(report_csv_path, index=False)

    failed_error_checks = [row for row in checks if not row["passed"] and row["severity"] in ERROR_SEVERITIES]
    failed_warning_checks = [row for row in checks if not row["passed"] and row["severity"] == "warning"]
    numeric_consistency_passed = not failed_error_checks

    summary = {
        "numeric_consistency_passed": numeric_consistency_passed,
        "total_checks": len(checks),
        "passed_checks": sum(1 for row in checks if row["passed"]),
        "failed_error_checks": len(failed_error_checks),
        "failed_warning_checks": len(failed_warning_checks),
        "canonical_alias_mapping": {
            "canonical_method_name": FINAL_D4_REFERENCE["method_name"],
            "accepted_aliases": FINAL_D4_REFERENCE["aliases"],
        },
        "warnings": warnings,
        "report_csv": str(report_csv_path),
        "report_json": str(report_json_path),
        "final_d4_reference_values": str(results_dir / "final_d4_reference_values.json"),
        "failed_error_check_ids": [row["check_id"] for row in failed_error_checks],
        "failed_warning_check_ids": [row["check_id"] for row in failed_warning_checks],
        "checks": checks,
    }
    write_json(report_json_path, summary)
    return summary


if __name__ == "__main__":
    result = run_consistency_checks()
    print(f"numeric_consistency_passed={result['numeric_consistency_passed']}")
    print(f"total_checks={result['total_checks']}")
