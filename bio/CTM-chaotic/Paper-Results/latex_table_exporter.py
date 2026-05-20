from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from result_validation_utils import (
    fmt_auc,
    fmt_bool,
    fmt_eer_percent,
    fmt_plain,
    fmt_revocation,
    latex_escape,
)


Formatter = Callable[[Any], str]


def _render_table(
    rows: list[dict[str, Any]],
    columns: list[tuple[str, str, Formatter]],
    caption: str,
    label: str,
    align: str,
) -> str:
    header = " & ".join(latex_escape(display) for _, display, _ in columns) + r" \\"
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{latex_escape(caption)}}}",
        rf"\label{{{latex_escape(label)}}}",
        rf"\begin{{tabular}}{{{align}}}",
        r"\hline",
        header,
        r"\hline",
    ]
    for row in rows:
        values = []
        for key, _, formatter in columns:
            formatted = formatter(row.get(key))
            values.append(formatted if "\\" in formatted or formatted == "NA" else latex_escape(formatted))
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def export_latex_tables(table_payload: dict[str, Any], latex_dir: Path) -> dict[str, str]:
    tables = table_payload["tables"]
    specs = {
        "table_main_results.tex": (
            tables["main_results"]["rows"],
            [
                ("method_name", "Method", fmt_plain),
                ("category", "Category", fmt_plain),
                ("stolen_key_EER", "Main EER", fmt_eer_percent),
                ("unknown_key_EER", "Unknown", fmt_eer_percent),
                ("revocation", "Revocation", fmt_revocation),
                ("full1024_EER", "Full1024", fmt_eer_percent),
                ("deploy_allowed", "Deploy", fmt_bool),
            ],
            "Main paper results across baselines, ablations, and the frozen final method.",
            "tab:main_results",
            "llrrrrl",
        ),
        "table_method_evolution.tex": (
            tables["method_evolution"]["rows"],
            [
                ("stage_order", "Stage", fmt_plain),
                ("method_name", "Method", fmt_plain),
                ("stolen_key_EER", "EER", fmt_eer_percent),
                ("delta_vs_previous", "Delta Prev", fmt_eer_percent),
                ("delta_vs_random", "Delta Rand", fmt_eer_percent),
                ("revocation", "Revocation", fmt_revocation),
            ],
            "Method evolution from random CTM to the frozen final D4 candidate.",
            "tab:method_evolution",
            "rllrrr",
        ),
        "table_security_metrics.tex": (
            tables["security_metrics"]["rows"],
            [
                ("method_name", "Method", fmt_plain),
                ("stolen_key_EER", "Stolen", fmt_eer_percent),
                ("unknown_key_EER", "Unknown", fmt_eer_percent),
                ("unknown_AUC", "Unknown AUC", fmt_auc),
                ("revocation", "Revocation", fmt_revocation),
                ("guardrail_unknown_passed", "U Pass", fmt_bool),
                ("guardrail_revocation_passed", "R Pass", fmt_bool),
            ],
            "Security metrics and guardrail checks for protected-template methods.",
            "tab:security_metrics",
            "lrrrrll",
        ),
        "table_binarization_ablation.tex": (
            tables["binarization_ablation"]["rows"],
            [
                ("method", "Method", fmt_plain),
                ("template_type", "Template", fmt_plain),
                ("EER_or_stolen_EER", "EER", fmt_eer_percent),
                ("unknown_key_EER", "Unknown", fmt_eer_percent),
                ("revocation", "Revocation", fmt_revocation),
                ("guardrail_passed", "Guardrail", fmt_bool),
            ],
            "Binarization ablation comparing full matching and protected-template CTM settings.",
            "tab:binarization_ablation",
            "llrrrl",
        ),
        "table_stability_prefix.tex": (
            [row for row in tables["stability_prefix_results"]["rows"] if row["method_name"] in {"R7 original", "Final D4"}],
            [
                ("method_name", "Method", fmt_plain),
                ("seed_prefix", "Prefix", fmt_plain),
                ("large_30", "Large30", fmt_eer_percent),
                ("large_50", "Large50", fmt_eer_percent),
                ("large_100", "Large100", fmt_eer_percent),
                ("unknown_key_EER", "Unknown", fmt_eer_percent),
                ("revocation", "Revocation", fmt_revocation),
            ],
            "Prefix stability for R7 and the frozen final D4 candidate.",
            "tab:stability_prefix",
            "llrrrrr",
        ),
        "table_ablation_summary.tex": (
            [
                {"topic": "KC-NCT", "decision": "Not main", "metric": tables["kcnct_retest_ablation"]["rows"][1]["stolen_key_EER"], "note": "Revocation branch only"},
                {"topic": "Chaos selector", "decision": "Keep chaos", "metric": tables["chaos_selector_ablation"]["rows"][-1]["stolen_key_EER"], "note": "Pure chaos beats random"},
                {"topic": "Reliability", "decision": "Keep hybrid", "metric": tables["reliability_ablation"]["rows"][-1]["stolen_key_EER"], "note": "Train-only hybrid is final"},
                {"topic": "RankFusion fix", "decision": "Keep fix", "metric": tables["rankfusion_fix_ablation"]["rows"][-1]["stolen_key_EER"], "note": "No bit-index tie-break"},
                {"topic": "Binarization", "decision": "Keep hard binary", "metric": tables["binarization_ablation"]["rows"][3]["EER_or_stolen_EER"], "note": "Best protected-template CTM"},
            ],
            [
                ("topic", "Topic", fmt_plain),
                ("decision", "Decision", fmt_plain),
                ("metric", "Main Metric", fmt_eer_percent),
                ("note", "Note", fmt_plain),
            ],
            "Compact ablation summary for the paper write-up.",
            "tab:ablation_summary",
            "llrl",
        ),
    }

    written: dict[str, str] = {}
    for filename, (rows, columns, caption, label, align) in specs.items():
        path = latex_dir / filename
        path.write_text(_render_table(rows, columns, caption, label, align), encoding="utf-8")
        written[filename] = str(path)
    return written

