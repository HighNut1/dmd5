from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from collect_final_results import LATEX_DIR, RESULTS_DIR, write_text


TABLE_SPECS = [
    (
        RESULTS_DIR / "main_ctm_comparison_table.csv",
        LATEX_DIR / "table_main_ctm_comparison.tex",
        "Comparison of the main CTM baselines and the proposed method.",
        "tab:main-ctm-comparison",
    ),
    (
        RESULTS_DIR / "pareto_key_points_table.csv",
        LATEX_DIR / "table_pareto_key_points.tex",
        "Key points in the final Pareto analysis.",
        "tab:pareto-key-points",
    ),
    (
        RESULTS_DIR / "unknown_key_audit_table.csv",
        LATEX_DIR / "table_unknown_key_audit.tex",
        "Unknown-key security audit of representative methods.",
        "tab:unknown-key-audit",
    ),
    (
        RESULTS_DIR / "rawbinary_tradeoff_table.csv",
        LATEX_DIR / "table_rawbinary_tradeoff.tex",
        "RawBinary tradeoff points after tail refinement finalization.",
        "tab:rawbinary-tradeoff",
    ),
]


def _escape_latex(value: Any) -> str:
    text = "N/A" if value is None else str(value)
    replacements = {
        "\\": "\\textbackslash{}",
        "&": "\\&",
        "%": "\\%",
        "_": "\\_",
        "#": "\\#",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    text = text.replace("α", "$\\alpha$")
    return text


def _column_alignment(num_cols: int) -> str:
    if num_cols <= 1:
        return "l"
    return "l" + "c" * (num_cols - 1)


def _csv_to_latex_table(csv_path: Path, tex_path: Path, caption: str, label: str) -> bool:
    if not csv_path.exists():
        return False
    df = pd.read_csv(csv_path, dtype=str).fillna("N/A")
    cols = list(df.columns)
    align = _column_alignment(len(cols))
    header = " & ".join(_escape_latex(col) for col in cols) + r" \\"
    body_lines = [
        " & ".join(_escape_latex(value) for value in row) + r" \\"
        for row in df.values.tolist()
    ]
    text = "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            rf"\caption{{{_escape_latex(caption)}}}",
            rf"\label{{{label}}}",
            rf"\begin{{tabular}}{{{align}}}",
            r"\toprule",
            header,
            r"\midrule",
            *body_lines,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    write_text(tex_path, text)
    return True


def _write_figure_snippets() -> bool:
    manifest_path = RESULTS_DIR / "figure_manifest.csv"
    if not manifest_path.exists():
        return False
    df = pd.read_csv(manifest_path, dtype=str).fillna("N/A")
    snippets: list[str] = []
    for _, row in df.iterrows():
        figure_file = Path(str(row["figure_file"]))
        rel_path = figure_file.relative_to(LATEX_DIR.parent)
        label = f"fig:{row['figure_id'].replace('_', '-')}"
        snippets.extend(
            [
                r"\begin{figure}[t]",
                r"\centering",
                rf"\includegraphics[width=0.9\linewidth]{{{_escape_latex(str(rel_path))}}}",
                rf"\caption{{{_escape_latex(row['caption'])}}}",
                rf"\label{{{label}}}",
                r"\end{figure}",
                "",
            ]
        )
    write_text(LATEX_DIR / "figure_include_snippets.tex", "\n".join(snippets))
    return True


def make_all_latex_tables() -> dict[str, Any]:
    LATEX_DIR.mkdir(parents=True, exist_ok=True)
    generated = 0
    failed: list[str] = []
    for csv_path, tex_path, caption, label in TABLE_SPECS:
        ok = _csv_to_latex_table(csv_path, tex_path, caption, label)
        if ok:
            generated += 1
        else:
            failed.append(str(csv_path))
    snippets_ok = _write_figure_snippets()
    return {
        "num_latex_tables_generated": generated,
        "latex_failed": failed,
        "figure_snippets_generated": snippets_ok,
    }

