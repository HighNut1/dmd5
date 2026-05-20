from __future__ import annotations

import json
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
SUMMARY_PATH = CURRENT_DIR / "comparison_ctm_summary.json"
MD_PATH = CURRENT_DIR / "ctm_paper_results.md"
TEX_PATH = CURRENT_DIR / "ctm_paper_tables.tex"


def fmt_pct(value: float) -> str:
    return f"{value * 100:.3f}\\%"


def fmt_pct_plain(value: float) -> str:
    return f"{value * 100:.3f}%"


def fmt_float(value: float) -> str:
    return f"{value:.6f}"


def scheme_label(name: str) -> str:
    mapping = {
        "raw_hamming_1024_ctm": "Raw Hamming CTM",
        "confidence_weighted_hamming_ctm": "Confidence-Weighted CTM",
        "stable_confidence_hybrid_ctm": "Stable-Confidence Hybrid CTM",
        "stable_confidence_top384_ctm": "Stable-Confidence Top-K CTM",
    }
    return mapping.get(name, name)


def load_summary() -> dict:
    with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_best_per_scheme_rows(summary: dict) -> list[dict]:
    rows = []
    for item in summary["scheme_results"]:
        best_stolen = item["best_stolen_eer"]
        rows.append(
            {
                "scheme": item["scheme"],
                "scheme_label": scheme_label(item["scheme"]),
                "best_g": int(best_stolen["template_bits"]),
                "match_bits": int(best_stolen["match_bits"]),
                "unknown_eer": float(best_stolen["unknown_eer"]),
                "stolen_eer": float(best_stolen["stolen_eer"]),
                "unknown_auc": float(best_stolen["unknown_auc"]),
                "stolen_auc": float(best_stolen["stolen_auc"]),
                "genuine_mean": float(best_stolen["genuine_mean"]),
                "unknown_mean": float(best_stolen["unknown_mean"]),
                "stolen_mean": float(best_stolen["stolen_mean"]),
                "mean_unknown_eer": float(item["mean_unknown_eer"]),
                "mean_stolen_eer": float(item["mean_stolen_eer"]),
            }
        )
    rows.sort(key=lambda row: (row["stolen_eer"], row["unknown_eer"], row["scheme"]))
    return rows


def build_best_per_g_rows(summary: dict) -> list[dict]:
    grouped: dict[int, list[dict]] = {}
    for row in summary["rows"]:
        grouped.setdefault(int(row["template_bits"]), []).append(row)

    out = []
    for g in sorted(grouped):
        candidates = grouped[g]
        best_stolen = min(
            candidates,
            key=lambda row: (row["stolen_eer"], row["unknown_eer"], row["scheme"]),
        )
        best_unknown = min(
            candidates,
            key=lambda row: (row["unknown_eer"], row["stolen_eer"], row["scheme"]),
        )
        out.append(
            {
                "g": g,
                "best_stolen": best_stolen,
                "best_unknown": best_unknown,
            }
        )
    return out


def build_markdown(summary: dict) -> str:
    best_per_scheme = build_best_per_scheme_rows(summary)
    best_per_g = build_best_per_g_rows(summary)

    lines = [
        "# CTM Paper-Style Results",
        "",
        "## Experimental Setting",
        "",
        f"- Base model: `{summary['base_model_weights']}`",
        f"- Evaluation beta: `{summary['eval_beta']}`",
        f"- Hash length: `{summary['hash_bit']}` bits",
        f"- Tested CTM template lengths: `{summary['g_list']}`",
        "- Protocols: `genuine_vs_unknown_key` and `genuine_vs_stolen_key`",
        "- Important note: when `G=1024`, CTM key selection degenerates to selecting all bits, so `unknown-key` and `stolen-key` become effectively identical under this pipeline.",
        "",
        "## Best Result Per Scheme",
        "",
        "| Scheme | Best G | Match Bits | Unknown EER | Stolen EER | Unknown AUC | Stolen AUC | Genuine Mean | Unknown Mean | Stolen Mean | Mean Unknown EER | Mean Stolen EER |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in best_per_scheme:
        lines.append(
            f"| {row['scheme_label']} | "
            f"{row['best_g']} | "
            f"{row['match_bits']} | "
            f"{fmt_pct_plain(row['unknown_eer'])} | "
            f"{fmt_pct_plain(row['stolen_eer'])} | "
            f"{fmt_float(row['unknown_auc'])} | "
            f"{fmt_float(row['stolen_auc'])} | "
            f"{fmt_float(row['genuine_mean'])} | "
            f"{fmt_float(row['unknown_mean'])} | "
            f"{fmt_float(row['stolen_mean'])} | "
            f"{fmt_pct_plain(row['mean_unknown_eer'])} | "
            f"{fmt_pct_plain(row['mean_stolen_eer'])} |"
        )

    lines.extend(
        [
            "",
            "## Best Result Per G",
            "",
            "| G | Best by Stolen EER | Stolen EER | Unknown EER | Best by Unknown EER | Unknown EER | Stolen EER |",
            "| ---: | --- | ---: | ---: | --- | ---: | ---: |",
        ]
    )

    for row in best_per_g:
        best_stolen = row["best_stolen"]
        best_unknown = row["best_unknown"]
        lines.append(
            f"| {row['g']} | "
            f"{scheme_label(best_stolen['scheme'])} | "
            f"{fmt_pct_plain(best_stolen['stolen_eer'])} | "
            f"{fmt_pct_plain(best_stolen['unknown_eer'])} | "
            f"{scheme_label(best_unknown['scheme'])} | "
            f"{fmt_pct_plain(best_unknown['unknown_eer'])} | "
            f"{fmt_pct_plain(best_unknown['stolen_eer'])} |"
        )

    lines.extend(
        [
            "",
            "## Distance Statistics Of Best Per-Scheme Result",
            "",
            "| Scheme | Best G | Match Bits | Genuine Mean | Unknown Mean | Stolen Mean | Unknown-Genuine Gap | Stolen-Genuine Gap |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for row in best_per_scheme:
        lines.append(
            f"| {row['scheme_label']} | "
            f"{row['best_g']} | "
            f"{row['match_bits']} | "
            f"{fmt_float(row['genuine_mean'])} | "
            f"{fmt_float(row['unknown_mean'])} | "
            f"{fmt_float(row['stolen_mean'])} | "
            f"{fmt_float(row['unknown_mean'] - row['genuine_mean'])} | "
            f"{fmt_float(row['stolen_mean'] - row['genuine_mean'])} |"
        )

    best_overall_stolen = summary["best_overall_by_stolen_eer"]
    best_overall_unknown = summary["best_overall_by_unknown_eer"]
    lines.extend(
        [
            "",
            "## Main Findings",
            "",
            f"- Best overall by stolen-key EER: `{scheme_label(best_overall_stolen['scheme'])}` at `G={best_overall_stolen['template_bits']}`, with `stolen EER={fmt_pct_plain(best_overall_stolen['stolen_eer'])}` and `unknown EER={fmt_pct_plain(best_overall_stolen['unknown_eer'])}`.",
            f"- Best overall by unknown-key EER: `{scheme_label(best_overall_unknown['scheme'])}` at `G={best_overall_unknown['template_bits']}`, with `unknown EER={fmt_pct_plain(best_overall_unknown['unknown_eer'])}` and `stolen EER={fmt_pct_plain(best_overall_unknown['stolen_eer'])}`.",
            "- For practical CTM comparison, `G=512` and `G=768` are more informative than `G=1024`, because `G=1024` removes user-specific randomness from key selection.",
            "",
        ]
    )
    return "\n".join(lines)


def build_latex(summary: dict) -> str:
    best_per_scheme = build_best_per_scheme_rows(summary)
    best_per_g = build_best_per_g_rows(summary)

    lines = [
        "% Auto-generated from comparison_ctm_summary.json",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Best CTM result for each scheme, ranked by stolen-key EER.}",
        "\\label{tab:ctm-best-per-scheme}",
        "\\begin{tabular}{lcccccc}",
        "\\hline",
        "Scheme & Best $G$ & Match Bits & Unknown EER & Stolen EER & Unknown AUC & Stolen AUC\\\\",
        "\\hline",
    ]

    for row in best_per_scheme:
        lines.append(
            f"{row['scheme_label']} & "
            f"{row['best_g']} & "
            f"{row['match_bits']} & "
            f"{fmt_pct(row['unknown_eer'])} & "
            f"{fmt_pct(row['stolen_eer'])} & "
            f"{fmt_float(row['unknown_auc'])} & "
            f"{fmt_float(row['stolen_auc'])}\\\\"
        )

    lines.extend(
        [
            "\\hline",
            "\\end{tabular}",
            "\\end{table}",
            "",
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Distance statistics of the best result for each CTM scheme.}",
            "\\label{tab:ctm-distance-stats}",
            "\\begin{tabular}{lccccccc}",
            "\\hline",
            "Scheme & Best $G$ & Match Bits & Genuine Mean & Unknown Mean & Stolen Mean & Unknown-Genuine Gap & Stolen-Genuine Gap\\\\",
            "\\hline",
        ]
    )

    for row in best_per_scheme:
        lines.append(
            f"{row['scheme_label']} & "
            f"{row['best_g']} & "
            f"{row['match_bits']} & "
            f"{fmt_float(row['genuine_mean'])} & "
            f"{fmt_float(row['unknown_mean'])} & "
            f"{fmt_float(row['stolen_mean'])} & "
            f"{fmt_float(row['unknown_mean'] - row['genuine_mean'])} & "
            f"{fmt_float(row['stolen_mean'] - row['genuine_mean'])}\\\\"
        )

    lines.extend(
        [
            "\\hline",
            "\\end{tabular}",
            "\\end{table}",
            "",
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Best CTM method under each template length $G$.}",
            "\\label{tab:ctm-best-per-g}",
            "\\begin{tabular}{cccccc}",
            "\\hline",
            "$G$ & Best by stolen EER & Stolen EER & Unknown EER & Best by unknown EER & Unknown EER\\\\",
            "\\hline",
        ]
    )

    for row in best_per_g:
        best_stolen = row["best_stolen"]
        best_unknown = row["best_unknown"]
        lines.append(
            f"{row['g']} & "
            f"{scheme_label(best_stolen['scheme'])} & "
            f"{fmt_pct(best_stolen['stolen_eer'])} & "
            f"{fmt_pct(best_stolen['unknown_eer'])} & "
            f"{scheme_label(best_unknown['scheme'])} & "
            f"{fmt_pct(best_unknown['unknown_eer'])}\\\\"
        )

    lines.extend(
        [
            "\\hline",
            "\\end{tabular}",
            "\\end{table}",
            "",
            "% Note: G=1024 degenerates to selecting all bits, so unknown-key and stolen-key become equivalent in this pipeline.",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    summary = load_summary()
    MD_PATH.write_text(build_markdown(summary), encoding="utf-8")
    TEX_PATH.write_text(build_latex(summary), encoding="utf-8")
    print(f"wrote {MD_PATH}")
    print(f"wrote {TEX_PATH}")


if __name__ == "__main__":
    main()
