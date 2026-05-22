from __future__ import annotations

from . import CANONICAL, CLAIM_RESULTS, FINAL_RESULTS, TABLES_DIR, load_json, markdown_table, read_csv, read_text, write_text


def _table_without_title(path_name: str) -> str:
    text = read_text(TABLES_DIR / path_name).strip()
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        return "\n".join(lines[2:]).strip()
    return text


def build_tables() -> dict[str, str]:
    main_rows = [
        {
            "method": CANONICAL["method"],
            "reference EER": f"{CANONICAL['reference_eer']:.10f}",
            "allpairs": f"{CANONICAL['allpairs']:.10f}",
            "FAR@T11": f"{CANONICAL['final_far']:.10f}",
            "FRR@T11": f"{CANONICAL['final_frr']:.10f}",
            "balanced": f"{CANONICAL['balanced']:.10f}",
            "threshold": f"{CANONICAL['threshold']:.15f}",
        }
    ]
    security_rows = read_csv(FINAL_RESULTS / "security_summary_table.csv")
    threshold_rows = read_csv(FINAL_RESULTS / "threshold_summary_table.csv")
    ablation_rows = read_csv(FINAL_RESULTS / "ablation_summary.csv")
    paths = {
        "main": TABLES_DIR / "table_main_performance.md",
        "security": TABLES_DIR / "table_security.md",
        "threshold": TABLES_DIR / "table_threshold.md",
        "ablation": TABLES_DIR / "table_ablation_history.md",
        "claim": TABLES_DIR / "table_claim_matrix.md",
    }
    write_text(paths["main"], "# Main Performance\n\n" + markdown_table(main_rows))
    write_text(paths["security"], "# Security Summary\n\n" + markdown_table(security_rows))
    write_text(paths["threshold"], "# Threshold Transfer Summary\n\n" + markdown_table(threshold_rows))
    write_text(paths["ablation"], "# Ablation and Failure History\n\n" + markdown_table(ablation_rows))
    claim_rows = load_json(CLAIM_RESULTS / "final_claim_matrix.json")["rows"]
    write_text(paths["claim"], "# Claim Matrix\n\n" + markdown_table(claim_rows))
    return {name: str(path) for name, path in paths.items()}


def build() -> str:
    main_table = _table_without_title("table_main_performance.md")
    security_table = _table_without_title("table_security.md")
    threshold_table = _table_without_title("table_threshold.md")
    ablation_table = _table_without_title("table_ablation_history.md")
    return f"""## 6. Results

The final frozen candidate, KOST-KG-H2-zNorm-T11, achieves reference EER 0.0642036125 and allpairs 0.0901580460. At the frozen T11 z-norm threshold, it reports final FAR 0.0725779967, final FRR 0.0714285714, and balanced error 0.0720032841.

### Main Performance

{main_table}

### Security and Threshold Summaries

{security_table}

{threshold_table}

### Ablation History

{ablation_table}

The ablation trajectory shows that direct protected quantization and CountSketch-style projection were insufficient, while orthogonal score preservation plus key-gated storage and z-norm thresholding produced the final current-protocol result.

### Stability

Phase2D reports bootstrap balanced CI95 [0.054782, 0.089911], FAR CI95 [0.066042, 0.079017], and FRR CI95 [0.037549, 0.107158]. Bootstrap stability passed. Subgroup results include small-sample warnings for finger-level groups.
"""
