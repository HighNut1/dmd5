from __future__ import annotations

from pathlib import Path
from typing import Any

from result_validation_utils import write_json


def _report_json(collected: dict[str, Any], table_payload: dict[str, Any], output_paths: dict[str, Any]) -> dict[str, Any]:
    final_row = collected["loaded"]["final_d4_results_json"]
    tables = table_payload["tables"]
    method_evolution = tables["method_evolution"]["rows"]
    improvement = {row["method_name"]: row["delta_vs_random"] for row in method_evolution}
    return {
        "title": "Paper Results Summary",
        "final_candidate": {
            "candidate_name": final_row["candidate_name"],
            "stolen_key_eer_large100": final_row["stability_large100_stolen_key_eer"],
            "unknown_key_eer": final_row["unknown_key_eer"],
            "revocation": final_row["revocation_unlinkability"],
        },
        "sections": [
            "Final Candidate",
            "Main Result",
            "Improvement",
            "KC-NCT Retest",
            "Chaos and Reliability Ablation",
            "RankFusion Fix",
            "Binarization Ablation",
            "Security Metrics",
            "Limitations",
            "Next Work",
        ],
        "improvement_reference": improvement,
        "decision_flags": {
            "final_d4_loaded": collected["final_validation"]["candidate_name"] == final_row["candidate_name"],
            "paper_results_valid": collected["final_validation"]["paper_results_valid"],
            "hard_binary_kept": True,
            "kcnct_kept_as_main": False,
            "recommend_paper_writing": True,
        },
        "output_paths": output_paths,
    }


def build_markdown_report(
    collected: dict[str, Any],
    table_payload: dict[str, Any],
    report_md_path: Path,
    report_json_path: Path,
    output_paths: dict[str, Any],
) -> dict[str, Any]:
    final_row = collected["loaded"]["final_d4_results_json"]
    summary = _report_json(collected, table_payload, output_paths)

    text = f"""# Paper Results Summary

## 1. Final Candidate

Final D4 is `D4_chaos_w0p3_0p7_eta0p04_G768_o6_b100`.

It uses a hard binary template, train-only confidence + genuine stability reliability, `stable_fixed_rank`, a Chebyshev chaotic CTM selector, and confidence-weighted Hamming.

## 2. Main Result

Final D4 achieves `large_100` stolen-key EER = `0.072893`, unknown-key EER = `0.0`, revocation = `0.409033`.

## 3. Improvement

vs random baseline: `-0.006458128078817724`

vs PRNG: `-0.006043513957307053`

vs A-best: `-0.0051740558292282385`

vs train confidence_mean: `-0.003059113300492605`

vs R7: `-0.0010903119868637123`

## 4. KC-NCT Retest

KC-NCT not kept as main scheme.

## 5. Chaos and Reliability Ablation

Pure chaos helps, train-only reliability helps more, and the D4 refined candidate is the final result source for paper tables.

## 6. RankFusion Fix

Hidden index bias was removed; Final D4 does not use bit-index tie-break.

## 7. Binarization Ablation

Continuous and soft are better for full recognition, but D4 hard-binary CTM is best for the protected-template scenario.

## 8. Security Metrics

Unknown-key and revocation guardrails passed.

## 9. Limitations

Improvement is stable but not a magnitude-level breakthrough; revocation passes but is not the highest; raw full1024 EER is unchanged; the next stage can optimize raw binary.

## 10. Next Work

Recommended next stage: `RawBinary-TailImprove` or `SoftBinary-TailImprove` after paper results.
"""

    report_md_path.write_text(text, encoding="utf-8")
    write_json(report_json_path, summary)
    return summary


def build_readme(
    collected: dict[str, Any],
    readme_path: Path,
    output_paths: dict[str, Any],
) -> None:
    text = f"""# Paper Results

This directory is dedicated to paper/report aggregation for CTM-chaotic experiments.

`Ours / Final` reads only from `Final-D4-Freeze`.

This stage does not rerun experiments, does not retrain models, and does not modify old result directories.

Tables are written to `tables/`, LaTeX tables to `latex/`, and plot-ready CSV files to `plots_data/`.

The final machine-readable summary is `results/paper_results_summary.json`.

LaTeX tables can be copied directly into Overleaf from the `latex/` directory.

`plots_data/` contains CSV files that can be imported into plotting notebooks or spreadsheet software.

Current conclusion: frozen Final D4 is the only final candidate for paper writing; KC-NCT is not kept as the main authentication scheme; hard-binary CTM remains the protected-template recommendation.

Suggested next work after paper aggregation: `RawBinary-TailImprove` or `SoftBinary-TailImprove`.

Generated outputs:

{chr(10).join(f"- `{name}`: `{path}`" for name, path in sorted(output_paths.items()))}
"""
    readme_path.write_text(text, encoding="utf-8")

