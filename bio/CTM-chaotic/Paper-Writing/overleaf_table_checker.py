from __future__ import annotations

from pathlib import Path
from typing import Any

from paper_writing_common import (
    CORE_INPUT_FILES,
    LATEX_COPY_KEYS,
    OUTPUT_ROOT,
    copy_files,
)


SECTION_MAPPING = {
    "table_main_results.tex": "Section 5.3 Main Results",
    "table_method_evolution.tex": "Section 5.4 Ablation Studies / Method Evolution",
    "table_security_metrics.tex": "Section 5.3 Main Results / Security Check",
    "table_binarization_ablation.tex": "Section 5.5 Binarization Analysis",
    "table_stability_prefix.tex": "Section 5.4 Ablation Studies / Stability Check",
    "table_ablation_summary.tex": "Section 5.4 Ablation Studies",
}


def build_overleaf_notes(output_root: Path = OUTPUT_ROOT) -> dict[str, Any]:
    latex_dir = output_root / "latex_snippets"
    copied_files = copy_files(LATEX_COPY_KEYS, latex_dir)

    latex_texts = {
        Path(path).name: Path(path).read_text(encoding="utf-8")
        for path in copied_files
    }

    main_ok = "Ours / Final D4 & final & 7.29\\% & 0.00\\% & 0.409 & 7.82\\%" in latex_texts["table_main_results.tex"]
    security_ok = "Final D4 & 7.29\\% & 0.00\\% & 1.0000 & 0.409" in latex_texts["table_security_metrics.tex"]
    stability_ok = "Final D4 & stability & 7.29\\%" in latex_texts["table_stability_prefix.tex"]
    bin_ok = "D4 hard-binary CTM & selected\\_bits & 7.29\\% & 0.00\\% & 0.409" in latex_texts["table_binarization_ablation.tex"]

    notes = f"""
# Overleaf Table Notes

## 1. LaTeX 表格文件列表

- `table_main_results.tex`
- `table_method_evolution.tex`
- `table_security_metrics.tex`
- `table_binarization_ablation.tex`
- `table_stability_prefix.tex`
- `table_ablation_summary.tex`

## 2. 每张表对应论文哪一节

- `table_main_results.tex` -> {SECTION_MAPPING["table_main_results.tex"]}
- `table_method_evolution.tex` -> {SECTION_MAPPING["table_method_evolution.tex"]}
- `table_security_metrics.tex` -> {SECTION_MAPPING["table_security_metrics.tex"]}
- `table_binarization_ablation.tex` -> {SECTION_MAPPING["table_binarization_ablation.tex"]}
- `table_stability_prefix.tex` -> {SECTION_MAPPING["table_stability_prefix.tex"]}
- `table_ablation_summary.tex` -> {SECTION_MAPPING["table_ablation_summary.tex"]}

## 3. Final D4 是否显示为 7.29%

- `table_main_results.tex`：{"是" if main_ok else "否"}
- `table_method_evolution.tex`：{"是" if "6 & Final D4 & 7.29\\%" in latex_texts["table_method_evolution.tex"] else "否"}
- `table_security_metrics.tex`：{"是" if security_ok else "否"}
- `table_binarization_ablation.tex`：{"是" if bin_ok else "否"}
- `table_stability_prefix.tex`：{"是" if stability_ok else "否"}

## 4. unknown 是否显示 0.00%

- `table_main_results.tex`：{"是" if "Ours / Final D4 & final & 7.29\\% & 0.00\\%" in latex_texts["table_main_results.tex"] else "否"}
- `table_security_metrics.tex`：{"是" if "Final D4 & 7.29\\% & 0.00\\%" in latex_texts["table_security_metrics.tex"] else "否"}
- `table_binarization_ablation.tex`：{"是" if "D4 hard-binary CTM & selected\\_bits & 7.29\\% & 0.00\\%" in latex_texts["table_binarization_ablation.tex"] else "否"}
- `table_stability_prefix.tex`：{"是" if "Final D4 & stability & 7.29\\% & 7.29\\% & 7.29\\% & 0.00\\%" in latex_texts["table_stability_prefix.tex"] else "否"}

## 5. revocation 是否显示 0.409

- `table_main_results.tex`：{"是" if "0.409" in latex_texts["table_main_results.tex"] else "否"}
- `table_security_metrics.tex`：{"是" if "Final D4 & 7.29\\% & 0.00\\% & 1.0000 & 0.409" in latex_texts["table_security_metrics.tex"] else "否"}
- `table_binarization_ablation.tex`：{"是" if "0.409" in latex_texts["table_binarization_ablation.tex"] else "否"}
- `table_stability_prefix.tex`：{"是" if "Final D4 & stability & 7.29\\% & 7.29\\% & 7.29\\% & 0.00\\% & 0.409" in latex_texts["table_stability_prefix.tex"] else "否"}

## 6. 是否需要手动调整列宽

- `table_main_results.tex`：建议在 Overleaf 中根据双栏版面手动缩放，必要时使用 `\\resizebox{{\\linewidth}}{{!}}{{...}}`。
- `table_method_evolution.tex`：通常无需大幅调整，但若双栏较窄，可适度缩放。
- `table_security_metrics.tex`：列较多，建议检查双栏下是否换行。
- `table_binarization_ablation.tex`：中等宽度，一般可直接放入。
- `table_stability_prefix.tex`：行较多，建议关注纵向间距而非横向宽度。
- `table_ablation_summary.tex`：通常可直接使用。

## 7. 是否需要 booktabs

- 若目标是正式论文排版，建议改为 `booktabs` 风格，以提升可读性与审稿观感。
- 当前复制出的版本仍沿用 `\\hline`，便于直接粘贴和快速检查。

## 8. 如果不使用 booktabs，当前 tabular 是否可直接复制

- 可以。当前 `tabular` 结构完整，可直接复制到 Overleaf。
- 如果后续统一启用 `booktabs`，建议只做排版层修改，不要改动表内数值。

## 9. 注意不要混用 large_30 / large_100

- 论文主结果默认以 `large_100 stolen-key EER` 为准。
- `large_30` 和 `large_50` 仅用于稳定性与冻结汇总辅助说明，不能替代主指标。
- 在图表标题、caption 和正文中应明确标注是否引用 `large_100`。
"""

    notes_path = output_root / "overleaf_table_notes.md"
    notes_path.write_text(notes.strip() + "\n", encoding="utf-8")

    return {
        "latex_snippets": copied_files,
        "overleaf_notes_path": str(notes_path),
    }


if __name__ == "__main__":
    print(build_overleaf_notes()["overleaf_notes_path"])
