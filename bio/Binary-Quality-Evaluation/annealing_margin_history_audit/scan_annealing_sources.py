from __future__ import annotations

from pathlib import Path
from typing import Any

from annealing_history_utils import (
    ANNEALING_DIR,
    MARGIN_FILE_PATTERN,
    RESULTS_DIR,
    iter_annealing_files,
    read_text,
    safe_relpath,
    short_file_description,
    write_csv_rows,
)


FIELDNAMES = [
    "file_name",
    "relative_path",
    "absolute_path",
    "file_type",
    "num_lines",
    "contains_train_loop",
    "contains_eval_loop",
    "contains_margin_loss",
    "contains_prebinary_margin",
    "contains_zero_margin",
    "contains_inter_margin",
    "contains_decorr",
    "contains_teacher",
    "contains_pair_loss",
    "contains_ctm_eval",
    "contains_result_write",
    "short_description",
]


def _scan_text_flags(text: str) -> dict[str, bool]:
    lowered = text.lower()
    return {
        "contains_train_loop": ("for epoch" in lowered or "optimizer.step()" in lowered or "model.train()" in lowered),
        "contains_eval_loop": ("model.eval()" in lowered or "with torch.no_grad()" in lowered or "def evaluate_" in lowered),
        "contains_margin_loss": ("margin" in lowered),
        "contains_prebinary_margin": ("prebinary_margin" in lowered or "z_prebinary" in lowered),
        "contains_zero_margin": ("zero_margin" in lowered or "compute_zero_margin_penalty" in lowered),
        "contains_inter_margin": ("inter_margin" in lowered or "inter_class_separation" in lowered or "inter_center" in lowered),
        "contains_decorr": ("decorrelation" in lowered or "decorr" in lowered),
        "contains_teacher": ("teacher" in lowered or "anchor" in lowered or "positive" in lowered or "negative" in lowered),
        "contains_pair_loss": ("pair_loss" in lowered or "pair loss" in lowered or "num_pairs" in lowered),
        "contains_ctm_eval": ("stolen_key" in lowered or "unknown_key" in lowered or "ctm" in lowered or "genuine_vs_stolen_key" in lowered),
        "contains_result_write": ("json.dump" in lowered or "save_json" in lowered or "save_path" in lowered or "write(" in lowered),
    }


def build_file_inventory() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in iter_annealing_files():
        file_type = path.suffix.lower().lstrip(".") or "no_suffix"
        text = ""
        num_lines = 0
        flags = {key: False for key in FIELDNAMES if key.startswith("contains_")}
        if path.suffix.lower() == ".py":
            text = read_text(path)
            num_lines = len(text.splitlines())
            flags.update(_scan_text_flags(text))
        rows.append(
            {
                "file_name": path.name,
                "relative_path": safe_relpath(path, ANNEALING_DIR),
                "absolute_path": str(path),
                "file_type": file_type,
                "num_lines": num_lines,
                **flags,
                "short_description": short_file_description(path, text),
            }
        )
    return rows


def margin_related_files(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _is_true(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() == "true"

    selected: list[dict[str, Any]] = []
    for row in rows:
        if row["file_type"] != "py":
            continue
        if MARGIN_FILE_PATTERN.search(str(row["file_name"])) or any(
            _is_true(row[key])
            for key in [
                "contains_margin_loss",
                "contains_prebinary_margin",
                "contains_zero_margin",
                "contains_inter_margin",
                "contains_decorr",
            ]
        ):
            selected.append(row)
    return selected


def write_file_inventory(output_path: str | Path | None = None) -> list[dict[str, Any]]:
    rows = build_file_inventory()
    out_path = Path(output_path) if output_path is not None else RESULTS_DIR / "annealing_file_inventory.csv"
    write_csv_rows(out_path, rows, FIELDNAMES)
    return rows


def main() -> None:
    write_file_inventory()


if __name__ == "__main__":
    main()
