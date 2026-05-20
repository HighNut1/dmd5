from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def append_fa_fr_summary(config: dict[str, Any], row: dict[str, Any]) -> None:
    out = {
        "group": row.get("group"),
        "checkpoint_tag": row.get("checkpoint_tag"),
        "FA_count": row.get("FA_count"),
        "FR_count": row.get("FR_count"),
        "corrected_FA_count": row.get("corrected_FA_count"),
        "new_FA_count": row.get("new_FA_count"),
        "corrected_FR_count": row.get("corrected_FR_count"),
        "new_FR_count": row.get("new_FR_count"),
        "net_error_change": _net(row),
    }
    path = Path(config["experiment_root"]) / "results" / "fa_fr_analysis.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        fields = ["group", "checkpoint_tag", "FA_count", "FR_count", "corrected_FA_count", "new_FA_count", "corrected_FR_count", "new_FR_count", "net_error_change"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(out)


def _f(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _net(row: dict[str, Any]) -> float:
    return _f(row.get("new_FA_count")) + _f(row.get("new_FR_count")) - _f(row.get("corrected_FA_count")) - _f(row.get("corrected_FR_count"))

