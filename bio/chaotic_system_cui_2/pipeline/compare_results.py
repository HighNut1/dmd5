from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any


CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bio.chaotic_system_cui_2.config import (
    DEFAULT_EXPERIMENT_NAME,
    eval_report_path,
    history_path,
    summary_csv_path,
    summary_json_path,
)
from bio.chaotic_system_cui_2.pipeline.common import load_json, save_json


def get_nested(obj: dict[str, Any] | None, path: tuple[str, ...], default: float = float("nan")) -> Any:
    cur: Any = obj
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def build_row(method: str, raw: dict[str, Any] | None, eval_summary: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "method": method,
        "raw_eer": get_nested(raw, ("raw_eer",)),
        "same_key_eer": get_nested(eval_summary, ("continuous", "same_key", "eer")),
        "unknown_key_eer": get_nested(eval_summary, ("continuous", "unknown_key", "eer")),
        "stolen_key_eer": get_nested(eval_summary, ("continuous", "stolen_key", "eer")),
        "revocation_score": get_nested(eval_summary, ("continuous", "revocation", "unlinkability_score")),
        "lyapunov_mean": get_nested(eval_summary, ("key_sensitivity", "flip_1_bit", "lyapunov_proxy", "mean")),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect KC-NCT result reports into a summary table.")
    parser.add_argument("--experiment-name", type=str, default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--output-json", type=Path, default=summary_json_path())
    parser.add_argument("--output-csv", type=Path, default=summary_csv_path())
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_path = eval_report_path("raw_embedding", args.experiment_name)
    raw = load_json(raw_path) if raw_path.exists() else None

    rows: list[dict[str, Any]] = []
    rows.append(
        {
            "method": "raw_embedding",
            "raw_eer": get_nested(raw, ("raw_eer",)),
            "same_key_eer": get_nested(raw, ("raw_eer",)),
            "unknown_key_eer": float("nan"),
            "stolen_key_eer": float("nan"),
            "revocation_score": float("nan"),
            "lyapunov_mean": float("nan"),
        }
    )

    all_path = eval_report_path("all", args.experiment_name)
    if all_path.exists():
        rows.append(build_row("kc_nct_final", raw, load_json(all_path)))

    for stage in ("stage1", "stage2", "stage3"):
        path = history_path(stage, args.experiment_name)
        if path.exists():
            report = load_json(path)
            rows.append(build_row(f"kc_nct_{stage}", raw, report.get("best_eval")))

    save_json(rows, args.output_json)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"summary json: {args.output_json}")
    print(f"summary csv : {args.output_csv}")


if __name__ == "__main__":
    main()

