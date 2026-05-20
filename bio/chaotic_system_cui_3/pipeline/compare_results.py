from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any


CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bio.chaotic_system_cui_3.config import (
    DEFAULT_EXPERIMENT_NAME,
    eval_report_path,
    history_path,
    summary_csv_path,
    summary_json_path,
)
from bio.chaotic_system_cui_3.pipeline.common import load_json, save_json


def get_nested(obj: dict[str, Any] | None, path: tuple[str, ...], default: float = float("nan")) -> Any:
    cur: Any = obj
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def hamming_gap(genuine: Any, impostor: Any) -> float:
    try:
        return float(impostor) - float(genuine)
    except (TypeError, ValueError):
        return float("nan")


def hamming_ratio(genuine: Any, impostor: Any) -> float:
    try:
        impostor_value = float(impostor)
        if impostor_value == 0.0:
            return float("nan")
        return float(genuine) / impostor_value
    except (TypeError, ValueError):
        return float("nan")


def build_row(method: str, raw: dict[str, Any] | None, eval_summary: dict[str, Any] | None) -> dict[str, Any]:
    binary_genuine = get_nested(eval_summary, ("binary", "same_key", "positive", "mean"))
    binary_impostor = get_nested(eval_summary, ("binary", "same_key", "impostor", "mean"))
    return {
        "method": method,
        "raw_eer": get_nested(raw, ("raw_eer",)),
        "raw_hamming_eer": get_nested(raw, ("raw_hamming_eer",)),
        "raw_intra_flip_rate": get_nested(raw, ("raw_intra_flip_rate",)),
        "cont_same_key_eer": get_nested(eval_summary, ("continuous", "same_key", "eer")),
        "cont_unknown_key_eer": get_nested(eval_summary, ("continuous", "unknown_key", "eer")),
        "cont_stolen_key_eer": get_nested(eval_summary, ("continuous", "stolen_key", "eer")),
        "binary_same_key_eer": get_nested(eval_summary, ("binary", "same_key", "eer")),
        "binary_unknown_key_eer": get_nested(eval_summary, ("binary", "unknown_key", "eer")),
        "binary_stolen_key_eer": get_nested(eval_summary, ("binary", "stolen_key", "eer")),
        "binary_genuine_hamming_mean": binary_genuine,
        "binary_impostor_hamming_mean": binary_impostor,
        "gap": hamming_gap(binary_genuine, binary_impostor),
        "ratio": hamming_ratio(binary_genuine, binary_impostor),
        "intra_flip_rate": binary_genuine,
        "inter_flip_rate": binary_impostor,
        "revocation_score": get_nested(eval_summary, ("continuous", "revocation", "unlinkability_score")),
        "binary_revocation_score": get_nested(eval_summary, ("binary", "revocation", "unlinkability_score")),
        "key_1bit_hamming_mean": get_nested(eval_summary, ("key_sensitivity", "flip_1_bit", "binary_distance", "mean")),
        "lyapunov_mean": get_nested(eval_summary, ("key_sensitivity", "flip_1_bit", "lyapunov_proxy", "mean")),
    }


def build_raw_row(raw: dict[str, Any] | None) -> dict[str, Any]:
    raw_hamming_eer = get_nested(raw, ("raw_hamming_eer",))
    raw_intra = get_nested(raw, ("raw_hamming", "positive", "mean"))
    raw_inter = get_nested(raw, ("raw_hamming", "impostor", "mean"))
    return {
        "method": "raw_embedding",
        "raw_eer": get_nested(raw, ("raw_eer",)),
        "raw_hamming_eer": raw_hamming_eer,
        "raw_intra_flip_rate": raw_intra,
        "cont_same_key_eer": get_nested(raw, ("raw_eer",)),
        "cont_unknown_key_eer": float("nan"),
        "cont_stolen_key_eer": float("nan"),
        "binary_same_key_eer": raw_hamming_eer,
        "binary_unknown_key_eer": float("nan"),
        "binary_stolen_key_eer": float("nan"),
        "binary_genuine_hamming_mean": raw_intra,
        "binary_impostor_hamming_mean": raw_inter,
        "gap": hamming_gap(raw_intra, raw_inter),
        "ratio": hamming_ratio(raw_intra, raw_inter),
        "intra_flip_rate": raw_intra,
        "inter_flip_rate": raw_inter,
        "revocation_score": float("nan"),
        "binary_revocation_score": float("nan"),
        "key_1bit_hamming_mean": float("nan"),
        "lyapunov_mean": float("nan"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect KC-NCT result reports into a summary table.")
    parser.add_argument("--experiment-name", type=str, default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--experiment-names", nargs="*", default=None)
    parser.add_argument("--output-json", type=Path, default=summary_json_path())
    parser.add_argument("--output-csv", type=Path, default=summary_csv_path())
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    experiment_names = args.experiment_names or [args.experiment_name]
    raw_path = eval_report_path("raw_embedding", experiment_names[0])
    raw = load_json(raw_path) if raw_path.exists() else None

    rows: list[dict[str, Any]] = []
    rows.append(build_raw_row(raw))

    for experiment_name in experiment_names:
        all_path = eval_report_path("all", experiment_name)
        if all_path.exists():
            rows.append(build_row(f"{experiment_name}_final", raw, load_json(all_path)))

        for stage in ("stage1", "stage2", "stage3"):
            path = history_path(stage, experiment_name)
            if path.exists():
                report = load_json(path)
                rows.append(build_row(f"{experiment_name}_{stage}", raw, report.get("best_eval")))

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
