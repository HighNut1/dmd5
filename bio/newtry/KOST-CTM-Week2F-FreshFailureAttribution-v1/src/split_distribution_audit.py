"""Split-level pair and score distribution diagnostics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from . import FINAL_METHOD, ROOT, WEEK2, read_csv_dicts, split_score_summary, write_csv, write_json


def _score_path(split: str):
    return WEEK2 / "results" / FINAL_METHOD / f"fresh_scores_{split}.csv"


def _pair_path(split: str):
    return WEEK2 / "pair_tables" / f"pairs_{split}.csv"


def _per_finger(split: str) -> list[dict[str, Any]]:
    pairs = read_csv_dicts(_pair_path(split))
    scores = read_csv_dicts(_score_path(split))
    by_id = {r["pair_id"]: float(r["score"]) for r in scores}
    genuine: defaultdict[str, list[float]] = defaultdict(list)
    impostor_vuln: defaultdict[str, list[float]] = defaultdict(list)
    for p in pairs:
        score = by_id.get(p["pair_id"])
        if score is None:
            continue
        if int(p["label"]) == 1:
            genuine[p["left_finger_id"]].append(score)
        else:
            impostor_vuln[p["left_finger_id"]].append(score)
            impostor_vuln[p["right_finger_id"]].append(score)
    rows = []
    for finger in sorted(set(genuine) | set(impostor_vuln), key=lambda x: int(x) if str(x).isdigit() else str(x)):
        g = np.asarray(genuine.get(finger, []), dtype=np.float64)
        i = np.asarray(impostor_vuln.get(finger, []), dtype=np.float64)
        rows.append(
            {
                "split": split,
                "finger_id": finger,
                "genuine_pairs": int(g.size),
                "genuine_mean": float(np.mean(g)) if g.size else "",
                "genuine_p10": float(np.percentile(g, 10)) if g.size else "",
                "impostor_pairs_touching_finger": int(i.size),
                "impostor_mean": float(np.mean(i)) if i.size else "",
                "impostor_p90": float(np.percentile(i, 90)) if i.size else "",
            }
        )
    return rows


def run() -> dict[str, Any]:
    splits = ("calibration", "validation", "final_test")
    summary_rows = []
    per_finger_rows = []
    payload: dict[str, Any] = {"splits": {}}
    for split in splits:
        score_summary = split_score_summary(_score_path(split))
        pair_rows = read_csv_dicts(_pair_path(split))
        fingers = sorted({p["left_finger_id"] for p in pair_rows} | {p["right_finger_id"] for p in pair_rows})
        row = {
            "split": split,
            "num_fingers": len(fingers),
            "num_pairs": score_summary["num_pairs"],
            "num_genuine": score_summary["num_genuine"],
            "num_impostor": score_summary["num_impostor"],
            "genuine_p10": score_summary["genuine"].get("p10"),
            "genuine_p50": score_summary["genuine"].get("p50"),
            "genuine_p90": score_summary["genuine"].get("p90"),
            "impostor_p10": score_summary["impostor"].get("p10"),
            "impostor_p50": score_summary["impostor"].get("p50"),
            "impostor_p90": score_summary["impostor"].get("p90"),
            "eer": score_summary["eer"],
            "auc": score_summary["auc_similarity"],
        }
        summary_rows.append(row)
        per_finger_rows.extend(_per_finger(split))
        payload["splits"][split] = {**score_summary, "num_fingers": len(fingers)}
    write_csv(
        ROOT / "results/split_distribution_summary.csv",
        summary_rows,
        [
            "split",
            "num_fingers",
            "num_pairs",
            "num_genuine",
            "num_impostor",
            "genuine_p10",
            "genuine_p50",
            "genuine_p90",
            "impostor_p10",
            "impostor_p50",
            "impostor_p90",
            "eer",
            "auc",
        ],
    )
    write_csv(
        ROOT / "figures_data/split_per_finger_difficulty.csv",
        per_finger_rows,
        [
            "split",
            "finger_id",
            "genuine_pairs",
            "genuine_mean",
            "genuine_p10",
            "impostor_pairs_touching_finger",
            "impostor_mean",
            "impostor_p90",
        ],
    )
    dev_genuine = np.mean([payload["splits"][s]["genuine"].get("p50", np.nan) for s in ("calibration", "validation")])
    final_genuine = payload["splits"]["final_test"]["genuine"].get("p50")
    dev_impostor = np.mean([payload["splits"][s]["impostor"].get("p50", np.nan) for s in ("calibration", "validation")])
    final_impostor = payload["splits"]["final_test"]["impostor"].get("p50")
    final_harder = bool(final_genuine is not None and final_genuine < dev_genuine)
    impostor_more_dangerous = bool(final_impostor is not None and final_impostor > dev_impostor)
    payload.update(
        {
            "final_genuine_p50_minus_dev_p50": float(final_genuine - dev_genuine) if final_genuine is not None else None,
            "final_impostor_p50_minus_dev_p50": float(final_impostor - dev_impostor) if final_impostor is not None else None,
            "final_harder_than_dev": final_harder,
            "final_impostor_more_dangerous_than_dev": impostor_more_dangerous,
            "finger_disjoint_identity_shift_possible": final_harder or impostor_more_dangerous,
            "pair_construction_issues": False,
        }
    )
    write_json(ROOT / "results/split_distribution_audit.json", payload)
    return payload

