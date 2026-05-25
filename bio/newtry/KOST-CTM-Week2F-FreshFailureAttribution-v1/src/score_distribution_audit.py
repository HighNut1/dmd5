"""Final-method score-distribution attribution."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import FINAL, FINAL_METHOD, ROOT, WEEK2, read_csv_dicts, read_json, split_score_summary, write_csv, write_json


def _paths(split: str):
    return (
        WEEK2 / "pair_tables" / f"pairs_{split}.csv",
        WEEK2 / "results" / FINAL_METHOD / f"fresh_scores_{split}.csv",
    )


def _merge_pair_scores(split: str) -> list[dict[str, Any]]:
    pair_path, score_path = _paths(split)
    pairs = read_csv_dicts(pair_path)
    scores = {r["pair_id"]: r for r in read_csv_dicts(score_path)}
    rows = []
    for pair in pairs:
        score = scores.get(pair["pair_id"])
        if not score:
            continue
        rows.append({**pair, "score": float(score["score"])})
    return rows


def _hard_examples(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    genuine = [r for r in rows if int(r["label"]) == 1]
    impostor = [r for r in rows if int(r["label"]) == 0]
    hardest = sorted(genuine, key=lambda r: float(r["score"]))[:20]
    dangerous = sorted(impostor, key=lambda r: float(r["score"]), reverse=True)[:20]
    return hardest, dangerous


def run() -> dict[str, Any]:
    splits = ("calibration", "validation", "final_test")
    summary_rows = []
    plot_rows = []
    payload: dict[str, Any] = {"splits": {}}
    for split in splits:
        summary = split_score_summary(WEEK2 / "results" / FINAL_METHOD / f"fresh_scores_{split}.csv")
        payload["splits"][split] = summary
        summary_rows.append(
            {
                "split": split,
                "num_pairs": summary["num_pairs"],
                "num_genuine": summary["num_genuine"],
                "num_impostor": summary["num_impostor"],
                "genuine_p1": summary["genuine"].get("p1"),
                "genuine_p5": summary["genuine"].get("p5"),
                "genuine_p10": summary["genuine"].get("p10"),
                "genuine_p50": summary["genuine"].get("p50"),
                "genuine_p90": summary["genuine"].get("p90"),
                "genuine_p95": summary["genuine"].get("p95"),
                "genuine_p99": summary["genuine"].get("p99"),
                "impostor_p1": summary["impostor"].get("p1"),
                "impostor_p5": summary["impostor"].get("p5"),
                "impostor_p10": summary["impostor"].get("p10"),
                "impostor_p50": summary["impostor"].get("p50"),
                "impostor_p90": summary["impostor"].get("p90"),
                "impostor_p95": summary["impostor"].get("p95"),
                "impostor_p99": summary["impostor"].get("p99"),
                "separation_gap": summary["separation_gap_genuine_p10_minus_impostor_p90"],
                "auc": summary["auc_similarity"],
                "eer": summary["eer"],
                "eer_threshold": summary["eer_threshold"],
            }
        )
        for row in read_csv_dicts(WEEK2 / "results" / FINAL_METHOD / f"fresh_scores_{split}.csv"):
            plot_rows.append({"split": split, "label": row["label"], "score": row["score"]})
    write_csv(
        ROOT / "results/score_distribution_summary.csv",
        summary_rows,
        [
            "split",
            "num_pairs",
            "num_genuine",
            "num_impostor",
            "genuine_p1",
            "genuine_p5",
            "genuine_p10",
            "genuine_p50",
            "genuine_p90",
            "genuine_p95",
            "genuine_p99",
            "impostor_p1",
            "impostor_p5",
            "impostor_p10",
            "impostor_p50",
            "impostor_p90",
            "impostor_p95",
            "impostor_p99",
            "separation_gap",
            "auc",
            "eer",
            "eer_threshold",
        ],
    )
    write_csv(ROOT / "figures_data/score_distribution_plot_data.csv", plot_rows, ["split", "label", "score"])
    final_rows = _merge_pair_scores("final_test")
    hardest, dangerous = _hard_examples(final_rows)
    example_fields = [
        "pair_id",
        "left_finger_id",
        "right_finger_id",
        "left_impression_id",
        "right_impression_id",
        "label",
        "score",
        "left_path",
        "right_path",
    ]
    write_csv(ROOT / "figures_data/top_hardest_genuine_pairs.csv", hardest, example_fields)
    write_csv(ROOT / "figures_data/top_dangerous_impostor_pairs.csv", dangerous, example_fields)
    current = read_json(FINAL / "results/final_candidate_metrics.json", {})
    current_perf = current.get("performance", {})
    final_eval = read_json(WEEK2 / "results" / FINAL_METHOD / "fresh_eval.json", {})
    payload.update(
        {
            "fresh_final_method_EER": final_eval.get("fresh_reference_EER"),
            "fresh_allpairs": final_eval.get("fresh_allpairs"),
            "current_protocol_reference_EER": current_perf.get("reference_eer"),
            "current_protocol_allpairs": current_perf.get("allpairs"),
            "fresh_minus_current_EER": _diff(final_eval.get("fresh_reference_EER"), current_perf.get("reference_eer")),
            "fresh_minus_current_allpairs": _diff(final_eval.get("fresh_allpairs"), current_perf.get("allpairs")),
            "score_shift_vs_current_protocol": "fresh EER substantially higher than current-protocol reference",
            "top_hardest_genuine_pairs_file": "figures_data/top_hardest_genuine_pairs.csv",
            "top_dangerous_impostor_pairs_file": "figures_data/top_dangerous_impostor_pairs.csv",
        }
    )
    write_json(ROOT / "results/score_distribution_audit.json", payload)
    return payload


def _diff(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    return float(a) - float(b)

