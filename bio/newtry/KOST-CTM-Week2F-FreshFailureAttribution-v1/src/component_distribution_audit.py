"""Component-level G2/KOST score diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import (
    ROOT,
    WEEK2,
    auc_similarity,
    component_features,
    cosine_pairs,
    eer_similarity,
    load_g2_npz,
    quantile_summary,
    read_csv_dicts,
    split_score_summary,
    write_csv,
    write_json,
)


def _labels(pair_rows: list[dict[str, str]]) -> np.ndarray:
    return np.asarray([int(r["label"]) for r in pair_rows], dtype=np.int8)


def _active_overlap(active: np.ndarray, pair_rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    overlap = np.empty(len(pair_rows), dtype=np.float64)
    denom = np.empty(len(pair_rows), dtype=np.float64)
    for idx, row in enumerate(pair_rows):
        left = int(row["left_index"])
        right = int(row["right_index"])
        a = active[left] > 0
        b = active[right] > 0
        overlap[idx] = float(np.logical_and(a, b).sum())
        denom[idx] = float(max(np.logical_or(a, b).sum(), 1))
    return overlap, denom


def _component_summary(name: str, scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    eer, threshold, far, frr = eer_similarity(scores, labels)
    return {
        "component": name,
        "eer": eer,
        "eer_threshold": threshold,
        "far_at_eer": far,
        "frr_at_eer": frr,
        "auc": auc_similarity(scores, labels),
        "genuine": quantile_summary(scores[labels == 1]),
        "impostor": quantile_summary(scores[labels == 0]),
    }


def run() -> dict[str, Any]:
    g2 = load_g2_npz()
    feats = component_features(g2["z"])
    summary_rows: list[dict[str, Any]] = []
    plot_rows: list[dict[str, Any]] = []
    payload: dict[str, Any] = {"splits": {}, "current_protocol_reference_available": False}
    final_fusion_eer = None
    final_soft_eer = None
    final_ternary_eer = None
    for split in ("calibration", "validation", "final_test"):
        pair_rows = read_csv_dicts(WEEK2 / f"pair_tables/pairs_{split}.csv")
        labels = _labels(pair_rows)
        soft_scores = cosine_pairs(feats["soft"], pair_rows)
        ternary_scores = cosine_pairs(feats["ternary"], pair_rows)
        fusion_scores = cosine_pairs(feats["fusion"], pair_rows)
        overlap, denom = _active_overlap(feats["active"], pair_rows)
        split_payload = {
            "soft_b10_sel": _component_summary("soft_b10_sel", soft_scores, labels),
            "ternary_t02_sel": _component_summary("ternary_t02_sel", ternary_scores, labels),
            "fusion": _component_summary("fusion", fusion_scores, labels),
            "active_overlap": {
                "genuine": quantile_summary(overlap[labels == 1]),
                "impostor": quantile_summary(overlap[labels == 0]),
            },
            "active_denominator": {
                "genuine": quantile_summary(denom[labels == 1]),
                "impostor": quantile_summary(denom[labels == 0]),
            },
            "soft_vs_ternary_correlation": float(np.corrcoef(soft_scores, ternary_scores)[0, 1]),
        }
        payload["splits"][split] = split_payload
        for comp, scores in (("soft", soft_scores), ("ternary", ternary_scores), ("fusion", fusion_scores)):
            comp_summary = _component_summary(comp, scores, labels)
            summary_rows.append(
                {
                    "split": split,
                    "component": comp,
                    "eer": comp_summary["eer"],
                    "auc": comp_summary["auc"],
                    "genuine_p50": comp_summary["genuine"].get("p50"),
                    "impostor_p50": comp_summary["impostor"].get("p50"),
                    "genuine_p10": comp_summary["genuine"].get("p10"),
                    "impostor_p90": comp_summary["impostor"].get("p90"),
                }
            )
        for idx, row in enumerate(pair_rows):
            plot_rows.append(
                {
                    "split": split,
                    "pair_id": row["pair_id"],
                    "label": row["label"],
                    "soft_score": soft_scores[idx],
                    "ternary_score": ternary_scores[idx],
                    "fusion_score": fusion_scores[idx],
                    "active_overlap": overlap[idx],
                    "active_denominator": denom[idx],
                }
            )
        if split == "final_test":
            final_soft_eer = payload["splits"][split]["soft_b10_sel"]["eer"]
            final_ternary_eer = payload["splits"][split]["ternary_t02_sel"]["eer"]
            final_fusion_eer = payload["splits"][split]["fusion"]["eer"]
    write_csv(
        ROOT / "results/component_distribution_summary.csv",
        summary_rows,
        ["split", "component", "eer", "auc", "genuine_p50", "impostor_p50", "genuine_p10", "impostor_p90"],
    )
    write_csv(
        ROOT / "figures_data/component_distribution_plot_data.csv",
        plot_rows,
        ["split", "pair_id", "label", "soft_score", "ternary_score", "fusion_score", "active_overlap", "active_denominator"],
    )
    payload.update(
        {
            "final_soft_EER": final_soft_eer,
            "final_ternary_EER": final_ternary_eer,
            "final_fusion_EER": final_fusion_eer,
            "active_overlap_issue": bool(
                payload["splits"]["final_test"]["active_overlap"]["genuine"].get("p50", 0)
                <= payload["splits"]["calibration"]["active_overlap"]["genuine"].get("p50", 0)
            ),
            "dominant_failure_component": _dominant(final_soft_eer, final_ternary_eer, final_fusion_eer),
            "g2_fresh_score_matches_kost_v1": split_score_summary(WEEK2 / "results/G2_score_oracle/fresh_scores_final_test.csv")["eer"]
            == split_score_summary(WEEK2 / "results/KOST_v1_H2_hadamard_q8/fresh_scores_final_test.csv")["eer"],
            "note": "This audit diagnoses components only; it does not change the fixed fusion weights.",
        }
    )
    write_json(ROOT / "results/component_distribution_audit.json", payload)
    return payload


def _dominant(soft: float | None, ternary: float | None, fusion: float | None) -> str:
    values = {"soft": soft, "ternary": ternary, "fusion": fusion}
    clean = {k: v for k, v in values.items() if v is not None}
    if not clean:
        return "inconclusive"
    if fusion is not None and fusion >= 0.12:
        return "source_feature_overlap_after_fusion"
    worst = max(clean, key=lambda k: clean[k])
    return f"{worst}_component"

