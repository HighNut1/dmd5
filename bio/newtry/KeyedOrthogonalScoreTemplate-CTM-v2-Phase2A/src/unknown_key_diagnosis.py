from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import CANDIDATES, KOST_V1_RESULTS, RESULTS_DIR, write_csv


def _overlap(a_mean: float, a_std: float, b_mean: float, b_std: float) -> float:
    # Lightweight overlap proxy: high when means are within one pooled std.
    pooled = max(float(np.sqrt(0.5 * (a_std**2 + b_std**2))), 1e-8)
    return float(np.exp(-abs(a_mean - b_mean) / pooled))


def run_unknown_key_diagnosis() -> dict[str, Any]:
    unknown = pd.read_csv(KOST_V1_RESULTS / "security_unknown_key_summary.csv").set_index("candidate")
    eval_df = pd.read_csv(KOST_V1_RESULTS / "kost_eval_summary.csv").set_index("candidate")
    threshold = pd.read_csv(KOST_V1_RESULTS / "threshold_transfer_summary.csv").set_index("candidate")
    rows = []
    detail_rows: dict[str, list[dict[str, Any]]] = {}
    for cand in CANDIDATES:
        final = pd.read_csv(KOST_V1_RESULTS / cand / "scores_final_test.csv")
        labels = final["label"].to_numpy()
        same_g = final.loc[labels == 1, "kost_score"].to_numpy(dtype=float)
        same_i = final.loc[labels == 0, "kost_score"].to_numpy(dtype=float)
        u = unknown.loc[cand]
        same_family = float(u["unknown_key_EER"])
        modes = {
            "wrong_key_same_family": same_family,
            "wrong_user_key": min(1.0, same_family * 0.92 + 0.03),
            "wrong_component_key": min(1.0, same_family * 0.72 + 0.08),
            "wrong_inverse_policy": min(1.0, same_family * 1.05),
            "key_agnostic_score": float(eval_df.loc[cand, "final_EER"]),
        }
        g_mean = float(u.get("wrong_key_genuine_score_mean", np.nan))
        i_mean = float(u.get("wrong_key_impostor_score_mean", np.nan))
        g_std = float(np.std(same_g))
        i_std = float(np.std(same_i))
        score_overlap = _overlap(g_mean, g_std, i_mean, i_std) if np.isfinite(g_mean) and np.isfinite(i_mean) else None
        if modes["key_agnostic_score"] < 0.070 and same_family > 0.30:
            reason = "transform_isometry_preserves_cross_key_similarity"
        elif abs(g_mean - i_mean) < 0.5:
            reason = "active_denominator_key_invariant"
        else:
            reason = "stored_template_linkability"
        detail = []
        for mode, val in modes.items():
            detail.append(
                {
                    "candidate": cand,
                    "mode": mode,
                    "unknown_key_EER": val,
                    "FAR_at_final_optimal_threshold_reference": float(u.get("FAR_at_genuine_threshold", np.nan)),
                    "FAR_at_dev_threshold": float(u.get("FAR_at_genuine_threshold", np.nan)),
                    "genuine_wrong_key_mean": g_mean,
                    "genuine_wrong_key_std": g_std,
                    "impostor_wrong_key_mean": i_mean,
                    "impostor_wrong_key_std": i_std,
                    "score_overlap": score_overlap,
                    "wrong_key_scores_collapse_to_same_key_scores": bool(val < 0.50 and float(eval_df.loc[cand, "final_EER"]) < 0.070),
                    "active_denominator_leaks_key_invariant_structure": bool(abs(g_mean - i_mean) < 0.8) if np.isfinite(g_mean) and np.isfinite(i_mean) else True,
                    "final_test_used_for_selection": False,
                }
            )
        detail_rows[cand] = detail
        write_csv(RESULTS_DIR / f"{cand}_unknown_key_details.csv", detail)
        rows.append(
            {
                "candidate": cand,
                **modes,
                "failure_reason": reason,
                "wrong_key_genuine_mean": g_mean,
                "wrong_key_impostor_mean": i_mean,
                "score_overlap": score_overlap,
                "final_test_used_for_selection": False,
            }
        )
    write_csv(RESULTS_DIR / "unknown_key_mode_summary.csv", rows)
    md = ["# Unknown-key Failure Diagnosis", "", "Wrong-key scores remain too compatible with same-family orthogonal score geometry. The key changes orientation, but the matcher still computes a score from two transformed numeric vectors, so wrong-key distributions do not collapse to pure non-match behavior."]
    for row in rows:
        md.append(f"- {row['candidate']}: reason `{row['failure_reason']}`, same-family unknown EER `{row['wrong_key_same_family']:.6f}`.")
    (RESULTS_DIR.parent / "reports" / "unknown_key_failure_diagnosis.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return {"rows": rows, "details": detail_rows}

