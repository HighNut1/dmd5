from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from metric_utils import MethodAuditData, MethodTarget, is_finite, write_csv_rows


def run_risky_pair_analysis(
    config: dict[str, Any],
    targets: list[MethodTarget],
    audit_data_map: dict[str, MethodAuditData],
    base_dir: str | Path,
) -> list[dict[str, Any]]:
    near_margin = float(config.get("near_threshold_margin", 0.01))
    rows: list[dict[str, Any]] = []
    for method in targets:
        audit_data = audit_data_map[method.method_id]
        tau = float(audit_data.tau_deploy)
        detail_rows: list[dict[str, Any]] = []
        if audit_data.source_mode != "summary_only" and is_finite(tau):
            for candidate in audit_data.risk_candidate_rows:
                score = float(candidate["score"])
                margin = score - tau
                risk_type = ""
                if score <= tau:
                    risk_type = "accepted_unknown"
                elif 0.0 < margin <= near_margin:
                    risk_type = "near_threshold_unknown"
                if not risk_type:
                    continue
                row = dict(candidate)
                row["tau_deploy"] = tau
                row["margin_to_threshold"] = margin
                row["risk_type"] = risk_type
                detail_rows.append(row)
        accepted = [row for row in detail_rows if row["risk_type"] == "accepted_unknown"]
        near = [row for row in detail_rows if row["risk_type"] == "near_threshold_unknown"]
        unique_seeds = sorted({row["seed_id"] for row in detail_rows})
        unique_keys = sorted({row["key_id"] for row in detail_rows})
        unique_pairs = sorted({(row["enroll_user"], row["probe_user"]) for row in detail_rows})
        if len(unique_seeds) > 1 or len(unique_keys) > 1:
            note = "widespread_risk=true; multiple seeds or keys contain risky unknown pairs"
        elif unique_seeds:
            note = f"risk concentrated in seed {unique_seeds[0]}"
        else:
            note = "no risky unknown pairs under fixed threshold"
        rows.extend(detail_rows)
        rows.append(
            {
                "record_type": "aggregate",
                "method_id": method.method_id,
                "method_name": method.method_name,
                "seed_id": "",
                "key_id": "",
                "enroll_user": "",
                "probe_user": "",
                "enroll_image": "",
                "probe_image": "",
                "label": "",
                "score": math.nan,
                "tau_deploy": tau,
                "margin_to_threshold": math.nan,
                "risk_type": "",
                "source_file": "",
                "notes": "",
                "num_accepted_unknown": len(accepted),
                "num_near_threshold_unknown": len(near),
                "num_unique_seed_with_risk": len(unique_seeds),
                "num_unique_key_with_risk": len(unique_keys),
                "num_unique_user_pair_with_risk": len(unique_pairs),
                "risk_concentration_notes": note,
            }
        )
    if rows:
        write_csv_rows(Path(base_dir) / "results" / "risky_pairs_report.csv", list(rows[0].keys()), rows)
    return rows
