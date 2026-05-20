from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from metric_utils import MethodAuditData, MethodTarget, is_finite, to_float, write_csv_rows


def run_fixed_threshold_audit(
    config: dict[str, Any],
    targets: list[MethodTarget],
    audit_data_map: dict[str, MethodAuditData],
    base_dir: str | Path,
) -> tuple[list[dict[str, Any]], bool]:
    rows: list[dict[str, Any]] = []
    available = False
    for method in targets:
        audit_data = audit_data_map[method.method_id]
        if (
            audit_data.source_mode == "summary_only"
            or audit_data.unknown_genuine_scores is None
            or audit_data.unknown_impostor_scores is None
            or not is_finite(audit_data.tau_deploy)
        ):
            rows.append(
                {
                    "method_id": method.method_id,
                    "method_name": method.method_name,
                    "tau_deploy": math.nan,
                    "tau_source": "skipped_no_threshold",
                    "score_direction": audit_data.score_direction,
                    "num_unknown_scores": math.nan,
                    "num_unknown_genuine": math.nan,
                    "num_unknown_impostor": math.nan,
                    "unknown_genuine_accept_rate": math.nan,
                    "unknown_impostor_accept_rate": math.nan,
                    "unknown_all_accept_rate": math.nan,
                    "unknown_accept_count": math.nan,
                    "unknown_genuine_accept_count": math.nan,
                    "unknown_impostor_accept_count": math.nan,
                    "fixed_unknown_far": math.nan,
                    "fixed_unknown_far_status": "skipped_no_threshold",
                    "notes": ";".join(audit_data.notes),
                }
            )
            continue
        genuine = np.asarray(audit_data.unknown_genuine_scores, dtype=np.float64)
        impostor = np.asarray(audit_data.unknown_impostor_scores, dtype=np.float64)
        tau = float(audit_data.tau_deploy)
        gen_accept = genuine <= tau
        imp_accept = impostor <= tau
        all_accept = np.concatenate([gen_accept, imp_accept]).astype(np.bool_) if genuine.size or impostor.size else np.asarray([], dtype=np.bool_)
        row = {
            "method_id": method.method_id,
            "method_name": method.method_name,
            "tau_deploy": tau,
            "tau_source": "mean_stolen_key_eer_threshold_from_reconstructed_scores",
            "score_direction": audit_data.score_direction,
            "num_unknown_scores": int(genuine.size + impostor.size),
            "num_unknown_genuine": int(genuine.size),
            "num_unknown_impostor": int(impostor.size),
            "unknown_genuine_accept_rate": float(np.mean(gen_accept)) if genuine.size else math.nan,
            "unknown_impostor_accept_rate": float(np.mean(imp_accept)) if impostor.size else math.nan,
            "unknown_all_accept_rate": float(np.mean(all_accept)) if all_accept.size else math.nan,
            "unknown_accept_count": int(np.sum(all_accept)) if all_accept.size else 0,
            "unknown_genuine_accept_count": int(np.sum(gen_accept)) if genuine.size else 0,
            "unknown_impostor_accept_count": int(np.sum(imp_accept)) if impostor.size else 0,
            "fixed_unknown_far": float(np.mean(imp_accept)) if impostor.size else math.nan,
            "fixed_unknown_far_status": "ok",
            "notes": "primary_fixed_unknown_far=unknown_impostor_accept_rate",
        }
        rows.append(row)
        available = True
    if rows:
        write_csv_rows(Path(base_dir) / "results" / "fixed_threshold_audit.csv", list(rows[0].keys()), rows)
    return rows, available
