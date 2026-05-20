from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def evaluate_security(config: dict[str, Any], selected_config: dict[str, Any]) -> dict[str, Any]:
    project_root = Path(config["project_root"])
    user_key_hits = [str(p) for p in project_root.rglob("user_keys*.json")]
    profile_hits = [str(p) for p in project_root.rglob("profile_cache.pkl")]
    payload = {
        "security_eval_available": False,
        "security_eval_mode": "unavailable_for_ternary",
        "unknown_key_eer": None,
        "revocation": None,
        "cross_version_distance": "unavailable",
        "cross_version_distance_pass": False,
        "stolen_key_eer": None,
        "same_key_genuine_mean": None,
        "same_key_impostor_mean": None,
        "other_key_impostor_mean": None,
        "deploy_candidate": False,
        "diagnostic_candidate": True,
        "source_id": selected_config.get("source_id"),
        "tau": selected_config.get("tau"),
        "min_effective_bits": selected_config.get("min_effective_bits"),
        "dim_mode": selected_config.get("dim_mode"),
        "note": "Ternary CTM introduces zero-valued masked positions, so hard-binary unknown-key/revocation/cross-version security metrics are not inherited. No checkpoint-specific ternary security protocol was available in this run.",
        "user_key_resource_hits": user_key_hits[:20],
        "profile_cache_hits": profile_hits[:20],
    }
    root = Path(config["experiment_root"])
    (root / "results" / "security_eval.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    fields = [
        "security_eval_available", "security_eval_mode", "unknown_key_eer", "revocation", "cross_version_distance",
        "cross_version_distance_pass", "stolen_key_eer", "same_key_genuine_mean", "same_key_impostor_mean",
        "other_key_impostor_mean", "deploy_candidate", "diagnostic_candidate", "source_id", "tau",
        "min_effective_bits", "dim_mode", "note",
    ]
    with (root / "results" / "security_eval.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({key: payload.get(key, "") for key in fields})
    return payload

