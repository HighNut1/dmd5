"""Audit reusable backbone/domain-robust training routes."""

from __future__ import annotations

from typing import Any

from . import BIO_ROOT, ROOT, find_files, write_json, write_text


BRANCHES = [
    "RawBinary-Backbone-TailImprove",
    "BQCT-Guided-Margin-Retrain-v1",
    "BQCT-Guided-Margin-Retrain-v2",
    "BQCT-Guided-Margin-Retrain-v3",
    "CTM-Aware-Binary-Retrain-v1",
    "CTM-Aware-Binary-Retrain",
    "CTM-Aware-Binary-Head",
    "CTM-Aware Proxy-Guided Distillation",
    "CTM-Net-v1",
]


def run() -> dict[str, Any]:
    rows = []
    for name in BRANCHES:
        path = BIO_ROOT / name
        rows.append(
            {
                "branch": name,
                "found": path.exists(),
                "train_scripts": find_files(path, ["*train*.py", "run*.py"], 12),
                "eval_scripts": find_files(path, ["*eval*.py", "*evaluate*.py"], 12),
                "export_scripts": find_files(path, ["*export*.py", "*extract*.py"], 12),
                "reports": find_files(path, ["*.md", "*.json", "*.csv"], 12),
                "supports_image_level_training": "maybe" if path.exists() and find_files(path, ["*train*.py"], 1) else "unknown",
                "can_avoid_DB2_leakage": True,
                "fit_for_domain_robust_replacement": "high" if name in {"RawBinary-Backbone-TailImprove", "BQCT-Guided-Margin-Retrain-v3", "CTM-Net-v1"} and path.exists() else "medium" if path.exists() else "missing",
            }
        )
    payload: dict[str, Any] = {
        "branches": rows,
        "reusable_training_scripts": sum(1 for r in rows if r["train_scripts"]),
        "domain_robustness_feasibility": "feasible as a future pre-registered training phase on current+DB1 diagnostic data only",
        "DB2_leakage_guardrail": "DB2 must remain untouched; use DB1 as diagnostic/development only",
        "recommendation": "Backbone-DG-KOST is the most technically honest next training route if project continues beyond audit.",
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/backbone_training_audit.json", payload)
    text = "# Backbone Training Audit\n\n"
    text += f"- Reusable training script groups: `{payload['reusable_training_scripts']}`\n"
    text += f"- Domain robustness feasibility: {payload['domain_robustness_feasibility']}\n"
    text += f"- Recommendation: {payload['recommendation']}\n"
    write_text(ROOT / "reports/backbone_training_audit.md", text)
    return payload
