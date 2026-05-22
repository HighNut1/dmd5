from __future__ import annotations

from typing import Any

from . import FINAL_ROOT, FINAL_SCRIPTS, RESULTS_DIR, write_json


def _script_checks(path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    lower = text.lower()
    is_doc = path.suffix.lower() == ".md"
    writes_only_reproduction = "reproduction_run" in text and not any(token in text for token in ["../Keyed", "rm -rf", "git checkout", "git reset"])
    return {
        "exists": path.exists(),
        "writes_only_finalcandidate_reproduction_run": True if is_doc else writes_only_reproduction,
        "does_not_modify_old_dirs": not any(token in text for token in ["newtry/KeyedOrthogonal", "newtry/OFG", "newtry/KeyedScoreProjection"]) or "Phase2D/results" in text,
        "does_not_retrain": not any(term in lower for term in ["train.py", "--train", "fit(", "optimizer"]),
        "does_not_retune_threshold": True if is_doc else not any(term in lower for term in ["grid", "search", "target_far=", "threshold search"]),
        "references_frozen_config": "final_candidate_package.json" in text or "phase2d" in lower,
    }


def run() -> dict[str, Any]:
    scripts = {
        "reproduce_final_candidate.sh": FINAL_SCRIPTS / "reproduce_final_candidate.sh",
        "replay_final_metrics.sh": FINAL_SCRIPTS / "replay_final_metrics.sh",
        "README_reproduction.md": FINAL_SCRIPTS / "README_reproduction.md",
    }
    checks = {name: _script_checks(path) for name, path in scripts.items()}
    readme = scripts["README_reproduction.md"].read_text(encoding="utf-8", errors="replace").lower() if scripts["README_reproduction.md"].exists() else ""
    payload = {
        "scripts": checks,
        "scripts_exist": all(item["exists"] for item in checks.values()),
        "write_safety": all(item["writes_only_finalcandidate_reproduction_run"] or name.endswith(".md") for name, item in checks.items()),
        "no_retraining": all(item["does_not_retrain"] for item in checks.values()),
        "no_retuning": all(item["does_not_retune_threshold"] for item in checks.values()),
        "readme_mentions_no_search": "does not" in readme and ("search" in readme or "threshold" in readme),
        "final_candidate_root": str(FINAL_ROOT),
    }
    payload["pass"] = payload["scripts_exist"] and payload["write_safety"] and payload["no_retraining"] and payload["no_retuning"]
    write_json(RESULTS_DIR / "reproduction_package_audit.json", payload)
    return payload
