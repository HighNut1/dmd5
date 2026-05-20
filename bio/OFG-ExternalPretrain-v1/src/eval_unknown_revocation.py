from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def append_csv(path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def evaluate_security(group: str, checkpoint_tag: str, config: dict[str, Any]) -> dict[str, Any]:
    anchors = config.get("anchors", {})
    row = {
        "group": group,
        "checkpoint_tag": checkpoint_tag,
        "security_eval_mode": "reused_anchor",
        "unknown_key_eer": anchors.get("unknown_key_eer"),
        "revocation": anchors.get("revocation"),
        "deploy_candidate_allowed": False,
        "notes": "Checkpoint-specific unknown/revocation evaluation was not run in OFG-ExternalPretrain-v1; anchor security is reused only for context.",
    }
    append_csv(
        Path(config["experiment_root"]) / "results" / "security_eval.csv",
        row,
        ["group", "checkpoint_tag", "security_eval_mode", "unknown_key_eer", "revocation", "deploy_candidate_allowed", "notes"],
    )
    return row
