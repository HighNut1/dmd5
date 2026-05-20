from __future__ import annotations

from pathlib import Path
from typing import Any

from .reporting import OLD_RAB_ROOT, read_csv, read_json


REQUIRED_RAB_FILES = [
    "rab_decision_report.json",
    "best_rab_candidate.json",
    "rab_all_summary.csv",
    "rab_v0_region_diagnostics.csv",
    "rab_v0_block_eer.csv",
    "rab_v0_error_complementarity.csv",
    "rab_v0_global_plus_region_probe.csv",
    "rab_v2_quorum_fusion_grid.csv",
    "rab_v2_error_change_report.csv",
    "rab_v3_unknown_key_eval.csv",
    "rab_v3_revocation_eval.csv",
]


def load_old_rab_outputs() -> dict[str, Any]:
    result_dir = OLD_RAB_ROOT / "results"
    payload: dict[str, Any] = {"result_dir": str(result_dir), "files": {}}
    for name in REQUIRED_RAB_FILES:
        path = result_dir / name
        if path.suffix == ".json":
            content = read_json(path, default=None)
        else:
            content = read_csv(path)
        payload["files"][name] = {
            "path": str(path),
            "found": path.exists(),
            "content": content,
            "row_count": len(content) if isinstance(content, list) else None,
        }
    return payload

