"""Build development-only data source manifest."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json
from .mixed_domain_dataset import load_smoke_data


def run(config: dict[str, Any]) -> dict[str, Any]:
    _, report = load_smoke_data(config)
    manifest = {
        **report,
        "label_finger_mapping_policy": "use existing finger_ids/user_ids; no relabeling with DB2",
        "augmentation_policy": "pre-registered light image augmentation for future image-level training; feature-level smoke uses no image augmentation",
        "training_sources": ["DB1 calibration", "DB1 validation"] + (["current-protocol embeddings"] if report["current_anchor_available"] else []),
        "DB1_final_used_for_training": False,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/data_source_manifest.json", manifest)
    return manifest
