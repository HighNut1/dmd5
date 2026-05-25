"""Pre-registered augmentation manifest for Week5B smoke."""

from __future__ import annotations

from . import ROOT, write_json


def run() -> dict:
    payload = {
        "image_level_augmentation_registered_for_future": {
            "brightness_contrast": "small fixed range",
            "rotation": "small fixed range",
            "blur": "mild",
            "resize_consistency": True,
        },
        "feature_level_smoke_augmentation": "none",
        "no_label_leakage": True,
        "no_DB1_final": True,
        "no_DB2": True,
    }
    write_json(ROOT / "results/domain_augmentation_manifest.json", payload)
    return payload
