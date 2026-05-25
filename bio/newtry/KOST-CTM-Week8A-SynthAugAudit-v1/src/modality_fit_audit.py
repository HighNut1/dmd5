"""Assess modality fit of local synthetic assets."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_csv, write_json


def _fit(asset: dict[str, Any], kind: str) -> tuple[str, str, str]:
    text = (asset.get("path", "") + " " + asset.get("asset", "") + " " + asset.get("modality_guess", "")).lower()
    if kind == "enhancer":
        return "enhancement-only pseudo-style augmentation", "partial", "enhancer may support ridge/device style robustness but does not add identity diversity"
    if "latent" in text:
        return "latent/contactless transfer", "uncertain", "latent generator modality may not match rolled/plain DB1/current data"
    if "controlnet" in text or "diffusion" in text:
        return "style/device augmentation", "uncertain", "diffusion/control route requires license/weights and fingerprint-specific validation"
    if "print" in text or "finger" in text or "synth" in text:
        return "same-modality impression augmentation", "possible", "keyword suggests fingerprint synthesis, but fit needs sample smoke"
    return "unknown", "unknown", "insufficient modality evidence"


def run(generator_assets: list[dict[str, Any]], enhancer_assets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for kind, assets in [("generator", generator_assets), ("enhancer", enhancer_assets)]:
        for asset in assets:
            use_case, fit, comments = _fit(asset, kind)
            rows.append(
                {
                    "asset": asset["asset"],
                    "kind": kind,
                    "path": asset["path"],
                    "source_modality_expected": asset.get("modality_guess", "unknown") if kind == "generator" else "ridge/enhancement",
                    "target_fit_current": fit,
                    "target_fit_db1_a": fit,
                    "use_case": use_case,
                    "modality_fit": fit,
                    "comments": comments,
                }
            )
    fieldnames = ["asset", "kind", "path", "source_modality_expected", "target_fit_current", "target_fit_db1_a", "use_case", "modality_fit", "comments"]
    write_csv(ROOT / "results/modality_fit_audit.csv", rows, fieldnames)
    write_json(ROOT / "results/modality_fit_audit.json", {"assets": rows, "count": len(rows), "DB2_accessed": False})
    return rows
