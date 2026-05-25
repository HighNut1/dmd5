"""Build external asset candidate list without downloading anything."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_csv, write_json

FIELDNAMES = [
    "asset_name",
    "asset_type",
    "expected_license",
    "expected_use",
    "requires_network_download",
    "requires_weights",
    "requires_dataset",
    "research_only_or_noncommercial",
    "modality_fit",
    "priority",
    "risk",
    "needs_manual_approval",
]


def _rows() -> list[dict[str, Any]]:
    return [
        {"asset_name": "IMPOSE", "asset_type": "generator", "expected_license": "unknown/to_verify", "expected_use": "synthetic fingerprint generation audit candidate", "requires_network_download": True, "requires_weights": True, "requires_dataset": False, "research_only_or_noncommercial": "unknown", "modality_fit": "to_verify", "priority": "medium", "risk": "high", "needs_manual_approval": True},
        {"asset_name": "Clarkson Fingerprint Generator", "asset_type": "generator", "expected_license": "research-only/to_verify", "expected_use": "controlled synthetic sample source if separately approved", "requires_network_download": True, "requires_weights": False, "requires_dataset": False, "research_only_or_noncommercial": "likely", "modality_fit": "plain/rolled_to_verify", "priority": "medium", "risk": "high", "needs_manual_approval": True},
        {"asset_name": "SynFing / fingerprint-generator", "asset_type": "generator", "expected_license": "MIT/BSD-family candidate, unverified", "expected_use": "synthetic sample generation after license/hash/notice capture", "requires_network_download": True, "requires_weights": False, "requires_dataset": False, "research_only_or_noncommercial": "unknown", "modality_fit": "synthetic_plain_to_verify", "priority": "high", "risk": "medium", "needs_manual_approval": True},
        {"asset_name": "FPGAN-Control", "asset_type": "generator", "expected_license": "unknown/to_verify", "expected_use": "generator/enhancer reference only unless approved", "requires_network_download": True, "requires_weights": True, "requires_dataset": False, "research_only_or_noncommercial": "unknown", "modality_fit": "fingerprint_generation_to_verify", "priority": "medium", "risk": "high", "needs_manual_approval": True},
        {"asset_name": "Synthetic Latent Fingerprint Generator", "asset_type": "generator", "expected_license": "research-only/to_verify", "expected_use": "latent synthesis only if separate approval", "requires_network_download": True, "requires_weights": False, "requires_dataset": False, "research_only_or_noncommercial": "likely", "modality_fit": "latent_mismatch_risk", "priority": "low", "risk": "high", "needs_manual_approval": True},
        {"asset_name": "FpEnhancer / ULPrint", "asset_type": "enhancer", "expected_license": "unknown/to_verify", "expected_use": "preprocessing/enhancement candidate", "requires_network_download": True, "requires_weights": True, "requires_dataset": False, "research_only_or_noncommercial": "unknown", "modality_fit": "enhancement_to_verify", "priority": "medium", "risk": "high", "needs_manual_approval": True},
        {"asset_name": "Fixed-length fingerprint extractors / DeepPrint-compatible repo", "asset_type": "fixed_length_extractor", "expected_license": "Apache-2.0/MIT/BSD candidate, unverified", "expected_use": "external fixed-length representation baseline if separately approved", "requires_network_download": True, "requires_weights": True, "requires_dataset": False, "research_only_or_noncommercial": "unknown", "modality_fit": "high_if_plain_fingerprint", "priority": "high", "risk": "medium", "needs_manual_approval": True},
        {"asset_name": "FLARE dense descriptor", "asset_type": "dense_descriptor", "expected_license": "unknown/to_verify", "expected_use": "dense descriptor comparison only if license allows", "requires_network_download": True, "requires_weights": True, "requires_dataset": False, "research_only_or_noncommercial": "unknown", "modality_fit": "descriptor_to_verify", "priority": "medium", "risk": "medium", "needs_manual_approval": True},
        {"asset_name": "FDD dense descriptor", "asset_type": "dense_descriptor", "expected_license": "unknown/to_verify", "expected_use": "dense descriptor comparison only if license allows", "requires_network_download": True, "requires_weights": True, "requires_dataset": False, "research_only_or_noncommercial": "unknown", "modality_fit": "descriptor_to_verify", "priority": "medium", "risk": "medium", "needs_manual_approval": True},
    ]


def run() -> list[dict[str, Any]]:
    rows = _rows()
    write_csv(ROOT / "asset_candidates/external_asset_candidates.csv", rows, FIELDNAMES)
    write_json(ROOT / "asset_candidates/external_asset_candidates.json", {"candidates": rows, "downloaded": False, "installed": False, "DB2_accessed": False})
    return rows
