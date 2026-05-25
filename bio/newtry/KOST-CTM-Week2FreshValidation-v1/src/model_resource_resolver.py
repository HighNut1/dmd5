"""Resolve frozen model/exporter resources for the Week2B bridge.

This module only audits existing artifacts. It does not modify checkpoints,
DataHub files, old embeddings, or historical results.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import BIO_ROOT, ROOT, file_record, read_csv_dicts, rel_path, sha256_file, write_json


H1_CHECKPOINT = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/checkpoints/H1_datahub_score_soft_step6.pth"
H1_MODEL_DEF = BIO_ROOT / "models/backbone/resnet34/model.py"
H1_LOADER = BIO_ROOT / "newtry/OFGG2FusionThresholdDistill-v2/src/h1_model_loader.py"
H1_PREPROCESS = BIO_ROOT / "newtry/OFGG2FusionThresholdDistill-v2/src/distill_dataset.py"
H1_REF_TEST = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/embeddings/H1_datahub_score_soft_step6/test_embeddings.npz"
H1_REF_TRAIN = BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/embeddings/H1_datahub_score_soft_step6/train_embeddings.npz"

G2_CHECKPOINT = BIO_ROOT / "OFG-HashNet-v1/checkpoints/G2_OFG_multichannel/epoch001.pth"
G2_MODEL_DEF = BIO_ROOT / "OFG-HashNet-v1/src/ofg_models.py"
G2_LOADER = BIO_ROOT / "OFG-HashNet-v1/src/model_loader.py"
G2_PREPROCESS = BIO_ROOT / "OFG-HashNet-v1/src/datahub_loader.py"
G2_EXPORTER = BIO_ROOT / "OFG-HashNet-v1/src/export_embeddings.py"
G2_CONFIG = BIO_ROOT / "OFG-HashNet-v1/configs/ofg_v1_default.json"
G2_REF_TEST = BIO_ROOT / "OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/test_embeddings.npz"
G2_REF_TRAIN = BIO_ROOT / "OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/train_embeddings.npz"

DATAHUB_MASTER = BIO_ROOT / "DataHub/v1/manifests/datahub_master_manifest.csv"
FRESH_MANIFEST = ROOT / "results/fresh_image_manifest.csv"


def _npz_has(path: Path, keys: list[str]) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return all(key in data.files for key in keys)
    except Exception:
        return False


def _count_fresh_datahub_matches() -> dict[str, Any]:
    if not DATAHUB_MASTER.exists() or not FRESH_MANIFEST.exists():
        return {
            "fresh_datahub_manifest_available": False,
            "fresh_datahub_rows_matched": 0,
            "fresh_datahub_rows_expected": 0,
            "fresh_standard_images_found": 0,
            "fresh_prior_npz_found": 0,
        }
    fresh_rows = read_csv_dicts(FRESH_MANIFEST)
    wanted = {
        (BIO_ROOT / row["path"]).resolve().as_posix()
        if not Path(row["path"]).is_absolute()
        else Path(row["path"]).resolve().as_posix()
        for row in fresh_rows
    }
    matched = 0
    standard_found = 0
    prior_found = 0
    with DATAHUB_MASTER.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            original = Path(row.get("original_image_path", "")).resolve().as_posix()
            if original not in wanted:
                continue
            matched += 1
            if Path(row.get("standard_image_path", "")).exists():
                standard_found += 1
            if Path(row.get("prior_npz_path", "")).exists():
                prior_found += 1
    return {
        "fresh_datahub_manifest_available": True,
        "fresh_datahub_rows_matched": matched,
        "fresh_datahub_rows_expected": len(wanted),
        "fresh_standard_images_found": standard_found,
        "fresh_prior_npz_found": prior_found,
        "fresh_datahub_mapping_complete": matched == len(wanted) and standard_found == len(wanted) and prior_found == len(wanted),
    }


def run() -> dict[str, Any]:
    g2_ref_has_paths = _npz_has(G2_REF_TEST, ["prebinary_z", "image_paths"])
    h1_ref_has_paths = _npz_has(H1_REF_TEST, ["prebinary_z", "image_paths"])
    fresh_map = _count_fresh_datahub_matches()
    blocking_issues: list[str] = []
    if not G2_CHECKPOINT.exists():
        blocking_issues.append("missing frozen G2 checkpoint")
    if not G2_MODEL_DEF.exists():
        blocking_issues.append("missing frozen G2 model definition")
    if not G2_PREPROCESS.exists():
        blocking_issues.append("missing frozen G2 preprocessing source")
    if not g2_ref_has_paths:
        blocking_issues.append("missing G2 reference embeddings with prebinary_z and image_paths")
    if not fresh_map.get("fresh_datahub_mapping_complete"):
        blocking_issues.append("fresh FVC2002_DB1_A does not have complete read-only DataHub standard/prior mapping")

    resources = [
        file_record(H1_CHECKPOINT, "H1 frozen checkpoint", True),
        file_record(H1_MODEL_DEF, "H1 model definition", True),
        file_record(H1_LOADER, "H1 historical loader", False),
        file_record(H1_PREPROCESS, "H1 preprocessing source", True),
        file_record(H1_REF_TEST, "H1 reference test embeddings", True),
        file_record(H1_REF_TRAIN, "H1 reference train embeddings", False),
        file_record(G2_CHECKPOINT, "G2 frozen checkpoint", True),
        file_record(G2_MODEL_DEF, "G2 model definition", True),
        file_record(G2_LOADER, "G2 historical loader", False),
        file_record(G2_PREPROCESS, "G2 preprocessing source", True),
        file_record(G2_EXPORTER, "G2 historical exporter", False),
        file_record(G2_CONFIG, "G2 default config", False),
        file_record(G2_REF_TEST, "G2 reference test embeddings", True),
        file_record(G2_REF_TRAIN, "G2 reference train embeddings", False),
        file_record(DATAHUB_MASTER, "DataHub master manifest for read-only preprocessing mapping", True),
    ]
    payload = {
        "h1_checkpoint_found": H1_CHECKPOINT.exists(),
        "g2_checkpoint_found": G2_CHECKPOINT.exists(),
        "h1_model_def_found": H1_MODEL_DEF.exists(),
        "g2_model_def_found": G2_MODEL_DEF.exists(),
        "h1_preprocess_found": H1_PREPROCESS.exists(),
        "g2_preprocess_found": G2_PREPROCESS.exists(),
        "g2_reference_embeddings_found": G2_REF_TEST.exists(),
        "g2_reference_image_paths_found": g2_ref_has_paths,
        "h1_reference_embeddings_found": H1_REF_TEST.exists(),
        "h1_reference_image_paths_found": h1_ref_has_paths,
        "datahub_master_manifest": rel_path(DATAHUB_MASTER),
        **fresh_map,
        "resources": resources,
        "blocking_issues": blocking_issues,
        "read_only": True,
        "old_artifacts_modified": False,
        "training_run": False,
    }
    write_json(ROOT / "results/exporter_resource_audit.json", payload)
    return payload


def load() -> dict[str, Any]:
    from . import read_json

    return read_json(ROOT / "results/exporter_resource_audit.json", {})
