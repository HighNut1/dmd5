from __future__ import annotations

from pathlib import Path
from typing import Any

from auto_search_common import (
    ALIGNED_CHECKPOINT,
    CTM_FINAL_D4,
    IMAGE_PATH_CANDIDATES,
    PROFILE_CACHE,
    REFERENCE_INPUTS,
    ROOT,
    TEST_EMBEDDINGS,
    TRAIN_EMBEDDINGS,
    ensure_dirs,
    load_embedding_source,
    load_profile_reliability,
    write_json,
)


def audit_resources(load_arrays: bool = False) -> dict[str, Any]:
    ensure_dirs()
    image_selected = next((path for path in IMAGE_PATH_CANDIDATES if path.exists()), None)
    required_ctm = [
        CTM_FINAL_D4 / "final_d4_results.json",
        CTM_FINAL_D4 / "final_d4_config.json",
        CTM_FINAL_D4 / "final_d4_manifest.json",
        CTM_FINAL_D4 / "final_d4_selected_bits_audit.csv",
    ]
    audit: dict[str, Any] = {
        "write_root": str(ROOT),
        "no_old_directory_writes": True,
        "train_embeddings": {"path": str(TRAIN_EMBEDDINGS), "exists": TRAIN_EMBEDDINGS.exists(), "loaded": False},
        "test_embeddings": {"path": str(TEST_EMBEDDINGS), "exists": TEST_EMBEDDINGS.exists(), "loaded": False},
        "aligned_checkpoint": {"path": str(ALIGNED_CHECKPOINT), "exists": ALIGNED_CHECKPOINT.exists(), "loaded": False},
        "image_data_priority": [{"path": str(path), "exists": path.exists()} for path in IMAGE_PATH_CANDIDATES],
        "image_data_selected": None if image_selected is None else str(image_selected),
        "ctm_resource_root": {"path": str(CTM_FINAL_D4), "exists": CTM_FINAL_D4.exists()},
        "ctm_required_files": [{"path": str(path), "exists": path.exists()} for path in required_ctm],
        "profile_cache": {"path": str(PROFILE_CACHE), "exists": PROFILE_CACHE.exists(), "loaded": False},
        "prior_sources": [{"path": str(path), "exists": path.exists(), "loaded": False} for path in REFERENCE_INPUTS],
        "loaded_resources": [],
        "missing_sources": [],
        "valid_for_template_level_search": False,
    }
    if load_arrays:
        try:
            train = load_embedding_source("train", TRAIN_EMBEDDINGS)
            audit["train_embeddings"]["loaded"] = True
            audit["train_embeddings"]["field_audit"] = train.field_audit
            audit["loaded_resources"].append(str(TRAIN_EMBEDDINGS))
        except Exception as exc:
            audit["train_embeddings"]["error"] = repr(exc)
        try:
            test = load_embedding_source("test", TEST_EMBEDDINGS)
            audit["test_embeddings"]["loaded"] = True
            audit["test_embeddings"]["field_audit"] = test.field_audit
            audit["loaded_resources"].append(str(TEST_EMBEDDINGS))
        except Exception as exc:
            audit["test_embeddings"]["error"] = repr(exc)
        try:
            _, profile_audit, _ = load_profile_reliability()
            audit["profile_cache"]["loaded"] = True
            audit["profile_cache"].update(profile_audit)
            audit["loaded_resources"].append(str(PROFILE_CACHE))
        except Exception as exc:
            audit["profile_cache"]["error"] = repr(exc)
    for item in audit["prior_sources"]:
        path = Path(item["path"])
        if path.exists():
            item["loaded"] = True
            audit["loaded_resources"].append(str(path))
        else:
            audit["missing_sources"].append(str(path))
    for item in [audit["train_embeddings"], audit["test_embeddings"], audit["ctm_resource_root"]]:
        if not item["exists"]:
            audit["missing_sources"].append(item["path"])
    for item in audit["ctm_required_files"]:
        if not item["exists"]:
            audit["missing_sources"].append(item["path"])
    audit["valid_for_template_level_search"] = bool(
        audit["train_embeddings"]["exists"]
        and audit["test_embeddings"]["exists"]
        and audit["ctm_resource_root"]["exists"]
        and all(item["exists"] for item in audit["ctm_required_files"])
    )
    write_json(ROOT / "results" / "input_resource_audit.json", audit)
    return audit


def main() -> None:
    audit_resources(load_arrays=True)


if __name__ == "__main__":
    main()
