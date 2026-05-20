from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _readable(path: Path) -> bool:
    try:
        with path.open("rb"):
            return True
    except OSError:
        return False


def _file_state(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    return {"path": str(p), "exists": p.exists(), "readable": _readable(p) if p.is_file() else p.is_dir(), "size": p.stat().st_size if p.exists() and p.is_file() else None}


def _embedding_pair_state(source: dict[str, Any]) -> dict[str, Any]:
    train = _file_state(source["train_npz"])
    test = _file_state(source["test_npz"])
    return {
        "method_id": source["method_id"],
        "source_experiment": source.get("source_experiment", ""),
        "source_family": source.get("source_family", ""),
        "checkpoint_tag": source.get("checkpoint_tag", ""),
        "train_npz": train,
        "test_npz": test,
        "pair_available": bool(train["exists"] and train["readable"] and test["exists"] and test["readable"]),
    }


def run_resource_audit(config: dict[str, Any]) -> dict[str, Any]:
    root = Path(config["experiment_root"])
    resources = {
        "r0_train_npz": _file_state(config["r0_train_npz"]),
        "r0_test_npz": _file_state(config["r0_test_npz"]),
        "ofg_embedding_root": _file_state(config["ofg_embedding_root"]),
        "external_embedding_root": _file_state(config["external_embedding_root"]),
        "r0_checkpoint": _file_state(config["r0_checkpoint"]),
        "fvc2004_train_manifest": _file_state(config["fvc2004_train_manifest"]),
        "fvc2004_test_manifest": _file_state(config["fvc2004_test_manifest"]),
        "final_d4_config": _file_state(config["final_d4_config"]),
        "profile_cache": _file_state(config["profile_cache"]),
    }
    source_states = [_embedding_pair_state(source) for source in config["sources"]]
    available = [row for row in source_states if row["pair_available"]]
    r0_available = any(row["method_id"] == "R0_DataHub_Replay" and row["pair_available"] for row in source_states)
    ofg_available = any(row["source_family"] == "ofg_v1" and row["pair_available"] for row in source_states)
    external_available = any(row["source_family"] == "external_v1" and row["pair_available"] for row in source_states)
    selected_available = bool(resources["final_d4_config"]["exists"] and resources["final_d4_config"]["readable"] and resources["profile_cache"]["exists"] and resources["profile_cache"]["readable"])
    gate_reasons: list[str] = []
    if not available:
        gate_reasons.append("all requested embeddings are unavailable")
    for key in ["r0_checkpoint", "fvc2004_train_manifest", "fvc2004_test_manifest"]:
        if not resources[key]["exists"] or not resources[key]["readable"]:
            gate_reasons.append(f"required resource missing or unreadable: {key}")
    payload = {
        "resources": resources,
        "embedding_sources": source_states,
        "r0_embedding_available": r0_available,
        "ofg_embeddings_available": ofg_available,
        "external_embeddings_available": external_available,
        "final_d4_selected_resources_available": selected_available,
        "selected_resource_mode": "profile_cache_seed0" if selected_available else "unavailable",
        "actually_trained": False,
        "ssl_used": False,
        "ctm_selected_bit_loss_used": False,
        "rab_hard_pair_used": False,
        "nct_used": False,
        "new_augmented_images_generated": False,
        "gate_passed": len(gate_reasons) == 0,
        "gate_failed": len(gate_reasons) > 0,
        "gate_reasons": gate_reasons,
    }
    write_json(root / "results" / "input_resource_audit.json", payload)
    return payload
