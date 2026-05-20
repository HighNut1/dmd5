from __future__ import annotations

import json
from pathlib import Path
from typing import Any


R0_ANCHOR = {
    "baseline_eer": 0.07289326765188835,
    "r0_replay_eer": 0.0727224958949097,
    "r0_hard_full1024_eer": 0.07816091954022988,
    "allpairs_eer": 0.0927801724137931,
    "overlap_proxy": 0.056689453124999956,
    "unknown_key_eer": 0.0,
    "revocation": 0.4090328508615494,
}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _readable(path: Path) -> bool:
    try:
        if path.is_dir():
            return True
        with path.open("rb"):
            return True
    except OSError:
        return False


def _file_state(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    return {
        "path": str(p),
        "exists": p.exists(),
        "readable": _readable(p) if p.exists() else False,
        "is_file": p.is_file(),
        "is_dir": p.is_dir(),
        "size": p.stat().st_size if p.exists() and p.is_file() else None,
    }


def _find_ofg_g2_pair(root: str | Path) -> tuple[str | None, str | None, list[str]]:
    root_path = Path(root)
    hits: list[str] = []
    if not root_path.exists():
        return None, None, hits
    for train in root_path.rglob("train_embeddings.npz"):
        text = str(train).lower()
        if all(token in text for token in ["g2", "multichannel", "epoch001"]):
            test = train.with_name("test_embeddings.npz")
            if test.exists():
                hits.append(str(train.parent))
                return str(train), str(test), hits
            hits.append(str(train.parent))
    return None, None, hits


def _search_selected_resources(project_root: str | Path, configured_final_d4: str, configured_profile: str) -> dict[str, Any]:
    root = Path(project_root)
    candidates = {
        "configured_final_d4_config": _file_state(configured_final_d4),
        "configured_profile_cache": _file_state(configured_profile),
        "search_roots": [
            str(root / "CTM-chaotic" / "Final-D4-Freeze"),
            str(root / "CTM-chaotic" / "Deploy-Refine" / "cache" / "profile_cache.pkl"),
            str(root / "CTM-Net-v1"),
            str(root / "results" / "ctm_eval"),
        ],
        "profile_cache_hits": [],
        "selected_json_hits": [],
        "mask_json_hits": [],
        "user_key_hits": [],
    }
    for p in root.rglob("profile_cache.pkl"):
        candidates["profile_cache_hits"].append(str(p))
    for p in root.rglob("selected*.json"):
        candidates["selected_json_hits"].append(str(p))
    for p in root.rglob("mask*.json"):
        candidates["mask_json_hits"].append(str(p))
    for p in root.rglob("user_keys*.json"):
        candidates["user_key_hits"].append(str(p))
    final_cfg_ok = candidates["configured_final_d4_config"]["exists"] and candidates["configured_final_d4_config"]["readable"]
    profile_ok = candidates["configured_profile_cache"]["exists"] and candidates["configured_profile_cache"]["readable"]
    candidates["selected_available"] = bool(final_cfg_ok and profile_ok)
    candidates["selected_resource_mode"] = "profile_cache_seed0" if candidates["selected_available"] else "unavailable"
    return candidates


def _source_state(source: dict[str, Any]) -> dict[str, Any]:
    train = _file_state(source["train_npz"])
    test = _file_state(source["test_npz"])
    return {
        "source_id": source["source_id"],
        "source_name": source.get("source_name", source["source_id"]),
        "checkpoint": source.get("checkpoint", ""),
        "source_family": source.get("source_family", ""),
        "train_npz": train,
        "test_npz": test,
        "pair_available": bool(train["exists"] and train["readable"] and test["exists"] and test["readable"]),
    }


def run_resource_audit(config: dict[str, Any]) -> dict[str, Any]:
    root = Path(config["experiment_root"])
    ofg_train = config.get("ofg_g2_train_npz")
    ofg_test = config.get("ofg_g2_test_npz")
    if not (Path(ofg_train).exists() and Path(ofg_test).exists()):
        found_train, found_test, _hits = _find_ofg_g2_pair(config["ofg_embedding_root"])
        if found_train and found_test:
            ofg_train, ofg_test = found_train, found_test
            for source in config["sources"]:
                if source["source_id"] == "OFGv1_G2_multichannel_epoch001":
                    source["train_npz"] = found_train
                    source["test_npz"] = found_test

    resources = {
        "datahub_manifests": {
            "fvc2004_current_finetune_train": _file_state(config["fvc2004_train_manifest"]),
            "fvc2004_current_final_test": _file_state(config["fvc2004_test_manifest"]),
        },
        "r0_embeddings": {
            "train": _file_state(config["r0_train_npz"]),
            "test": _file_state(config["r0_test_npz"]),
        },
        "ofg_g2_embeddings": {
            "train": _file_state(ofg_train),
            "test": _file_state(ofg_test),
            "fallback_search_root": config["ofg_embedding_root"],
        },
        "final_d4_selected_resources": _search_selected_resources(
            config["project_root"], config["final_d4_config"], config["profile_cache"]
        ),
        "r0_anchor": dict(config.get("anchors", R0_ANCHOR)),
    }
    source_states = [_source_state(source) for source in config["sources"]]
    r0_available = any(row["source_id"] == "R0_DataHub_Replay" and row["pair_available"] for row in source_states)
    ofg_available = any(row["source_id"] == "OFGv1_G2_multichannel_epoch001" and row["pair_available"] for row in source_states)
    gate_reasons: list[str] = []
    if not r0_available and not ofg_available:
        gate_reasons.append("R0 embeddings and OFG G2 embeddings are both unavailable")
    for name, state in resources["datahub_manifests"].items():
        if not state["exists"] or not state["readable"]:
            gate_reasons.append(f"required DataHub manifest missing or unreadable: {name}")
    payload = {
        "resources": resources,
        "embedding_sources": source_states,
        "r0_embedding_available": r0_available,
        "ofg_g2_embedding_available": ofg_available,
        "final_d4_selected_resources_available": bool(resources["final_d4_selected_resources"]["selected_available"]),
        "selected_resource_mode": resources["final_d4_selected_resources"]["selected_resource_mode"],
        "actually_trained": False,
        "model_modified": False,
        "backbone_modified": False,
        "ofg_checkpoint_modified": False,
        "ctm_selected_bit_loss_used": False,
        "rab_hard_pair_used": False,
        "nct_used": False,
        "ssl_used": False,
        "new_augmented_images_generated": False,
        "downloads_performed": False,
        "gate_passed": len(gate_reasons) == 0,
        "gate_failed": len(gate_reasons) > 0,
        "gate_reasons": gate_reasons,
    }
    write_json(root / "results" / "input_resource_audit.json", payload)
    if gate_reasons:
        write_json(root / "results" / "invalid_report.json", payload)
    return payload
