from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ANCHORS = {
    "baseline_eer": 0.07289326765188835,
    "r0_replay_eer": 0.0727224958949097,
    "r0_hard_full1024_eer": 0.07816091954022988,
    "allpairs_eer": 0.0927801724137931,
    "overlap_proxy": 0.056689453124999956,
    "unknown_key_eer": 0.0,
    "revocation": 0.4090328508615494,
    "diagnostic_ternary_best": 0.07142857142857142,
    "diagnostic_weighted_best": 0.06748768472906404,
    "confidence_weighted_calibrated_final": 0.07717569786535304,
    "reliability_weighted_v2_final": 0.07520525451559934,
    "r0_weighted_selected_diagnostic_eer": 0.0722495894909688,
    "ofg_g2_hard_final_d4_eer": 0.0740952380952381,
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


def _state(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    return {
        "path": str(p),
        "exists": p.exists(),
        "readable": _readable(p) if p.exists() else False,
        "is_file": p.is_file(),
        "is_dir": p.is_dir(),
        "size": p.stat().st_size if p.exists() and p.is_file() else None,
    }


def _find_ofg_pair(root: str | Path) -> tuple[str | None, str | None, list[str]]:
    root_path = Path(root)
    hits: list[str] = []
    if not root_path.exists():
        return None, None, hits
    for train in root_path.rglob("train_embeddings.npz"):
        text = str(train).lower()
        if all(token in text for token in ["g2", "multichannel", "epoch001"]):
            test = train.with_name("test_embeddings.npz")
            hits.append(str(train.parent))
            if test.exists():
                return str(train), str(test), hits
    return None, None, hits


def _search_final_d4(project_root: str | Path, final_d4_config: str, profile_cache: str) -> dict[str, Any]:
    root = Path(project_root)
    out: dict[str, Any] = {
        "preferred_search_roots": [
            str(root / "CTM-chaotic" / "Final-D4-Freeze"),
            str(root / "CTM-chaotic" / "Deploy-Refine" / "cache" / "profile_cache.pkl"),
            str(root / "CTM-Net-v1"),
            str(root / "results" / "ctm_eval"),
        ],
        "configured_final_d4_config": _state(final_d4_config),
        "configured_profile_cache": _state(profile_cache),
        "profile_cache_hits": [],
        "selected_json_hits": [],
        "mask_json_hits": [],
        "user_key_hits": [],
    }
    for p in root.rglob("profile_cache.pkl"):
        out["profile_cache_hits"].append(str(p))
    for p in root.rglob("selected*.json"):
        out["selected_json_hits"].append(str(p))
    for p in root.rglob("mask*.json"):
        out["mask_json_hits"].append(str(p))
    for p in root.rglob("user_keys*.json"):
        out["user_key_hits"].append(str(p))
    cfg_ok = out["configured_final_d4_config"]["exists"] and out["configured_final_d4_config"]["readable"]
    profile_ok = out["configured_profile_cache"]["exists"] and out["configured_profile_cache"]["readable"]
    out["selected_available"] = bool(cfg_ok and profile_ok)
    out["selected_resource_mode"] = "profile_cache_seed0" if out["selected_available"] else "unavailable_full1024_only"
    return out


def run_resource_audit(config: dict[str, Any]) -> dict[str, Any]:
    root = Path(config["experiment_root"])
    config.setdefault("anchors", {}).update({k: config.get("anchors", {}).get(k, v) for k, v in ANCHORS.items()})

    ofg_train = config.get("ofg_g2_train_npz", "")
    ofg_test = config.get("ofg_g2_test_npz", "")
    ofg_hits: list[str] = []
    if not (Path(ofg_train).exists() and Path(ofg_test).exists()):
        found_train, found_test, ofg_hits = _find_ofg_pair(config["ofg_embedding_root"])
        if found_train and found_test:
            ofg_train, ofg_test = found_train, found_test
            config["ofg_g2_train_npz"] = found_train
            config["ofg_g2_test_npz"] = found_test
            for source in config["sources"]:
                if source["source_id"] == "OFGv1_G2_multichannel_epoch001":
                    source["train_npz"] = found_train
                    source["test_npz"] = found_test

    resources = {
        "datahub_manifests": {
            "fvc2004_current_finetune_train": _state(config["fvc2004_train_manifest"]),
            "fvc2004_current_final_test": _state(config["fvc2004_test_manifest"]),
        },
        "r0_embeddings": {
            "train": _state(config["r0_train_npz"]),
            "test": _state(config["r0_test_npz"]),
        },
        "ofg_g2_embeddings": {
            "train": _state(ofg_train),
            "test": _state(ofg_test),
            "fallback_search_root": config["ofg_embedding_root"],
            "fallback_hits": ofg_hits,
        },
        "final_d4_selected_resources": _search_final_d4(
            config["project_root"], config["final_d4_config"], config["profile_cache"]
        ),
        "anchors": dict(config["anchors"]),
    }
    source_states: list[dict[str, Any]] = []
    for source in config["sources"]:
        train = _state(source["train_npz"])
        test = _state(source["test_npz"])
        source_states.append(
            {
                "source_id": source["source_id"],
                "checkpoint": source.get("checkpoint", ""),
                "train_npz": train,
                "test_npz": test,
                "pair_available": bool(train["exists"] and train["readable"] and test["exists"] and test["readable"]),
            }
        )
    r0_available = any(s["source_id"] == "R0_DataHub_Replay" and s["pair_available"] for s in source_states)
    ofg_available = any(s["source_id"] == "OFGv1_G2_multichannel_epoch001" and s["pair_available"] for s in source_states)
    gate_reasons: list[str] = []
    for name, state in resources["datahub_manifests"].items():
        if not (state["exists"] and state["readable"]):
            gate_reasons.append(f"missing_or_unreadable_manifest:{name}")
    if not r0_available and not ofg_available:
        gate_reasons.append("R0 embeddings and OFG G2 embeddings are both unavailable")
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
        "checkpoint_modified": False,
        "datahub_modified": False,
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
