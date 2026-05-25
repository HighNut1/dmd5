"""Audit whether Week5B export routed each group to its own checkpoint."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from . import ROOT, WEEK5B, npz_scalar, read_csv_dicts, sha256_file, write_csv, write_json


def run(config: dict[str, Any]) -> dict[str, Any]:
    export_rows = {r["group"]: r for r in read_csv_dicts(WEEK5B / "results/embedding_export_summary.csv")}
    rows = []
    all_alias_g0 = True
    pass_all = True
    for group in config["groups"]:
        npz_path = WEEK5B / "embeddings" / f"{group}_db1_embeddings.npz"
        export = export_rows.get(group, {})
        ckpt_rel = export.get("checkpoint", "")
        ckpt_path = WEEK5B / ckpt_rel if ckpt_rel and ckpt_rel != "identity_replay" else None
        npz_group = ""
        npz_checkpoint = ""
        metadata_complete = False
        metadata_correct = False
        timestamp_ok = False
        if npz_path.exists():
            z = np.load(npz_path, allow_pickle=True)
            npz_group = npz_scalar(z["group"]) if "group" in z.files else ""
            npz_checkpoint = npz_scalar(z["checkpoint"]) if "checkpoint" in z.files else ""
            metadata_complete = "group" in z.files and "checkpoint" in z.files
            metadata_correct = npz_group == group and (group == "G0_no_train_replay" or npz_checkpoint == ckpt_rel)
            if ckpt_path and ckpt_path.exists():
                timestamp_ok = os.path.getmtime(npz_path) >= os.path.getmtime(ckpt_path)
            else:
                timestamp_ok = group == "G0_no_train_replay"
        is_g0_alias = group != "G0_no_train_replay" and npz_checkpoint in ("identity_replay", "checkpoints/G0_no_train_replay/replay_manifest.json")
        all_alias_g0 = all_alias_g0 and (group == "G0_no_train_replay" or is_g0_alias)
        route_pass = bool(metadata_complete and metadata_correct and timestamp_ok and not is_g0_alias)
        if group != "G0_no_train_replay":
            pass_all = pass_all and route_pass
        rows.append(
            {
                "group": group,
                "summary_checkpoint": ckpt_rel,
                "summary_checkpoint_hash": export.get("checkpoint_hash", ""),
                "npz_group": npz_group,
                "npz_checkpoint": npz_checkpoint,
                "npz_metadata_complete": metadata_complete,
                "npz_metadata_correct": metadata_correct,
                "npz_after_checkpoint": timestamp_ok,
                "uses_g0_checkpoint": is_g0_alias,
                "checkpoint_hash_matches_summary": sha256_file(ckpt_path) == export.get("checkpoint_hash") if ckpt_path else group == "G0_no_train_replay",
                "export_routing_pass": route_pass,
            }
        )
    write_csv(ROOT / "results/export_routing_audit.csv", rows, ["group", "summary_checkpoint", "summary_checkpoint_hash", "npz_group", "npz_checkpoint", "npz_metadata_complete", "npz_metadata_correct", "npz_after_checkpoint", "uses_g0_checkpoint", "checkpoint_hash_matches_summary", "export_routing_pass"])
    payload = {
        "rows": rows,
        "group_checkpoints_loaded_correctly": pass_all,
        "npz_metadata_correct": all(r["npz_metadata_correct"] for r in rows),
        "all_groups_alias_G0": all_alias_g0,
        "export_routing_pass": pass_all,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/export_routing_audit.json", payload)
    return payload
