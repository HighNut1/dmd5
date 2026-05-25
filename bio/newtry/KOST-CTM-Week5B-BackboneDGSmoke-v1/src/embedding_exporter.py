"""Export DB1 diagnostic embeddings for each smoke group."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, sha256_file, write_csv
from .backbone_dg_model import build_model, torch
from .mixed_domain_dataset import load_smoke_data


def _export_group(group: str, z: np.ndarray, ckpt_path: str | None) -> np.ndarray:
    if group == "G0_no_train_replay" or torch is None or not ckpt_path:
        return z.astype(np.float32)
    model = build_model(group)
    full_path = ROOT / ckpt_path
    state = torch.load(full_path, map_location="cpu")
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval()
    with torch.no_grad():
        out = model(torch.from_numpy(z.astype(np.float32))).cpu().numpy().astype(np.float32)
    return out


def run(config: dict[str, Any], train_summary: dict[str, Any]) -> dict[str, Any]:
    data, _ = load_smoke_data(config)
    rows = []
    for row in train_summary["rows"]:
        group = row["group"]
        ckpt = row.get("checkpoint") if row.get("checkpoint", "").endswith(".pth") else None
        out = _export_group(group, data.db1_z, ckpt)
        out_path = ROOT / "embeddings" / f"{group}_db1_embeddings.npz"
        np.savez_compressed(
            out_path,
            prebinary_z=out,
            image_paths=data.db1_image_paths,
            finger_ids=data.db1_finger_ids,
            split=data.db1_splits,
            source="Week5B feature-level smoke",
            group=group,
            checkpoint=str(ckpt or "identity_replay"),
        )
        rows.append(
            {
                "group": group,
                "embedding_path": str(out_path.relative_to(ROOT)),
                "shape": f"{out.shape[0]}x{out.shape[1]}",
                "checkpoint": ckpt or "identity_replay",
                "checkpoint_hash": sha256_file(ROOT / ckpt) if ckpt else "",
                "DB1_final_exported_for_diagnostic_only": True,
                "DB2_exported": False,
            }
        )
    write_csv(ROOT / "results/embedding_export_summary.csv", rows, ["group", "embedding_path", "shape", "checkpoint", "checkpoint_hash", "DB1_final_exported_for_diagnostic_only", "DB2_exported"])
    return {"rows": rows}
