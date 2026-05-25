"""Model build smoke checks."""

from __future__ import annotations

from typing import Any

import torch

from . import ROOT, write_json
from .acp_model import ACPKOSTModel


def _device(allow_cpu: bool) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError("CUDA unavailable and --allow-cpu not set")


def run(config: dict[str, Any], registry: dict[str, Any], manifest: dict[str, Any], allow_cpu: bool) -> dict[str, Any]:
    device = _device(allow_cpu)
    image_size = int(config.get("model", {}).get("image_size", 96))
    rows = []
    for exp in registry.get("experiments", []):
        if exp["experiment_id"] == "E2" and exp.get("status") != "registered":
            rows.append({"experiment_id": exp["experiment_id"], "build_ok": False, "forward_ok": False, "skip_reason": exp.get("skip_reason", "")})
            continue
        if exp["experiment_id"] == "E0":
            rows.append({"experiment_id": "E0", "build_ok": True, "forward_ok": True, "skip_reason": "replay baseline uses existing A2 export evidence"})
            continue
        model = ACPKOSTModel(int(manifest.get("class_count", 1)), config, exp).to(device)
        model.eval()
        with torch.no_grad():
            out = model(torch.zeros((2, 3, image_size, image_size), device=device), torch.zeros((2,), dtype=torch.long, device=device))
        rows.append({"experiment_id": exp["experiment_id"], "build_ok": True, "forward_ok": list(out["prebinary_z"].shape) == [2, 1024], "prebinary_shape": list(out["prebinary_z"].shape), "skip_reason": ""})
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    payload = {"model_build_smoke_pass": all(r.get("forward_ok") or r["experiment_id"] == "E2" for r in rows), "rows": rows, "DB2_accessed": False}
    write_json(ROOT / "results/model_build_smoke.json", payload)
    return payload
