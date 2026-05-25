"""Deterministic local alignment/ROI/mask/quality extraction."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def extract_alignment(x: torch.Tensor) -> dict[str, torch.Tensor]:
    gray = x.mean(dim=1, keepdim=True)
    mask = (gray > gray.mean(dim=(2, 3), keepdim=True)).float()
    quality = gray.std(dim=(2, 3), keepdim=True).flatten(1)
    dx = F.pad(gray[:, :, :, 1:] - gray[:, :, :, :-1], (0, 1, 0, 0))
    dy = F.pad(gray[:, :, 1:, :] - gray[:, :, :-1, :], (0, 0, 0, 1))
    pose = torch.atan2(dy.mean(dim=(2, 3)), dx.mean(dim=(2, 3)) + 1e-6)
    masked = x * (0.5 + 0.5 * mask)
    return {"roi": masked, "mask": mask, "pose": pose, "quality": quality}


def audit_record(enabled: bool) -> dict[str, Any]:
    return {
        "alignment_enabled": enabled,
        "extracts": ["roi", "pose", "mask", "quality"],
        "method": "deterministic local tensor heuristics",
        "external_asset_used": False,
        "DB2_accessed": False,
    }
