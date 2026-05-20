from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from global_branch_wrapper import BranchEncoder, load_base_model
from multiview_patch_generator import MultiViewPatchGenerator


class LocalPatchBranch(nn.Module):
    def __init__(self, encoder: BranchEncoder, patch_generator: MultiViewPatchGenerator):
        super().__init__()
        self.encoder = encoder
        self.patch_generator = patch_generator

    def forward(self, image: torch.Tensor, beta: float = 1.0) -> dict[str, torch.Tensor]:
        patches = self.patch_generator(image)
        b, v, c, h, w = patches.shape
        flat = patches.view(b * v, c, h, w)
        patch_out = self.encoder(flat, beta=beta)
        feature_patch = patch_out["feature"].view(b, v, -1)
        z_patch = patch_out["z"].view(b, v, -1)
        feature = feature_patch.mean(dim=1)
        z = z_patch.mean(dim=1)
        soft = torch.tanh(float(beta) * z)
        hard = torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z))
        logits = self.encoder.base_model.classifier(soft) if hasattr(self.encoder.base_model, "classifier") else None
        return {
            "feature": feature,
            "z": z,
            "soft": soft,
            "hard": hard,
            "logits": logits,
            "z_patch": z_patch,
            "feature_patch": feature_patch,
        }


def load_local_branch(
    aligned_checkpoint: str | Path,
    bio_root: str | Path,
    *,
    crop_ratio: float = 0.65,
    num_patches: int = 5,
) -> tuple[LocalPatchBranch, dict]:
    base, audit = load_base_model(aligned_checkpoint, bio_root)
    patch_generator = MultiViewPatchGenerator(crop_ratio=crop_ratio, num_patches=num_patches)
    audit = dict(audit)
    audit.update(
        {
            "branch": "local",
            "shared_parameters_with_global": False,
            "local_branch_initialization": "copied_from_aligned_checkpoint_independent_parameters",
            "num_local_patches": int(num_patches),
            "crop_ratio": float(crop_ratio),
        }
    )
    return LocalPatchBranch(BranchEncoder(base), patch_generator), audit

