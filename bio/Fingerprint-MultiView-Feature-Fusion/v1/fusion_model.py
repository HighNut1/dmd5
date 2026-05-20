from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from global_branch_wrapper import load_global_branch
from local_branch_wrapper import load_local_branch


class FusionHead(nn.Module):
    def __init__(self, dim: int = 1024, fusion_type: str = "gated"):
        super().__init__()
        self.dim = int(dim)
        self.fusion_type = str(fusion_type)
        if self.fusion_type == "concat":
            self.concat_mlp = nn.Sequential(
                nn.Linear(2 * dim, dim),
                nn.LayerNorm(dim),
                nn.ReLU(inplace=True),
                nn.Linear(dim, dim),
            )
        elif self.fusion_type == "gated":
            self.local_proj = nn.Linear(dim, dim)
            self.gate_mlp = nn.Sequential(
                nn.Linear(2 * dim, dim // 2),
                nn.ReLU(inplace=True),
                nn.Linear(dim // 2, dim),
            )
            self.refine = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim))
        elif self.fusion_type == "global":
            pass
        else:
            raise ValueError(f"unsupported fusion_type={fusion_type}")

    def forward(self, z_global: torch.Tensor, z_local: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.fusion_type == "global" or z_local is None:
            return z_global, None
        joint = torch.cat([z_global, z_local], dim=1)
        if self.fusion_type == "concat":
            return self.concat_mlp(joint), None
        local_proj = self.local_proj(z_local)
        gate = torch.sigmoid(self.gate_mlp(joint))
        fused = gate * z_global + (1.0 - gate) * local_proj
        fused = self.refine(fused) + fused
        return fused, gate


class MultiViewFusionModel(nn.Module):
    def __init__(
        self,
        global_branch: nn.Module,
        local_branch: nn.Module | None,
        *,
        fusion_type: str,
        hash_bit: int,
        num_classes: int,
    ):
        super().__init__()
        self.global_branch = global_branch
        self.local_branch = local_branch
        self.fusion_type = str(fusion_type)
        self.hash_bit = int(hash_bit)
        self.num_classes = int(num_classes)
        self.fusion_head = FusionHead(hash_bit, fusion_type=self.fusion_type)
        self.fusion_classifier = nn.Linear(hash_bit, num_classes)

    def forward(self, image: torch.Tensor, beta: float = 1.0) -> dict[str, torch.Tensor | None]:
        gout = self.global_branch(image, beta=beta)
        lout = self.local_branch(image, beta=beta) if self.local_branch is not None else None
        z_local = lout["z"] if lout is not None else None
        z_fused, gate = self.fusion_head(gout["z"], z_local)
        soft_fused = torch.tanh(float(beta) * z_fused)
        hard_fused = torch.where(z_fused >= 0.0, torch.ones_like(z_fused), -torch.ones_like(z_fused))
        fused_logits = self.fusion_classifier(soft_fused) if self.fusion_type != "global" else gout["logits"]
        return {
            "feature_global": gout["feature"],
            "z_global": gout["z"],
            "soft_global": gout["soft"],
            "hard_global": gout["hard"],
            "logits_global": gout["logits"],
            "feature_local": lout["feature"] if lout is not None else None,
            "z_local": lout["z"] if lout is not None else None,
            "soft_local": lout["soft"] if lout is not None else None,
            "hard_local": lout["hard"] if lout is not None else None,
            "logits_local": lout["logits"] if lout is not None else None,
            "feature_fused": z_fused,
            "z_fused": z_fused,
            "soft_fused": soft_fused,
            "hard_fused": hard_fused,
            "logits_fused": fused_logits,
            "fusion_gate": gate,
            "fusion_gate_mean": gate.mean() if gate is not None else None,
            "fusion_gate_std": gate.std(unbiased=False) if gate is not None else None,
        }


def load_fusion_model(
    aligned_checkpoint: str | Path,
    bio_root: str | Path,
    *,
    fusion_type: str,
    crop_ratio: float = 0.65,
    num_patches: int = 5,
) -> tuple[MultiViewFusionModel, dict]:
    global_branch, global_audit = load_global_branch(aligned_checkpoint, bio_root)
    local_branch = None
    local_audit = {"local_branch_available": False}
    if fusion_type != "global":
        local_branch, local_audit = load_local_branch(aligned_checkpoint, bio_root, crop_ratio=crop_ratio, num_patches=num_patches)
    model = MultiViewFusionModel(
        global_branch,
        local_branch,
        fusion_type=fusion_type,
        hash_bit=int(global_audit["hash_bit"]),
        num_classes=int(global_audit["num_classes"]),
    )
    audit = {
        "global_branch_available": True,
        "local_branch_available": fusion_type != "global",
        "fusion_head_available": True,
        "fusion_type": fusion_type,
        "hash_bit": int(global_audit["hash_bit"]),
        "num_classes": int(global_audit["num_classes"]),
        "feature_dim": int(global_audit["feature_dim"]),
        "global_branch": global_audit,
        "local_branch": local_audit,
        "fusion_head": "global_passthrough" if fusion_type == "global" else f"{fusion_type}_feature_level_head",
        "initialized_from_aligned_checkpoint": True,
        "not_initialized_from_old_experiment_checkpoint": True,
    }
    return model, audit

