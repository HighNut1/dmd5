from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent
DATASET_DIR = BIO_ROOT / "dataProject"
EA_CTM_DIR = BIO_ROOT / "models" / "EA_CTM"

if str(DATASET_DIR) not in sys.path:
    sys.path.append(str(DATASET_DIR))
if str(EA_CTM_DIR) not in sys.path:
    sys.path.append(str(EA_CTM_DIR))

from dataset import get_dataloaders
from ctm_matcher import compute_roc_eer_threshold


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(obj: dict[str, Any], save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)


def strip_module_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            cleaned[key[len("module."):]] = value
        else:
            cleaned[key] = value
    return cleaned


def infer_classifier_shape_from_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> tuple[int, int]:
    classifier_weight = state_dict.get("classifier.weight")
    if classifier_weight is None:
        raise KeyError("checkpoint is missing classifier.weight")
    num_classes = int(classifier_weight.shape[0])
    hash_bit = int(classifier_weight.shape[1])
    return num_classes, hash_bit


def _load_resnet_factory(name: str):
    factories = {
        "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
        "resnet34": (models.resnet34, models.ResNet34_Weights.DEFAULT),
        "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
    }
    if name not in factories:
        raise ValueError(f"unsupported backbone: {name}")
    return factories[name]


def build_resnet_backbone(
    name: str,
    pretrained: bool = True,
) -> tuple[nn.Module, int]:
    factory, default_weights = _load_resnet_factory(name)
    weights = default_weights if pretrained else None

    try:
        model = factory(weights=weights)
    except Exception as exc:
        if not pretrained:
            raise
        print(
            f"[warn] failed to load pretrained weights for {name}: {exc}. "
            "Falling back to random initialization."
        )
        model = factory(weights=None)

    backbone = nn.Sequential(*list(model.children())[:-1])
    in_features = int(model.fc.in_features)
    return backbone, in_features


def flatten_backbone_output(features: torch.Tensor) -> torch.Tensor:
    return features.view(features.size(0), -1)


def branch_diversity_penalty(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    dim = min(a.shape[1], b.shape[1])
    a_view = a[:, :dim]
    b_view = b[:, :dim]

    a_centered = a_view - a_view.mean(dim=0, keepdim=True)
    b_centered = b_view - b_view.mean(dim=0, keepdim=True)

    a_norm = F.normalize(a_centered, dim=1)
    b_norm = F.normalize(b_centered, dim=1)

    cosine = torch.sum(a_norm * b_norm, dim=1)
    return torch.mean(cosine.pow(2))

