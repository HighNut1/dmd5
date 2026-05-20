from __future__ import annotations

from typing import Any


def set_hash_head_trainable(model, trainable: bool) -> dict[str, Any]:
    """Toggle only the original hash-head projection, never the backbone."""
    total = 0
    changed = 0
    if hasattr(model, "original_hash_head"):
        for parameter in model.original_hash_head.parameters():
            total += int(parameter.numel())
            parameter.requires_grad_(bool(trainable))
            if trainable:
                changed += int(parameter.numel())
    return {
        "hash_head_trainable": bool(trainable),
        "hash_head_total_params": int(total),
        "hash_head_trainable_params": int(changed),
        "backbone_trainable": False,
    }
