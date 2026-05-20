from __future__ import annotations

from typing import Any


def export_missing_embeddings_if_needed(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "attempted": False,
        "reason": "All required embeddings are expected to be read from existing npz files in this diagnostic. No training or checkpoint export was run.",
        "actually_trained": False,
    }
