from __future__ import annotations

import numpy as np


def soft_binary_tanh(embeddings: np.ndarray, beta: float) -> np.ndarray:
    return np.tanh(float(beta) * np.asarray(embeddings, dtype=np.float32)).astype(np.float32, copy=False)


def beta_tag(beta: float | None) -> str:
    if beta is None:
        return "none"
    return f"{float(beta):.3g}".replace(".", "p").replace("-", "m")


def beta_sweep_values(full: bool = True) -> list[float]:
    return [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0] if full else [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
