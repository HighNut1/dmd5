from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class CTMMask:
    mask_id: str
    selected_indices: np.ndarray
    full_weights: np.ndarray
    source: str

def normalize_weights(scores, selected_indices, dim=1024):
    weights = np.zeros(dim, dtype=np.float32)
    sel = np.asarray(selected_indices, dtype=np.int64)
    vals = np.asarray(scores, dtype=np.float64)[sel]
    vals = vals - np.nanmin(vals) + 1e-6
    weights[sel] = (vals / (np.nanmax(vals) + 1e-8)).astype(np.float32)
    return weights
