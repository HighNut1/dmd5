from __future__ import annotations
import numpy as np

def hard_tail_gap(genuine_distances, impostor_distances, topk_genuine=16, topk_impostor=32):
    g = np.sort(np.asarray(genuine_distances, dtype=np.float64))[-max(1, min(topk_genuine, len(genuine_distances))):]
    i = np.sort(np.asarray(impostor_distances, dtype=np.float64))[:max(1, min(topk_impostor, len(impostor_distances)))]
    return float(np.mean(i) - np.mean(g)) if g.size and i.size else float("nan")
