from __future__ import annotations
import numpy as np

def geometry_preserve_penalty(old_distances, new_distances, eps=0.005):
    return float(np.mean(np.maximum(0.0, np.asarray(old_distances) - np.asarray(new_distances) - float(eps))))
