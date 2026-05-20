from __future__ import annotations
import numpy as np

def hard_sign(z):
    return (np.asarray(z) >= 0.0).astype(np.uint8)
