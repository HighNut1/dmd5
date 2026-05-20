from __future__ import annotations
import numpy as np

def binary_quantization_loss(soft_binary):
    return float(np.mean((np.abs(np.asarray(soft_binary)) - 1.0) ** 2))

def bit_balance_loss(soft_binary):
    return float(np.mean(np.mean(np.asarray(soft_binary), axis=0) ** 2))
