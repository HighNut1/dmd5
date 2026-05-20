from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass
class JointModelOutputs:
    feature: np.ndarray
    z_prebinary: np.ndarray
    soft_binary: np.ndarray
    hard_binary: np.ndarray
    reliability: np.ndarray
    identity_logits: np.ndarray | None = None

class JointBinaryModelWrapper:
    """Lightweight interface used by the v1 runner for aligned z_prebinary based probes."""
    def forward_from_embeddings(self, z_prebinary, reliability=None, beta=1.0):
        z = np.asarray(z_prebinary, dtype=np.float32)
        soft = np.tanh(float(beta) * z)
        hard = np.where(z >= 0.0, 1, -1).astype(np.int8)
        if reliability is None:
            reliability = np.full_like(z, 0.5, dtype=np.float32)
        return JointModelOutputs(feature=z, z_prebinary=z, soft_binary=soft, hard_binary=hard, reliability=np.asarray(reliability, dtype=np.float32))
