from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


def hash_to_key_vector(token: str, key_dim: int) -> np.ndarray:
    key_dim = int(key_dim)
    if key_dim <= 0:
        raise ValueError("key_dim must be positive")

    buffer = bytearray()
    counter = 0
    while len(buffer) * 8 < key_dim:
        payload = f"{token}::{counter}".encode("utf-8")
        buffer.extend(hashlib.sha256(payload).digest())
        counter += 1

    bits = np.unpackbits(np.frombuffer(bytes(buffer), dtype=np.uint8))[:key_dim]
    return bits.astype(np.float32, copy=False)


def make_key_vector(user_id: str, version_id: str, master_key: str, key_dim: int) -> np.ndarray:
    token = f"{user_id}::{version_id}::{master_key}"
    return hash_to_key_vector(token, key_dim)


def flip_key_bits(key_vec: np.ndarray, num_flips: int = 1, salt: str = "") -> np.ndarray:
    key_vec = np.asarray(key_vec, dtype=np.float32)
    key_dim = int(key_vec.shape[0])
    num_flips = max(0, min(int(num_flips), key_dim))
    if num_flips == 0:
        return key_vec.copy()

    seed = hashlib.sha256(str(salt).encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(seed[:8], byteorder="big", signed=False))
    positions = rng.sample(range(key_dim), num_flips)
    flipped = key_vec.copy()
    flipped[positions] = 1.0 - flipped[positions]
    return flipped


@dataclass(frozen=True)
class HashKeyGenerator:
    key_dim: int = 128
    master_key: str = "chaotic_system_cui_3_v1_kc_nct_v1"

    def key(self, user_id: str, version_id: str) -> np.ndarray:
        return make_key_vector(user_id, version_id, self.master_key, self.key_dim)

    def nearby_key(self, user_id: str, version_id: str, num_flips: int = 1, salt: str = "") -> np.ndarray:
        base = self.key(user_id, version_id)
        return flip_key_bits(base, num_flips=num_flips, salt=salt or f"{user_id}::{version_id}")

    def batch(
        self,
        user_ids: list[str] | tuple[str, ...],
        version_id: str,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        vectors = np.stack([self.key(str(user_id), version_id) for user_id in user_ids]).astype(np.float32)
        tensor = torch.from_numpy(vectors)
        if device is not None:
            tensor = tensor.to(device)
        return tensor

    def batch_nearby(
        self,
        user_ids: list[str] | tuple[str, ...],
        version_id: str,
        num_flips: int = 1,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        vectors = np.stack(
            [
                self.nearby_key(str(user_id), version_id, num_flips=num_flips, salt=f"{user_id}::{index}")
                for index, user_id in enumerate(user_ids)
            ]
        ).astype(np.float32)
        tensor = torch.from_numpy(vectors)
        if device is not None:
            tensor = tensor.to(device)
        return tensor


class KeyEncoder(nn.Module):
    """Learned key embedding network used by the neural chaotic block."""

    def __init__(self, key_dim: int = 128, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(key_dim), int(hidden_dim)),
            nn.GELU(),
            nn.LayerNorm(int(hidden_dim)),
            nn.Linear(int(hidden_dim), int(hidden_dim)),
            nn.GELU(),
        )

    def forward(self, key_vec: torch.Tensor) -> torch.Tensor:
        return self.net(key_vec.float())

