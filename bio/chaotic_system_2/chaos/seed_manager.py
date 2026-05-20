from __future__ import annotations

import hashlib
from dataclasses import dataclass

from bio.chaotic_system_2.chaos.chaos_maps import get_chaos_map


@dataclass(frozen=True)
class ChaosSeed:
    map_name: str
    initial_state: float
    parameter: float
    burn_in: int
    stream_id: str
    token: str


def stable_digest(*parts: object) -> bytes:
    payload = "||".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(payload).digest()


def hash_to_uint64(*parts: object) -> int:
    digest = stable_digest(*parts)
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def hash_to_unit_interval(*parts: object, eps: float = 1e-6) -> float:
    value = hash_to_uint64(*parts)
    ratio = value / float(2**64 - 1)
    return min(max(ratio, eps), 1.0 - eps)


def hash_to_range(low: float, high: float, *parts: object, eps: float = 1e-6) -> float:
    ratio = hash_to_unit_interval(*parts, eps=eps)
    return float(low + (high - low) * ratio)


def build_chaos_seed(
    user_id: str,
    version_id: str,
    master_key: str,
    map_name: str,
    stream_id: str = "default",
    burn_in: int = 256,
) -> ChaosSeed:
    chaos_map = get_chaos_map(map_name)
    token = f"{user_id}::{version_id}::{master_key}::{stream_id}::{map_name}"
    initial_state = hash_to_unit_interval(token, "x0")
    parameter = hash_to_range(*chaos_map.param_range, token, "param")
    return ChaosSeed(
        map_name=chaos_map.name,
        initial_state=initial_state,
        parameter=parameter,
        burn_in=int(burn_in),
        stream_id=str(stream_id),
        token=token,
    )
