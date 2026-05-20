from __future__ import annotations

from typing import Literal, Optional

import math
import numpy as np


ChaosType = Literal["logistic"]
TauMode = Literal["global", "user", "user_version"]


# ============================================================
# 1. 基础工具
# ============================================================
def validate_unit_interval_seed(x0: float, eps: float = 1e-12) -> float:
    """
    保证 seed 落在 (0, 1) 开区间内。
    Logistic map 在 0 或 1 附近容易退化，因此这里做保护。
    """
    if not np.isfinite(x0):
        raise ValueError(f"x0 must be finite, got {x0}")

    x0 = float(x0)

    # 折回到 [0,1)
    x0 = x0 % 1.0

    # 避免落到 0 或 1
    if x0 <= eps:
        x0 = eps
    if x0 >= 1.0 - eps:
        x0 = 1.0 - eps

    return x0


def stable_string_to_unit_float(text: str, eps: float = 1e-12) -> float:
    """
    将任意字符串稳定映射到 (0,1) 中的浮点数。
    用于后续 user / user_version 模式下，把 user_id 等映射为 chaos seed。

    这里不依赖 Python 内置 hash()，因为 hash() 在不同进程中可能不稳定。
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text)}")

    # 一个简单稳定的 rolling hash
    h = 2166136261
    for ch in text:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF

    # 映射到 (0,1)
    x0 = (h + 0.5) / (2**32)
    return validate_unit_interval_seed(x0, eps=eps)


# ============================================================
# 2. Logistic map
# ============================================================
def generate_logistic_sequence(
    x0: float,
    r: float,
    length: int,
    discard: int = 500,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """
    生成 Logistic map 混沌序列。

    Logistic map:
        x_{t+1} = r * x_t * (1 - x_t)

    参数:
        x0      : 初始值，建议在 (0,1)
        r       : 控制参数，第一版推荐 3.99
        length  : 需要输出的序列长度
        discard : 丢弃前若干步瞬态
        dtype   : 输出数据类型

    返回:
        shape = [length] 的 numpy.ndarray，取值大致在 (0,1)
    """
    if length <= 0:
        raise ValueError(f"length must be > 0, got {length}")
    if discard < 0:
        raise ValueError(f"discard must be >= 0, got {discard}")
    if not np.isfinite(r):
        raise ValueError(f"r must be finite, got {r}")
    if not (0.0 < r <= 4.0):
        raise ValueError(f"r must be in (0, 4], got {r}")

    x = validate_unit_interval_seed(x0)
    total_steps = discard + length

    seq = np.empty(total_steps, dtype=np.float64)

    for i in range(total_steps):
        x = r * x * (1.0 - x)
        # 再做一次极值保护，避免极小概率数值退化
        x = validate_unit_interval_seed(x)
        seq[i] = x

    return seq[discard:].astype(dtype, copy=False)


# ============================================================
# 3. 序列 -> tau
# ============================================================
def sequence_to_tau(
    seq: np.ndarray,
    lambda_scale: float,
    center: float = 0.5,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """
    将 (0,1) 内的混沌序列映射为逐维阈值 tau。

    默认映射方式:
        tau_i = lambda_scale * (seq_i - center)

    若 center=0.5，则：
        seq_i ∈ (0,1)  ->  tau_i ∈ (-lambda/2, lambda/2)

    参数:
        seq          : shape [D]
        lambda_scale : 阈值扰动幅度
        center       : 中心值，默认 0.5
        dtype        : 输出类型
    """
    seq = np.asarray(seq, dtype=np.float64)

    if seq.ndim != 1:
        raise ValueError(f"seq must be 1-D, got shape {seq.shape}")
    if not np.all(np.isfinite(seq)):
        raise ValueError("seq contains non-finite values")
    if lambda_scale < 0:
        raise ValueError(f"lambda_scale must be >= 0, got {lambda_scale}")

    tau = float(lambda_scale) * (seq - float(center))
    return tau.astype(dtype, copy=False)


# ============================================================
# 4. 构造 tau 向量
# ============================================================
def build_tau_vector(
    length: int,
    mode: TauMode,
    chaos_type: ChaosType,
    lambda_scale: float,
    *,
    global_seed: Optional[float] = None,
    user_id: Optional[str] = None,
    version_id: Optional[str] = None,
    chaos_r: float = 3.99,
    discard: int = 500,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """
    构造长度为 `length` 的 tau 向量。

    支持模式:
        global:
            所有样本共用一个 seed
        user:
            每个 user_id 对应一个 seed
        user_version:
            每个 (user_id, version_id) 对应一个 seed

    第一版建议先用:
        mode="global"
    """
    if length <= 0:
        raise ValueError(f"length must be > 0, got {length}")

    # ---------- 1) 决定 seed ----------
    if mode == "global":
        if global_seed is None:
            raise ValueError("global_seed is required when mode='global'")
        x0 = validate_unit_interval_seed(float(global_seed))

    elif mode == "user":
        if user_id is None:
            raise ValueError("user_id is required when mode='user'")
        x0 = stable_string_to_unit_float(str(user_id))

    elif mode == "user_version":
        if user_id is None:
            raise ValueError("user_id is required when mode='user_version'")
        if version_id is None:
            raise ValueError("version_id is required when mode='user_version'")
        key = f"{user_id}::{version_id}"
        x0 = stable_string_to_unit_float(key)

    else:
        raise ValueError(f"Unsupported mode: {mode}")

    # ---------- 2) 生成 chaos sequence ----------
    if chaos_type == "logistic":
        seq = generate_logistic_sequence(
            x0=x0,
            r=chaos_r,
            length=length,
            discard=discard,
            dtype=dtype,
        )
    else:
        raise ValueError(f"Unsupported chaos_type: {chaos_type}")

    # ---------- 3) 映射到 tau ----------
    tau = sequence_to_tau(
        seq=seq,
        lambda_scale=lambda_scale,
        center=0.5,
        dtype=dtype,
    )
    return tau


# ============================================================
# 5. 统计信息（调试 / 日志用）
# ============================================================
def summarize_array(arr: np.ndarray) -> dict:
    """
    返回数组统计信息，方便训练/测试时打印 tau 或 chaos sequence 的分布。
    """
    arr = np.asarray(arr)

    if arr.size == 0:
        return {
            "num": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "median": 0.0,
        }

    return {
        "num": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
    }


# ============================================================
# 6. 自测
# ============================================================
if __name__ == "__main__":
    print("=== chaos_utils.py self-check ===")

    tau_global = build_tau_vector(
        length=8,
        mode="global",
        chaos_type="logistic",
        lambda_scale=0.05,
        global_seed=0.31415926,
        chaos_r=3.99,
        discard=100,
    )
    print("global tau:", tau_global)
    print("global tau summary:", summarize_array(tau_global))

    tau_user = build_tau_vector(
        length=8,
        mode="user",
        chaos_type="logistic",
        lambda_scale=0.05,
        user_id="001",
        chaos_r=3.99,
        discard=100,
    )
    print("user tau:", tau_user)
    print("user tau summary:", summarize_array(tau_user))

    tau_user_v = build_tau_vector(
        length=8,
        mode="user_version",
        chaos_type="logistic",
        lambda_scale=0.05,
        user_id="001",
        version_id="v2",
        chaos_r=3.99,
        discard=100,
    )
    print("user_version tau:", tau_user_v)
    print("user_version tau summary:", summarize_array(tau_user_v))