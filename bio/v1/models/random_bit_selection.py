import json
import hashlib
from pathlib import Path
from typing import Dict, Iterable, Sequence, Union, Any

import numpy as np

try:
    import torch
except ImportError:
    torch = None


ArrayLike = Union[np.ndarray, Sequence[int], Sequence[float]]
UserKeyDict = Dict[str, np.ndarray]


def _to_user_str(user_id: Any) -> str:
    """
    将用户 ID 统一转成字符串，方便做字典键。
    """
    if isinstance(user_id, np.generic):
        user_id = user_id.item()
    return str(user_id)


def _make_user_seed(user_id: Any, master_seed: int = 42) -> int:
    """
    为每个 user_id 生成稳定、可复现的独立随机种子。
    这样同一个 user_id 在不同时间生成的 key 一致，
    且不依赖 user_id 的遍历顺序。
    """
    user_str = _to_user_str(user_id)
    payload = f"{master_seed}:{user_str}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _to_numpy_codes(codes: Any) -> np.ndarray:
    """
    将输入统一转成 numpy 数组，支持：
    - np.ndarray
    - list / tuple
    - torch.Tensor

    返回形状统一为 [N, J]。
    """
    if torch is not None and isinstance(codes, torch.Tensor):
        codes = codes.detach().cpu().numpy()

    codes = np.asarray(codes)

    if codes.ndim == 1:
        codes = codes[None, :]  # [J] -> [1, J]

    if codes.ndim != 2:
        raise ValueError(f"`codes` 必须是 1D 或 2D，当前 shape={codes.shape}")

    return codes


def _validate_binary_codes(codes: np.ndarray) -> None:
    """
    检查二值码是否属于 {-1, 1} 或 {0, 1}。
    """
    unique_vals = np.unique(codes)
    allowed_sets = [
        {-1, 1},
        {0, 1},
        {-1},
        {1},
        {0},
    ]
    if set(unique_vals.tolist()) not in allowed_sets:
        raise ValueError(
            f"检测到非法二值码取值: {unique_vals.tolist()}，"
            f"仅支持 {{-1, 1}} 或 {{0, 1}}"
        )


def validate_key(key: ArrayLike, total_bits: int) -> np.ndarray:
    """
    校验 key 的合法性，并返回 int64 的 numpy 数组。
    """
    key = np.asarray(key, dtype=np.int64)

    if key.ndim != 1:
        raise ValueError(f"`key` 必须是一维索引数组，当前 shape={key.shape}")

    if len(key) == 0:
        raise ValueError("`key` 不能为空")

    if np.any(key < 0) or np.any(key >= total_bits):
        raise ValueError(
            f"`key` 中存在越界索引，合法范围应为 [0, {total_bits - 1}]"
        )

    if len(np.unique(key)) != len(key):
        raise ValueError("`key` 中存在重复索引，随机选位必须无放回")

    return key


def generate_user_key(
    user_id: Any,
    total_bits: int = 1024,
    select_bits: int = 768,
    master_seed: int = 42,
    sort_indices: bool = True,
) -> np.ndarray:
    """
    为单个用户生成一个固定的随机选位 key。

    参数：
    - user_id: 用户 ID，可为 int / str / numpy scalar
    - total_bits: 原始二值码长度，例如 1024
    - select_bits: 选取的 bit 数，例如 768
    - master_seed: 全局随机种子
    - sort_indices: 是否将索引升序排列，建议 True，便于可读和调试

    返回：
    - shape = [select_bits] 的 numpy int64 索引数组
    """
    if total_bits <= 0:
        raise ValueError("`total_bits` 必须 > 0")
    if select_bits <= 0:
        raise ValueError("`select_bits` 必须 > 0")
    if select_bits > total_bits:
        raise ValueError("`select_bits` 不能大于 `total_bits`")

    user_seed = _make_user_seed(user_id=user_id, master_seed=master_seed)
    rng = np.random.default_rng(user_seed)

    key = rng.choice(total_bits, size=select_bits, replace=False)

    if sort_indices:
        key = np.sort(key)

    return key.astype(np.int64)


def generate_user_keys(
    user_ids: Iterable[Any],
    total_bits: int = 1024,
    select_bits: int = 768,
    master_seed: int = 42,
    sort_indices: bool = True,
) -> UserKeyDict:
    """
    为一组用户批量生成 user-specific keys。

    返回：
    {
        "0": np.ndarray([...]),
        "1": np.ndarray([...]),
        ...
    }
    """
    keys: UserKeyDict = {}
    unique_user_ids = sorted({_to_user_str(uid) for uid in user_ids})

    for uid in unique_user_ids:
        keys[uid] = generate_user_key(
            user_id=uid,
            total_bits=total_bits,
            select_bits=select_bits,
            master_seed=master_seed,
            sort_indices=sort_indices,
        )

    return keys


def save_user_keys(user_keys: UserKeyDict, save_path: Union[str, Path]) -> None:
    """
    将 user keys 保存为 JSON。
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    serializable = {str(uid): key.tolist() for uid, key in user_keys.items()}

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)


def load_user_keys(load_path: Union[str, Path]) -> UserKeyDict:
    """
    从 JSON 加载 user keys。
    """
    load_path = Path(load_path)
    with open(load_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    user_keys: UserKeyDict = {
        str(uid): np.asarray(indices, dtype=np.int64)
        for uid, indices in raw.items()
    }
    return user_keys


def apply_key_to_code(code: ArrayLike, key: ArrayLike) -> np.ndarray:
    """
    对单条二值码应用随机选位。

    参数：
    - code: shape [J]
    - key : shape [G]

    返回：
    - cancelable template, shape [G]
    """
    code = np.asarray(code)

    if code.ndim != 1:
        raise ValueError(f"`code` 必须是一维数组，当前 shape={code.shape}")

    _validate_binary_codes(code)

    key = validate_key(key, total_bits=code.shape[0])

    return code[key].astype(code.dtype, copy=False)


def apply_shared_key_to_codes(codes: Any, key: ArrayLike) -> np.ndarray:
    """
    对一批二值码应用同一个 key。

    参数：
    - codes: shape [N, J] 或 [J]
    - key  : shape [G]

    返回：
    - shape [N, G]
    """
    codes = _to_numpy_codes(codes)
    _validate_binary_codes(codes)

    key = validate_key(key, total_bits=codes.shape[1])

    return codes[:, key].astype(codes.dtype, copy=False)


def apply_user_keys_to_codes(
    codes: Any,
    labels: Sequence[Any],
    user_keys: UserKeyDict,
) -> np.ndarray:
    """
    对一批二值码按“样本所属用户”应用对应的 user-specific key。

    参数：
    - codes: shape [N, J]
    - labels: 长度 N，对应每个样本的用户标签
    - user_keys: 由 generate_user_keys() 生成的字典

    返回：
    - shape [N, G] 的 cancelable templates
    """
    codes = _to_numpy_codes(codes)
    _validate_binary_codes(codes)

    labels = np.asarray(labels)
    if len(labels) != codes.shape[0]:
        raise ValueError(
            f"`labels` 长度必须等于样本数，当前 len(labels)={len(labels)}, N={codes.shape[0]}"
        )

    selected_codes = []

    for i in range(codes.shape[0]):
        uid = _to_user_str(labels[i])
        if uid not in user_keys:
            raise KeyError(f"user_keys 中缺少用户 {uid} 的 key")

        key = validate_key(user_keys[uid], total_bits=codes.shape[1])
        selected_codes.append(codes[i, key])

    return np.asarray(selected_codes, dtype=codes.dtype)


def build_random_sample_keys(
    num_samples: int,
    total_bits: int = 1024,
    select_bits: int = 768,
    master_seed: int = 42,
    sort_indices: bool = True,
) -> np.ndarray:
    """
    为每个样本单独生成一个随机 key。
    这个函数适合后面做 unknown-key 场景时使用。

    返回：
    - shape [N, G]
    """
    if num_samples <= 0:
        raise ValueError("`num_samples` 必须 > 0")

    all_keys = []
    for sample_idx in range(num_samples):
        sample_seed = _make_user_seed(
            user_id=f"sample_{sample_idx}",
            master_seed=master_seed
        )
        rng = np.random.default_rng(sample_seed)
        key = rng.choice(total_bits, size=select_bits, replace=False)
        if sort_indices:
            key = np.sort(key)
        all_keys.append(key.astype(np.int64))

    return np.asarray(all_keys, dtype=np.int64)


def apply_per_sample_keys_to_codes(codes: Any, keys: np.ndarray) -> np.ndarray:
    """
    对一批二值码应用“一样本一把 key”。

    参数：
    - codes: shape [N, J]
    - keys : shape [N, G]

    返回：
    - shape [N, G]
    """
    codes = _to_numpy_codes(codes)
    _validate_binary_codes(codes)

    keys = np.asarray(keys, dtype=np.int64)

    if keys.ndim != 2:
        raise ValueError(f"`keys` 必须是二维数组，当前 shape={keys.shape}")

    if keys.shape[0] != codes.shape[0]:
        raise ValueError(
            f"`keys` 的样本数必须等于 `codes` 的样本数，"
            f"当前 keys.shape[0]={keys.shape[0]}, codes.shape[0]={codes.shape[0]}"
        )

    results = []
    total_bits = codes.shape[1]

    for i in range(codes.shape[0]):
        key = validate_key(keys[i], total_bits=total_bits)
        results.append(codes[i, key])

    return np.asarray(results, dtype=codes.dtype)


if __name__ == "__main__":
    print("🚀 random_bit_selection.py 自检开始...")

    # 伪造 3 个用户，每人 2 条 8-bit 二值码
    dummy_codes = np.array([
        [ 1, -1,  1, -1,  1, -1,  1, -1],
        [ 1, -1, -1, -1,  1, -1,  1,  1],
        [-1,  1, -1,  1, -1,  1, -1,  1],
        [-1,  1,  1,  1, -1,  1, -1, -1],
        [ 1,  1, -1, -1,  1,  1, -1, -1],
        [ 1,  1,  1, -1,  1, -1, -1, -1],
    ], dtype=np.int8)

    dummy_labels = np.array([0, 0, 1, 1, 2, 2])

    user_keys = generate_user_keys(
        user_ids=dummy_labels,
        total_bits=8,
        select_bits=4,
        master_seed=42,
        sort_indices=True,
    )

    print("✅ 生成 user-specific keys:")
    for uid, key in user_keys.items():
        print(f"  user {uid}: {key.tolist()}")

    selected = apply_user_keys_to_codes(
        codes=dummy_codes,
        labels=dummy_labels,
        user_keys=user_keys
    )

    print("\n✅ 应用 user keys 后的 cancelable templates:")
    print(selected)

    save_path = Path("./debug_user_keys.json")
    save_user_keys(user_keys, save_path)
    loaded = load_user_keys(save_path)

    print("\n✅ JSON 保存/加载测试通过:")
    for uid, key in loaded.items():
        print(f"  user {uid}: {key.tolist()}")

    print("\n🎉 自检完成。")
