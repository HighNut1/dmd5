# /root/autodl-tmp/cui/bio/models/SSTM/sstm_codec_utils.py

import math
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np

import sstm_config as cfg


# ============================================================
# 1. 基础校验与规范化
# ============================================================
def to_numpy_1d(array_like, dtype=None, name: str = "array") -> np.ndarray:
    """
    将输入转成一维 numpy 数组。
    """
    arr = np.asarray(array_like, dtype=dtype)
    if arr.ndim != 1:
        raise ValueError(f"{name} 必须是一维数组，当前 shape={arr.shape}")
    return arr


def validate_binary_array(bits: np.ndarray, name: str = "bits") -> np.ndarray:
    """
    检查输入是否是合法二值数组：
    - {-1, 1}
    - {0, 1}
    """
    bits = to_numpy_1d(bits, name=name)
    unique_vals = set(np.unique(bits).tolist())

    allowed_sets = [
        {-1, 1},
        {0, 1},
        {-1},
        {1},
        {0},
    ]
    if unique_vals not in allowed_sets:
        raise ValueError(
            f"{name} 取值非法，当前 unique={sorted(unique_vals)}，"
            f"仅支持 {{-1,1}} 或 {{0,1}}"
        )
    return bits


def normalize_to_zero_one_bits(bits: np.ndarray, name: str = "bits") -> np.ndarray:
    """
    将 {-1,1} 或 {0,1} 统一转成 {0,1}。
    返回 int32 一维数组。
    """
    bits = validate_binary_array(bits, name=name)

    unique_vals = set(np.unique(bits).tolist())
    if unique_vals.issubset({-1, 1}):
        # -1 -> 0, 1 -> 1
        return ((bits + 1) // 2).astype(np.int32)

    return bits.astype(np.int32)


def normalize_to_minus_one_plus_one_bits(bits: np.ndarray, name: str = "bits") -> np.ndarray:
    """
    将 {0,1} 或 {-1,1} 统一转成 {-1,1}。
    返回 int32 一维数组。
    """
    bits = validate_binary_array(bits, name=name)

    unique_vals = set(np.unique(bits).tolist())
    if unique_vals.issubset({0, 1}):
        return (bits * 2 - 1).astype(np.int32)

    return bits.astype(np.int32)


def validate_bit_length(bits: np.ndarray, expected_len: Optional[int] = None, name: str = "bits") -> np.ndarray:
    """
    校验 bit 长度。
    """
    bits = to_numpy_1d(bits, name=name)
    if expected_len is not None and len(bits) != int(expected_len):
        raise ValueError(
            f"{name} 长度不符合要求，期望 {expected_len}，实际 {len(bits)}"
        )
    return bits


# ============================================================
# 2. bit <-> symbol 转换
# ============================================================
def bits_to_symbols(bits: np.ndarray, m: int = cfg.RS_M) -> np.ndarray:
    """
    将 0/1 bit 串按 m 位分组，转换为 GF(2^m) 的整数 symbol 序列。

    例如：
        bits = [1,0,1,0,1,0,1,0], m=8
        -> symbol = [170]

    返回：
        shape [N]，dtype=int32
    """
    if m <= 0:
        raise ValueError(f"m 必须 > 0，当前 m={m}")

    bits = normalize_to_zero_one_bits(bits, name="bits")

    if len(bits) % m != 0:
        raise ValueError(
            f"bits 长度必须能被 m 整除，当前 len(bits)={len(bits)}, m={m}"
        )

    grouped = bits.reshape(-1, m)
    weights = (2 ** np.arange(m - 1, -1, -1)).astype(np.int32)
    symbols = np.sum(grouped * weights, axis=1).astype(np.int32)
    return symbols


def symbols_to_bits(symbols: np.ndarray, m: int = cfg.RS_M) -> np.ndarray:
    """
    将整数 symbol 序列还原成 0/1 bit 串。

    返回：
        shape [N*m]，dtype=int32
    """
    if m <= 0:
        raise ValueError(f"m 必须 > 0，当前 m={m}")

    symbols = to_numpy_1d(symbols, dtype=np.int32, name="symbols")

    max_symbol = 2 ** m - 1
    if np.any(symbols < 0) or np.any(symbols > max_symbol):
        raise ValueError(
            f"symbols 超出 GF(2^{m}) 合法范围 [0, {max_symbol}]"
        )

    bits = []
    for s in symbols.tolist():
        bit_str = format(int(s), f"0{m}b")
        bits.extend(int(ch) for ch in bit_str)

    return np.asarray(bits, dtype=np.int32)


# ============================================================
# 3. shortened RS 参数辅助
# ============================================================
def get_shortened_rs_n(select_bits: int, m: int = cfg.RS_M) -> int:
    """
    根据 G 推导 shortened RS 的 N（symbol 数）。
    默认优先使用 config 里的 RS_N_BY_G。
    """
    if hasattr(cfg, "RS_N_BY_G") and select_bits in cfg.RS_N_BY_G:
        return int(cfg.RS_N_BY_G[select_bits])

    if select_bits % m != 0:
        raise ValueError(
            f"select_bits 必须能被 m 整除，当前 G={select_bits}, m={m}"
        )

    return int(select_bits // m)


def get_shortened_rs_params(select_bits: int, k_symbols: int, m: int = cfg.RS_M) -> Dict[str, Any]:
    """
    生成当前 shortened RS 配置参数。

    返回字段：
        - g_bits
        - m_bits
        - n_symbols
        - k_symbols
        - security_bits = m * K
        - t_correctable = floor((N-K)/2)
        - n_prime
    """
    n_symbols = get_shortened_rs_n(select_bits, m=m)
    k_symbols = int(k_symbols)

    if k_symbols <= 0:
        raise ValueError(f"k_symbols 必须 > 0，当前 {k_symbols}")
    if k_symbols > n_symbols:
        raise ValueError(
            f"k_symbols 不能大于 n_symbols，当前 K={k_symbols}, N={n_symbols}"
        )

    t_correctable = (n_symbols - k_symbols) // 2
    security_bits = int(m * k_symbols)

    return {
        "g_bits": int(select_bits),
        "m_bits": int(m),
        "n_symbols": int(n_symbols),
        "k_symbols": int(k_symbols),
        "security_bits": int(security_bits),
        "t_correctable": int(t_correctable),
        "n_prime": int(cfg.RS_N_PRIME),
    }


# ============================================================
# 4. CTM template -> SSTM 输入辅助
# ============================================================
def ctm_template_to_zero_one_bits(
    ctm_template: np.ndarray,
    expected_len: Optional[int] = None
) -> np.ndarray:
    """
    将 CTM 模板统一转成 0/1 bit 串。
    """
    ctm_template = validate_bit_length(
        validate_binary_array(ctm_template, name="ctm_template"),
        expected_len=expected_len,
        name="ctm_template"
    )
    return normalize_to_zero_one_bits(ctm_template, name="ctm_template")


def ctm_template_to_symbols(
    ctm_template: np.ndarray,
    select_bits: Optional[int] = None,
    m: int = cfg.RS_M
) -> np.ndarray:
    """
    CTM 模板 -> 0/1 bits -> symbols
    """
    zero_one_bits = ctm_template_to_zero_one_bits(
        ctm_template,
        expected_len=select_bits
    )
    return bits_to_symbols(zero_one_bits, m=m)


def symbols_to_secure_sketch_bits(
    decoded_symbols: np.ndarray,
    k_symbols: Optional[int] = None,
    m: int = cfg.RS_M
) -> np.ndarray:
    """
    将解码后的 symbol 序列转回 secure sketch 的 0/1 bit 串。

    如果指定 k_symbols，则要求输出 symbol 数等于 K。
    """
    decoded_symbols = to_numpy_1d(decoded_symbols, dtype=np.int32, name="decoded_symbols")

    if k_symbols is not None and len(decoded_symbols) != int(k_symbols):
        raise ValueError(
            f"decoded_symbols 长度与 k_symbols 不符，"
            f"len(decoded_symbols)={len(decoded_symbols)}, K={k_symbols}"
        )

    return symbols_to_bits(decoded_symbols, m=m)


# ============================================================
# 5. bytes / hash 辅助
# ============================================================
def zero_one_bits_to_bytes(bits: np.ndarray) -> bytes:
    """
    将 0/1 bit 串打包为 bytes。
    bit 数必须是 8 的倍数。
    """
    bits = normalize_to_zero_one_bits(bits, name="bits")

    if len(bits) % 8 != 0:
        raise ValueError(f"bit 长度必须是 8 的倍数，当前 len(bits)={len(bits)}")

    symbols = bits_to_symbols(bits, m=8)
    return bytes(int(x) for x in symbols.tolist())


def bytes_to_zero_one_bits(byte_data: bytes) -> np.ndarray:
    """
    将 bytes 解包为 0/1 bit 串。
    """
    if not isinstance(byte_data, (bytes, bytearray)):
        raise TypeError("byte_data 必须是 bytes 或 bytearray")

    symbols = np.frombuffer(bytes(byte_data), dtype=np.uint8).astype(np.int32)
    return symbols_to_bits(symbols, m=8)


# ============================================================
# 6. 调试 / 展示辅助
# ============================================================
def describe_rs_setup(select_bits: int, k_symbols: int, m: int = cfg.RS_M) -> str:
    """
    输出一段便于日志打印的 RS 配置描述。
    """
    params = get_shortened_rs_params(select_bits=select_bits, k_symbols=k_symbols, m=m)
    return (
        f"G={params['g_bits']} bits | "
        f"m={params['m_bits']} | "
        f"N={params['n_symbols']} symbols | "
        f"K={params['k_symbols']} symbols | "
        f"security_bits={params['security_bits']} | "
        f"t={params['t_correctable']}"
    )


# ============================================================
# 7. 自检
# ============================================================
if __name__ == "__main__":
    print("🚀 sstm_codec_utils.py 自检开始...")

    # ---------- bit 规范化 ----------
    bits_pm = np.array([1, -1, 1, -1, -1, 1, 1, -1], dtype=np.int32)
    bits_01 = normalize_to_zero_one_bits(bits_pm)
    print(f"✅ {-1,1} -> {0,1}: {bits_01.tolist()}")

    bits_back = normalize_to_minus_one_plus_one_bits(bits_01)
    print(f"✅ {0,1} -> {-1,1}: {bits_back.tolist()}")

    # ---------- bit <-> symbol ----------
    symbols = bits_to_symbols(bits_01, m=8)
    print(f"✅ bits -> symbols (m=8): {symbols.tolist()}")

    recovered_bits = symbols_to_bits(symbols, m=8)
    print(f"✅ symbols -> bits: {recovered_bits.tolist()}")

    # ---------- bytes ----------
    packed = zero_one_bits_to_bytes(bits_01)
    unpacked = bytes_to_zero_one_bits(packed)
    print(f"✅ bits -> bytes -> bits: {unpacked.tolist()}")

    # ---------- RS 参数 ----------
    for g in cfg.G_LIST:
        k_list = cfg.get_k_list(g)
        print(f"\n[G={g}]")
        for k in k_list[:3]:
            print("  " + describe_rs_setup(g, k))

    print("\n🎉 自检完成。")
