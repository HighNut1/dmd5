# /root/autodl-tmp/cui/bio/models/SSTM/template_hash.py

import hashlib
from typing import Union, Dict, Any

import numpy as np

import sstm_config as cfg
from sstm_codec_utils import (
    normalize_to_zero_one_bits,
    zero_one_bits_to_bytes,
)


# ============================================================
# 1. 基础工具
# ============================================================
def get_supported_hash_algorithms():
    """
    返回当前环境可用的 hash 算法名称集合。
    """
    return set(hashlib.algorithms_available)


def validate_hash_algorithm(hash_algorithm: str) -> str:
    """
    校验 hash 算法是否合法。
    """
    if not isinstance(hash_algorithm, str):
        raise TypeError("hash_algorithm 必须是字符串")

    algo = hash_algorithm.lower().strip()
    supported = get_supported_hash_algorithms()

    if algo not in supported:
        raise ValueError(
            f"当前环境不支持 hash 算法: {algo}，"
            f"可用示例: {sorted(list(supported))[:20]}"
        )
    return algo


def validate_hash_output_format(output_format: str) -> str:
    """
    校验输出格式。
    """
    if not isinstance(output_format, str):
        raise TypeError("output_format 必须是字符串")

    fmt = output_format.lower().strip()
    if fmt not in {"hex", "bytes"}:
        raise ValueError("output_format 仅支持 'hex' 或 'bytes'")
    return fmt


# ============================================================
# 2. 原始 bytes 哈希
# ============================================================
def hash_bytes(
    data: Union[bytes, bytearray],
    hash_algorithm: str = None,
    output_format: str = None,
) -> Union[str, bytes]:
    """
    对 bytes 做密码哈希。

    参数：
        data: bytes 或 bytearray
        hash_algorithm: 如 sha256 / sha512 / blake2b 等
        output_format: 'hex' 或 'bytes'

    返回：
        hex 字符串 或 原始 digest bytes
    """
    if hash_algorithm is None:
        hash_algorithm = cfg.HASH_ALGORITHM
    if output_format is None:
        output_format = cfg.HASH_OUTPUT_FORMAT

    algo = validate_hash_algorithm(hash_algorithm)
    fmt = validate_hash_output_format(output_format)

    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("data 必须是 bytes 或 bytearray")

    digest = hashlib.new(algo, bytes(data)).digest()

    if fmt == "hex":
        return digest.hex()
    return digest


# ============================================================
# 3. bits 哈希
# ============================================================
def hash_zero_one_bits(
    bits: np.ndarray,
    hash_algorithm: str = None,
    output_format: str = None,
) -> Union[str, bytes]:
    """
    对 0/1 bits 做密码哈希。
    内部会先转 bytes，再哈希。
    """
    bits = normalize_to_zero_one_bits(bits, name="bits")
    data = zero_one_bits_to_bytes(bits)
    return hash_bytes(
        data=data,
        hash_algorithm=hash_algorithm,
        output_format=output_format,
    )


def hash_secure_sketch(
    sketch_bits: np.ndarray,
    hash_algorithm: str = None,
    output_format: str = None,
) -> Union[str, bytes]:
    """
    对 secure sketch bits 做哈希。
    这是 SSTM 中最常用的入口函数。
    """
    return hash_zero_one_bits(
        bits=sketch_bits,
        hash_algorithm=hash_algorithm,
        output_format=output_format,
    )


# ============================================================
# 4. 组合输出
# ============================================================
def build_hashed_template(
    sketch_bits: np.ndarray,
    hash_algorithm: str = None,
) -> Dict[str, Any]:
    """
    输入 secure sketch bits，输出一份结构化结果，方便 enrollment / authentication 直接保存。

    返回字段：
        - hash_algorithm
        - hash_output_format
        - digest_hex
        - digest_bytes_length
        - sketch_bit_length
    """
    if hash_algorithm is None:
        hash_algorithm = cfg.HASH_ALGORITHM

    sketch_bits = normalize_to_zero_one_bits(sketch_bits, name="sketch_bits")
    digest_hex = hash_secure_sketch(
        sketch_bits=sketch_bits,
        hash_algorithm=hash_algorithm,
        output_format="hex",
    )
    digest_bytes = hash_secure_sketch(
        sketch_bits=sketch_bits,
        hash_algorithm=hash_algorithm,
        output_format="bytes",
    )

    return {
        "hash_algorithm": hash_algorithm,
        "hash_output_format": "hex",
        "digest_hex": digest_hex,
        "digest_bytes_length": len(digest_bytes),
        "sketch_bit_length": int(len(sketch_bits)),
    }


# ============================================================
# 5. 比较函数
# ============================================================
def compare_hash_digest(
    digest_a: Union[str, bytes],
    digest_b: Union[str, bytes],
) -> bool:
    """
    比较两个 hash 结果是否完全一致。
    支持 hex 字符串或 bytes。
    """
    if type(digest_a) != type(digest_b):
        return False
    return digest_a == digest_b


# ============================================================
# 6. 自检
# ============================================================
if __name__ == "__main__":
    print("🚀 template_hash.py 自检开始...")

    print(f"HASH_ALGORITHM     : {cfg.HASH_ALGORITHM}")
    print(f"HASH_OUTPUT_FORMAT : {cfg.HASH_OUTPUT_FORMAT}")

    # 一个 16-bit 示例
    bits1 = np.array([1, 0, 1, 0, 0, 1, 1, 0,
                      1, 1, 0, 0, 1, 0, 1, 0], dtype=np.int32)

    bits2 = np.array([1, 0, 1, 0, 0, 1, 1, 0,
                      1, 1, 0, 0, 1, 0, 1, 0], dtype=np.int32)

    bits3 = np.array([1, 0, 1, 0, 0, 1, 1, 0,
                      1, 1, 0, 0, 1, 0, 1, 1], dtype=np.int32)

    digest1_hex = hash_secure_sketch(bits1, output_format="hex")
    digest2_hex = hash_secure_sketch(bits2, output_format="hex")
    digest3_hex = hash_secure_sketch(bits3, output_format="hex")

    print(f"✅ digest1_hex: {digest1_hex}")
    print(f"✅ digest2_hex: {digest2_hex}")
    print(f"✅ digest3_hex: {digest3_hex}")

    print(f"✅ digest1 == digest2 ? {compare_hash_digest(digest1_hex, digest2_hex)}")
    print(f"✅ digest1 == digest3 ? {compare_hash_digest(digest1_hex, digest3_hex)}")

    packed = build_hashed_template(bits1)
    print("\n✅ build_hashed_template 输出：")
    for k, v in packed.items():
        print(f"  {k}: {v}")

    print("\n🎉 自检完成。")
