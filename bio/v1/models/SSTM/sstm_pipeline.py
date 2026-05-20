# /root/autodl-tmp/cui/bio/models/SSTM/sstm_pipeline.py

import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np

# ============================================================
# 0. 路径配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parents[1]   # .../bio
EA_CTM_DIR = BIO_ROOT / "models" / "EA_CTM"

sys.path.append(str(CURRENT_DIR))
sys.path.append(str(EA_CTM_DIR))

import sstm_config as cfg

# ============================================================
# 1. 导入 EA_CTM 公共模块
# ============================================================
from ctm_pipeline import (  # noqa
    load_ctm_model,
    build_transform,
    build_ctm_template_from_image_path,
    load_enrollment_db as load_ea_ctm_enrollment_db,
    load_enrollment_keys as load_ea_ctm_enrollment_keys,
    prepare_ctm_runtime as prepare_ea_ctm_runtime,
)

# ============================================================
# 2. 导入 SSTM 模块
# ============================================================
from sstm_codec_utils import (  # noqa
    get_shortened_rs_params,
    describe_rs_setup,
)
from rs_decoder import (  # noqa
    decode_ctm_template_to_secure_sketch,
    summarize_decoder_output,
)
from template_hash import (  # noqa
    build_hashed_template,
    hash_secure_sketch,
    compare_hash_digest,
)


# ============================================================
# 3. 路径辅助
# ============================================================
def get_sstm_result_dir() -> Path:
    result_dir = Path(cfg.SSTM_RESULTS_DIR)
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir


def get_sstm_enrollment_db_path(select_bits: int, k_symbols: int) -> Path:
    filename = cfg.SSTM_ENROLL_DB_TEMPLATE.format(g=select_bits, k=k_symbols)
    return get_sstm_result_dir() / filename


def get_sstm_enrollment_summary_path(select_bits: int, k_symbols: int) -> Path:
    filename = cfg.SSTM_ENROLL_SUMMARY_TEMPLATE.format(g=select_bits, k=k_symbols)
    return get_sstm_result_dir() / filename


# ============================================================
# 4. 核心流程：CTM template -> secure sketch -> hash
# ============================================================
def build_secure_template_from_ctm_template(
    ctm_template: np.ndarray,
    select_bits: int,
    k_symbols: int,
    backend: str = "auto",
    require_true_rs: bool = False,
    fallback_mode: str = "prefix",
) -> Dict[str, Any]:
    """
    从 CTM template r 直接构建 SSTM secure template。

    流程：
        r -> RS/FEC decode -> secure sketch s -> hash(s)

    返回：
        {
            "select_bits_G": ...,
            "k_symbols": ...,
            "security_bits": ...,
            "ctm_template": ...,
            "decoder": {...},
            "secure_sketch_bits": ...,
            "hash": {...},
        }
    """
    rs_params = get_shortened_rs_params(
        select_bits=select_bits,
        k_symbols=k_symbols,
        m=cfg.RS_M
    )

    decode_result = decode_ctm_template_to_secure_sketch(
        ctm_template=ctm_template,
        select_bits=select_bits,
        k_symbols=k_symbols,
        m=cfg.RS_M,
        backend=backend,
        require_true_rs=require_true_rs,
        fallback_mode=fallback_mode,
    )

    secure_sketch_bits = np.asarray(
        decode_result["secure_sketch_bits"],
        dtype=np.int32
    )

    hash_result = build_hashed_template(
        sketch_bits=secure_sketch_bits,
        hash_algorithm=cfg.HASH_ALGORITHM,
    )

    return {
        "select_bits_G": int(select_bits),
        "k_symbols": int(k_symbols),
        "security_bits": int(rs_params["security_bits"]),
        "ctm_template": np.asarray(ctm_template, dtype=np.int32),
        "decoder": decode_result,
        "secure_sketch_bits": secure_sketch_bits,
        "hash": hash_result,
    }


def build_secure_template_from_image_path(
    image_path: str,
    model,
    key: np.ndarray,
    select_bits: int,
    k_symbols: int,
    transform=None,
    device=None,
    beta_eval: float = cfg.BETA_EVAL,
    backend: str = "auto",
    require_true_rs: bool = False,
    fallback_mode: str = "prefix",
) -> Dict[str, Any]:
    """
    从图像直接生成 secure template。

    流程：
        image -> binary code -> CTM template r -> RS decode -> secure sketch s -> hash(s)
    """
    binary_code, ctm_template = build_ctm_template_from_image_path(
        image_path=image_path,
        model=model,
        key=key,
        transform=transform,
        device=device,
        beta_eval=beta_eval,
    )

    sstm_result = build_secure_template_from_ctm_template(
        ctm_template=ctm_template,
        select_bits=select_bits,
        k_symbols=k_symbols,
        backend=backend,
        require_true_rs=require_true_rs,
        fallback_mode=fallback_mode,
    )

    sstm_result["image_path"] = str(image_path)
    sstm_result["binary_code"] = np.asarray(binary_code, dtype=np.int32)
    return sstm_result


# ============================================================
# 5. Runtime 准备
# ============================================================
def prepare_sstm_runtime(
    select_bits: int = cfg.ACTIVE_G,
    k_symbols: int = cfg.DEFAULT_ACTIVE_K,
    device=None,
    model_weights: Optional[str] = None,
) -> Dict[str, Any]:
    """
    一次性准备 SSTM 运行环境。

    包含：
        - EA_CTM runtime（model / transform / device / enrollment_db / enrollment_keys）
        - 当前 shortened RS 参数
    """
    ctm_runtime = prepare_ea_ctm_runtime(
        select_bits=select_bits,
        device=device,
        model_weights=model_weights
    )

    rs_params = get_shortened_rs_params(
        select_bits=select_bits,
        k_symbols=k_symbols,
        m=cfg.RS_M
    )

    return {
        "select_bits": int(select_bits),
        "k_symbols": int(k_symbols),
        "security_bits": int(rs_params["security_bits"]),
        "rs_params": rs_params,

        "model": ctm_runtime["model"],
        "device": ctm_runtime["device"],
        "transform": ctm_runtime["transform"],
        "enrollment_db_ctm": ctm_runtime["enrollment_db"],
        "enrollment_keys_ctm": ctm_runtime["enrollment_keys"],
    }


# ============================================================
# 6. 对 EA_CTM enrollment DB 做 SSTM 升级
# ============================================================
def build_sstm_record_from_ctm_enrollment_record(
    ctm_record: Dict[str, Any],
    select_bits: int,
    k_symbols: int,
    backend: str = "auto",
    require_true_rs: bool = False,
    fallback_mode: str = "prefix",
) -> Dict[str, Any]:
    """
    输入一条 EA_CTM enrollment record，输出对应的一条 SSTM enrollment record。
    """
    user_id = str(ctm_record["user_id"])
    image_path = str(ctm_record["image_path"])
    impression_id = int(ctm_record["impression_id"])
    ctm_template = np.asarray(ctm_record["template"], dtype=np.int32)

    sstm_result = build_secure_template_from_ctm_template(
        ctm_template=ctm_template,
        select_bits=select_bits,
        k_symbols=k_symbols,
        backend=backend,
        require_true_rs=require_true_rs,
        fallback_mode=fallback_mode,
    )

    record = {
        "user_id": user_id,
        "image_path": image_path,
        "impression_id": impression_id,
        "select_bits_G": int(select_bits),
        "k_symbols": int(k_symbols),
        "security_bits": int(sstm_result["security_bits"]),
        "hash_algorithm": sstm_result["hash"]["hash_algorithm"],

        "ctm_template": np.asarray(ctm_template, dtype=np.int32),
        "secure_sketch_bits": np.asarray(sstm_result["secure_sketch_bits"], dtype=np.int32),
        "digest_hex": str(sstm_result["hash"]["digest_hex"]),

        "decoder_backend": str(sstm_result["decoder"]["backend_name"]),
        "is_true_rs": bool(sstm_result["decoder"]["is_true_rs"]),
    }

    # 根据配置决定是否保留中间结果
    if cfg.SAVE_INTERMEDIATE_R:
        record["ctm_template"] = np.asarray(ctm_template, dtype=np.int32)
    else:
        record.pop("ctm_template", None)

    if cfg.SAVE_INTERMEDIATE_S:
        record["secure_sketch_bits"] = np.asarray(
            sstm_result["secure_sketch_bits"], dtype=np.int32
        )
    else:
        record.pop("secure_sketch_bits", None)

    if not cfg.SAVE_FINAL_HASH:
        record.pop("digest_hex", None)

    return record


def upgrade_ea_ctm_enrollment_db_to_sstm(
    select_bits: int,
    k_symbols: int,
    backend: str = "auto",
    require_true_rs: bool = False,
    fallback_mode: str = "prefix",
) -> Dict[str, Dict[str, Any]]:
    """
    将 EA_CTM enrollment DB 整体升级为 SSTM enrollment DB。

    返回：
        {
            user_id: {
                ... sstm enrollment record ...
            },
            ...
        }
    """
    ctm_db = load_ea_ctm_enrollment_db(select_bits)
    sstm_db = {}

    for user_id in sorted(ctm_db.keys()):
        ctm_record = ctm_db[user_id]
        sstm_record = build_sstm_record_from_ctm_enrollment_record(
            ctm_record=ctm_record,
            select_bits=select_bits,
            k_symbols=k_symbols,
            backend=backend,
            require_true_rs=require_true_rs,
            fallback_mode=fallback_mode,
        )
        sstm_db[str(user_id)] = sstm_record

    return sstm_db


# ============================================================
# 7. 认证比较辅助
# ============================================================
def verify_secure_template_match(
    enrolled_digest_hex: str,
    probe_digest_hex: str,
) -> bool:
    """
    比较 enrollment 与 probe 的 secure template hash 是否一致。
    """
    return compare_hash_digest(enrolled_digest_hex, probe_digest_hex)


def build_probe_secure_template_from_image(
    image_path: str,
    model,
    key: np.ndarray,
    select_bits: int,
    k_symbols: int,
    transform=None,
    device=None,
    backend: str = "auto",
    require_true_rs: bool = False,
    fallback_mode: str = "prefix",
) -> Dict[str, Any]:
    """
    为 probe 图像构建 secure template。
    """
    return build_secure_template_from_image_path(
        image_path=image_path,
        model=model,
        key=key,
        select_bits=select_bits,
        k_symbols=k_symbols,
        transform=transform,
        device=device,
        beta_eval=cfg.BETA_EVAL,
        backend=backend,
        require_true_rs=require_true_rs,
        fallback_mode=fallback_mode,
    )


# ============================================================
# 8. 打印辅助
# ============================================================
def summarize_sstm_result(result: Dict[str, Any]) -> str:
    """
    返回一段便于日志打印的摘要。
    """
    decoder = result["decoder"]
    hash_info = result["hash"]

    return (
        f"G={result['select_bits_G']} | "
        f"K={result['k_symbols']} | "
        f"security_bits={result['security_bits']} | "
        f"decoder={decoder['backend_name']} | "
        f"is_true_rs={decoder['is_true_rs']} | "
        f"sketch_bits={len(result['secure_sketch_bits'])} | "
        f"digest_len={hash_info['digest_bytes_length']}"
    )


# ============================================================
# 9. 自检
# ============================================================
if __name__ == "__main__":
    print("🚀 sstm_pipeline.py 自检开始...")

    print(f"SSTM_RESULTS_DIR : {cfg.SSTM_RESULTS_DIR}")
    print(f"ACTIVE_G         : {cfg.ACTIVE_G}")
    print(f"DEFAULT_ACTIVE_K : {cfg.DEFAULT_ACTIVE_K}")

    # 1) 先用一个伪造 CTM template 测试最小闭环
    g = cfg.ACTIVE_G
    k = cfg.DEFAULT_ACTIVE_K

    print(f"\n[最小闭环测试] G={g}, K={k}")
    print("  " + describe_rs_setup(g, k))

    fake_ctm_template = np.concatenate([
        np.ones(g // 2, dtype=np.int32),
        -np.ones(g - g // 2, dtype=np.int32),
    ])

    sstm_result = build_secure_template_from_ctm_template(
        ctm_template=fake_ctm_template,
        select_bits=g,
        k_symbols=k,
        backend="auto",
        require_true_rs=False,
        fallback_mode="prefix",
    )

    print("  " + summarize_sstm_result(sstm_result))
    print("  " + summarize_decoder_output(sstm_result["decoder"]))
    print(f"  first 16 sketch bits : {sstm_result['secure_sketch_bits'][:16].tolist()}")
    print(f"  digest_hex           : {sstm_result['hash']['digest_hex']}")

    # 2) 检查 EA_CTM enrollment DB 是否存在，并尝试升级其中一条
    try:
        ctm_db = load_ea_ctm_enrollment_db(g)
        if len(ctm_db) > 0:
            first_user = sorted(ctm_db.keys())[0]
            first_record = ctm_db[first_user]

            upgraded = build_sstm_record_from_ctm_enrollment_record(
                ctm_record=first_record,
                select_bits=g,
                k_symbols=k,
                backend="auto",
                require_true_rs=False,
                fallback_mode="prefix",
            )

            print(f"\n[EA_CTM -> SSTM 单条升级测试] user={first_user}")
            print(f"  image_path           : {upgraded['image_path']}")
            print(f"  security_bits        : {upgraded['security_bits']}")
            print(f"  decoder_backend      : {upgraded['decoder_backend']}")
            print(f"  is_true_rs           : {upgraded['is_true_rs']}")
            print(f"  digest_hex           : {upgraded['digest_hex']}")
    except Exception as e:
        print(f"\n[EA_CTM -> SSTM 单条升级测试跳过] 原因: {e}")

    print("\n🎉 自检完成。")
