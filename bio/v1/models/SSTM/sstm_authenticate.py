# /root/autodl-tmp/cui/bio/models/SSTM/sstm_authenticate.py

import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np

# ============================================================
# 0. 路径与配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parents[1]   # .../bio
EA_CTM_DIR = BIO_ROOT / "models" / "EA_CTM"

sys.path.append(str(CURRENT_DIR))
sys.path.append(str(EA_CTM_DIR))

import sstm_config as cfg

# ============================================================
# 1. 导入 SSTM / EA_CTM 模块
# ============================================================
from sstm_pipeline import (
    prepare_sstm_runtime,
    get_sstm_enrollment_db_path,
    build_probe_secure_template_from_image,
    verify_secure_template_match,
)
from ctm_pipeline import (
    load_protocol,
    resolve_probe_key,
)

# ============================================================
# 2. SSTM enrollment DB 读取
# ============================================================
def load_sstm_enrollment_db(select_bits: int, k_symbols: int) -> Dict[str, Dict[str, Any]]:
    """
    读取 build_sstm_enrollment_db.py 生成的 npz 数据库。
    返回：
        {
            user_id: {
                ...
            }
        }
    """
    db_path = get_sstm_enrollment_db_path(select_bits, k_symbols)
    if not db_path.exists():
        raise FileNotFoundError(f"找不到 SSTM enrollment DB: {db_path}")

    data = np.load(db_path, allow_pickle=True)

    user_ids = data["user_ids"]
    image_paths = data["image_paths"]
    impression_ids = data["impression_ids"]
    select_bits_list = data["select_bits_G"]
    k_symbols_list = data["k_symbols"]
    security_bits_list = data["security_bits"]
    decoder_backends = data["decoder_backends"]
    is_true_rs_list = data["is_true_rs"]
    hash_algorithms = data["hash_algorithms"]
    digest_hex_list = data["digest_hex"]

    has_ctm_templates = "ctm_templates" in data
    has_secure_sketch_bits = "secure_sketch_bits" in data

    if has_ctm_templates:
        ctm_templates = data["ctm_templates"]
    if has_secure_sketch_bits:
        secure_sketch_bits = data["secure_sketch_bits"]

    db = {}
    for i, uid in enumerate(user_ids):
        uid = str(uid)

        record = {
            "user_id": uid,
            "image_path": str(image_paths[i]),
            "impression_id": int(impression_ids[i]),
            "select_bits_G": int(select_bits_list[i]),
            "k_symbols": int(k_symbols_list[i]),
            "security_bits": int(security_bits_list[i]),
            "decoder_backend": str(decoder_backends[i]),
            "is_true_rs": bool(is_true_rs_list[i]),
            "hash_algorithm": str(hash_algorithms[i]),
            "digest_hex": str(digest_hex_list[i]),
        }

        if has_ctm_templates:
            record["ctm_template"] = np.asarray(ctm_templates[i], dtype=np.int32)
        if has_secure_sketch_bits:
            record["secure_sketch_bits"] = np.asarray(secure_sketch_bits[i], dtype=np.int32)

        db[uid] = record

    return db


# ============================================================
# 3. runtime 准备
# ============================================================
def prepare_sstm_auth_runtime(
    select_bits: int = cfg.ACTIVE_G,
    k_symbols: int = cfg.DEFAULT_ACTIVE_K,
    device=None,
    model_weights: Optional[str] = None,
) -> Dict[str, Any]:
    """
    一次性准备 SSTM 验证环境。
    """
    base_runtime = prepare_sstm_runtime(
        select_bits=select_bits,
        k_symbols=k_symbols,
        device=device,
        model_weights=model_weights,
    )

    sstm_enrollment_db = load_sstm_enrollment_db(select_bits, k_symbols)

    runtime = {
        **base_runtime,
        "sstm_enrollment_db": sstm_enrollment_db,
    }
    return runtime


# ============================================================
# 4. 协议记录检索
# ============================================================
def find_protocol_record(protocol, record_id: Optional[int] = None) -> Dict[str, Any]:
    """
    从协议中找指定 record_id；
    若为 None，则返回第一条。
    """
    if not protocol:
        raise ValueError("协议文件为空")

    if record_id is None:
        return protocol[0]

    for item in protocol:
        if int(item["record_id"]) == int(record_id):
            return item

    raise ValueError(f"在协议中找不到 record_id={record_id} 的记录")


# ============================================================
# 5. 单次认证核心逻辑
# ============================================================
def authenticate_from_protocol_record(
    protocol_record: Dict[str, Any],
    runtime: Dict[str, Any],
    backend: str = "auto",
    require_true_rs: bool = False,
    fallback_mode: str = "prefix",
) -> Dict[str, Any]:
    """
    基于一条 protocol 记录执行一次 SSTM 认证。
    """
    select_bits = int(runtime["select_bits"])
    k_symbols = int(runtime["k_symbols"])
    security_bits = int(runtime["security_bits"])

    model = runtime["model"]
    device = runtime["device"]
    transform = runtime["transform"]
    enrollment_keys_ctm = runtime["enrollment_keys_ctm"]
    sstm_enrollment_db = runtime["sstm_enrollment_db"]

    target_user_id = str(protocol_record["target_user_id"])
    probe_user_id = str(protocol_record["probe_user_id"])
    probe_image_path = str(protocol_record["probe_image_path"])

    if target_user_id not in sstm_enrollment_db:
        raise KeyError(f"SSTM enrollment DB 中缺少目标用户 {target_user_id}")

    enrolled_record = sstm_enrollment_db[target_user_id]
    enrolled_digest_hex = str(enrolled_record["digest_hex"])

    # 1) 根据协议解析 probe key
    probe_key = resolve_probe_key(
        protocol_record=protocol_record,
        enrollment_keys=enrollment_keys_ctm
    )

    # 2) probe 图像 -> CTM -> secure sketch -> hash
    probe_secure_result = build_probe_secure_template_from_image(
        image_path=probe_image_path,
        model=model,
        key=probe_key,
        select_bits=select_bits,
        k_symbols=k_symbols,
        transform=transform,
        device=device,
        backend=backend,
        require_true_rs=require_true_rs,
        fallback_mode=fallback_mode,
    )

    probe_digest_hex = str(probe_secure_result["hash"]["digest_hex"])
    hash_match = verify_secure_template_match(
        enrolled_digest_hex=enrolled_digest_hex,
        probe_digest_hex=probe_digest_hex,
    )

    result = {
        "record_id": int(protocol_record["record_id"]),
        "scenario": str(protocol_record["scenario"]),
        "is_genuine": int(protocol_record["is_genuine"]),

        "target_user_id": target_user_id,
        "probe_user_id": probe_user_id,

        "target_enroll_image_path": str(enrolled_record["image_path"]),
        "target_enroll_impression_id": int(enrolled_record["impression_id"]),
        "probe_image_path": probe_image_path,
        "probe_impression_id": int(protocol_record["probe_impression_id"]),

        "select_bits_G": int(select_bits),
        "k_symbols": int(k_symbols),
        "security_bits": int(security_bits),

        "key_mode": str(protocol_record["key_mode"]),
        "key_owner_user_id": str(protocol_record["key_owner_user_id"]),
        "probe_key_length": int(len(probe_key)),

        "enrolled_digest_hex": enrolled_digest_hex,
        "probe_digest_hex": probe_digest_hex,
        "hash_match": bool(hash_match),
        "accept": bool(hash_match),

        "enroll_decoder_backend": str(enrolled_record["decoder_backend"]),
        "enroll_is_true_rs": bool(enrolled_record["is_true_rs"]),
        "probe_decoder_backend": str(probe_secure_result["decoder"]["backend_name"]),
        "probe_is_true_rs": bool(probe_secure_result["decoder"]["is_true_rs"]),

        "hash_algorithm": str(probe_secure_result["hash"]["hash_algorithm"]),
        "probe_digest_bytes_length": int(probe_secure_result["hash"]["digest_bytes_length"]),
        "probe_sketch_bit_length": int(len(probe_secure_result["secure_sketch_bits"])),
    }

    return result


def authenticate_from_protocol_name(
    protocol_name: str,
    select_bits: int = cfg.ACTIVE_G,
    k_symbols: int = cfg.DEFAULT_ACTIVE_K,
    record_id: Optional[int] = None,
    backend: str = "auto",
    require_true_rs: bool = False,
    fallback_mode: str = "prefix",
) -> Dict[str, Any]:
    """
    从协议文件名直接做一次认证。
    protocol_name:
        - genuine
        - unknown_key
        - stolen_key
    """
    runtime = prepare_sstm_auth_runtime(
        select_bits=select_bits,
        k_symbols=k_symbols,
    )
    protocol = load_protocol(protocol_name)
    record = find_protocol_record(protocol, record_id=record_id)

    result = authenticate_from_protocol_record(
        protocol_record=record,
        runtime=runtime,
        backend=backend,
        require_true_rs=require_true_rs,
        fallback_mode=fallback_mode,
    )
    return result


# ============================================================
# 6. 保存 / 打印
# ============================================================
def save_auth_result(result: Dict[str, Any], save_path: str) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)


def print_auth_result(result: Dict[str, Any]) -> None:
    print("\n================ SSTM 单次认证结果 ================")
    print(f"record_id              : {result['record_id']}")
    print(f"scenario               : {result['scenario']}")
    print(f"is_genuine             : {result['is_genuine']}")
    print(f"target_user_id         : {result['target_user_id']}")
    print(f"probe_user_id          : {result['probe_user_id']}")
    print(f"target_enroll_image    : {result['target_enroll_image_path']}")
    print(f"probe_image            : {result['probe_image_path']}")
    print(f"G                      : {result['select_bits_G']}")
    print(f"K                      : {result['k_symbols']}")
    print(f"security_bits          : {result['security_bits']}")
    print(f"key_mode               : {result['key_mode']}")
    print(f"key_owner_user_id      : {result['key_owner_user_id']}")
    print(f"hash_algorithm         : {result['hash_algorithm']}")
    print(f"enroll_decoder_backend : {result['enroll_decoder_backend']}")
    print(f"probe_decoder_backend  : {result['probe_decoder_backend']}")
    print(f"hash_match             : {result['hash_match']}")
    print(f"accept                 : {result['accept']}")
    print(f"enrolled_digest_hex    : {result['enrolled_digest_hex']}")
    print(f"probe_digest_hex       : {result['probe_digest_hex']}")
    print("===================================================")


# ============================================================
# 7. CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Run one SSTM authentication trial.")
    parser.add_argument(
        "--scenario",
        type=str,
        choices=["genuine", "unknown_key", "stolen_key"],
        default="genuine",
        help="认证场景"
    )
    parser.add_argument(
        "--g",
        type=int,
        default=cfg.ACTIVE_G,
        help=f"CTM 模板长度 G，默认 ACTIVE_G={cfg.ACTIVE_G}"
    )
    parser.add_argument(
        "--k",
        type=int,
        default=cfg.DEFAULT_ACTIVE_K,
        help=f"SSTM K，默认 DEFAULT_ACTIVE_K={cfg.DEFAULT_ACTIVE_K}"
    )
    parser.add_argument(
        "--record-id",
        type=int,
        default=None,
        help="协议中的 record_id；不填则默认取第一条"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="auto",
        choices=["auto", "reedsolo", "fallback"],
        help="RS 解码后端"
    )
    parser.add_argument(
        "--require-true-rs",
        action="store_true",
        help="若指定，则必须使用真实 RS 后端，否则报错"
    )
    parser.add_argument(
        "--fallback-mode",
        type=str,
        default="prefix",
        choices=["prefix", "center"],
        help="fallback decoder 的模式"
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="可选；保存单次认证结果为 json"
    )

    args = parser.parse_args()

    result = authenticate_from_protocol_name(
        protocol_name=args.scenario,
        select_bits=args.g,
        k_symbols=args.k,
        record_id=args.record_id,
        backend=args.backend,
        require_true_rs=args.require_true_rs,
        fallback_mode=args.fallback_mode,
    )

    print_auth_result(result)

    if args.save_path is not None:
        save_auth_result(result, args.save_path)
        print(f"\n📝 认证结果已保存到: {args.save_path}")


if __name__ == "__main__":
    main()
