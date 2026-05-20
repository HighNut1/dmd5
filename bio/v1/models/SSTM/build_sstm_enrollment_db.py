# /root/autodl-tmp/cui/bio/models/SSTM/build_sstm_enrollment_db.py

import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
from tqdm import tqdm

# ============================================================
# 0. 路径与配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parents[1]   # .../bio
sys.path.append(str(CURRENT_DIR))

import sstm_config as cfg
from sstm_pipeline import (
    upgrade_ea_ctm_enrollment_db_to_sstm,
    get_sstm_enrollment_db_path,
    get_sstm_enrollment_summary_path,
)
from sstm_codec_utils import describe_rs_setup


# ============================================================
# 1. 保存工具
# ============================================================
def make_sstm_result_dir() -> Path:
    result_dir = Path(cfg.SSTM_RESULTS_DIR)
    result_dir.mkdir(parents=True, exist_ok=True)
    return result_dir


def save_json(obj: Dict[str, Any], save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_sstm_enrollment_db_npz(
    sstm_db: Dict[str, Dict[str, Any]],
    save_path: Path,
) -> None:
    """
    将 SSTM enrollment DB 保存成 npz。
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    user_ids = []
    image_paths = []
    impression_ids = []
    select_bits_list = []
    k_symbols_list = []
    security_bits_list = []
    decoder_backends = []
    is_true_rs_list = []
    hash_algorithms = []
    digest_hex_list = []

    ctm_templates = []
    secure_sketch_bits = []

    has_ctm_template = False
    has_secure_sketch = False

    for user_id in sorted(sstm_db.keys()):
        record = sstm_db[user_id]

        user_ids.append(str(record["user_id"]))
        image_paths.append(str(record["image_path"]))
        impression_ids.append(int(record["impression_id"]))
        select_bits_list.append(int(record["select_bits_G"]))
        k_symbols_list.append(int(record["k_symbols"]))
        security_bits_list.append(int(record["security_bits"]))
        decoder_backends.append(str(record["decoder_backend"]))
        is_true_rs_list.append(bool(record["is_true_rs"]))
        hash_algorithms.append(str(record["hash_algorithm"]))
        digest_hex_list.append(str(record.get("digest_hex", "")))

        if "ctm_template" in record:
            has_ctm_template = True
            ctm_templates.append(np.asarray(record["ctm_template"], dtype=np.int32))

        if "secure_sketch_bits" in record:
            has_secure_sketch = True
            secure_sketch_bits.append(np.asarray(record["secure_sketch_bits"], dtype=np.int32))

    payload = {
        "user_ids": np.array(user_ids),
        "image_paths": np.array(image_paths),
        "impression_ids": np.array(impression_ids, dtype=np.int32),
        "select_bits_G": np.array(select_bits_list, dtype=np.int32),
        "k_symbols": np.array(k_symbols_list, dtype=np.int32),
        "security_bits": np.array(security_bits_list, dtype=np.int32),
        "decoder_backends": np.array(decoder_backends),
        "is_true_rs": np.array(is_true_rs_list, dtype=bool),
        "hash_algorithms": np.array(hash_algorithms),
        "digest_hex": np.array(digest_hex_list),
    }

    if has_ctm_template:
        payload["ctm_templates"] = np.array(ctm_templates, dtype=np.int32)

    if has_secure_sketch:
        payload["secure_sketch_bits"] = np.array(secure_sketch_bits, dtype=np.int32)

    np.savez_compressed(save_path, **payload)


# ============================================================
# 2. 单组构建
# ============================================================
def build_one_sstm_enrollment_db(
    select_bits: int,
    k_symbols: int,
    backend: str = "auto",
    require_true_rs: bool = False,
    fallback_mode: str = "prefix",
) -> Dict[str, Any]:
    """
    构建一组 [G, K] 的 SSTM enrollment DB。
    """
    print(f"\n================ 构建 SSTM enrollment DB | G={select_bits}, K={k_symbols} ================")
    print("  " + describe_rs_setup(select_bits, k_symbols))

    sstm_db = upgrade_ea_ctm_enrollment_db_to_sstm(
        select_bits=select_bits,
        k_symbols=k_symbols,
        backend=backend,
        require_true_rs=require_true_rs,
        fallback_mode=fallback_mode,
    )

    # 保存 npz
    db_path = get_sstm_enrollment_db_path(select_bits, k_symbols)
    save_sstm_enrollment_db_npz(sstm_db, db_path)

    # 汇总统计
    num_users = len(sstm_db)
    decoder_backends = sorted({str(v["decoder_backend"]) for v in sstm_db.values()})
    is_true_rs_flags = [bool(v["is_true_rs"]) for v in sstm_db.values()]
    security_bits = sorted({int(v["security_bits"]) for v in sstm_db.values()})
    hash_algorithms = sorted({str(v["hash_algorithm"]) for v in sstm_db.values()})

    has_ctm_template = any("ctm_template" in v for v in sstm_db.values())
    has_secure_sketch = any("secure_sketch_bits" in v for v in sstm_db.values())
    has_digest_hex = any("digest_hex" in v for v in sstm_db.values())

    first_user = sorted(sstm_db.keys())[0]
    first_record = sstm_db[first_user]

    summary = {
        "select_bits_G": int(select_bits),
        "k_symbols": int(k_symbols),
        "security_bits": int(first_record["security_bits"]),
        "num_users": int(num_users),
        "decoder_backends": decoder_backends,
        "all_true_rs": bool(all(is_true_rs_flags)),
        "any_true_rs": bool(any(is_true_rs_flags)),
        "hash_algorithms": hash_algorithms,
        "save_intermediate_r": bool(cfg.SAVE_INTERMEDIATE_R),
        "save_intermediate_s": bool(cfg.SAVE_INTERMEDIATE_S),
        "save_final_hash": bool(cfg.SAVE_FINAL_HASH),
        "contains_ctm_template": bool(has_ctm_template),
        "contains_secure_sketch_bits": bool(has_secure_sketch),
        "contains_digest_hex": bool(has_digest_hex),
        "db_path": str(db_path),
        "sample_user_id": str(first_record["user_id"]),
        "sample_image_path": str(first_record["image_path"]),
        "sample_decoder_backend": str(first_record["decoder_backend"]),
        "sample_is_true_rs": bool(first_record["is_true_rs"]),
        "sample_digest_hex": str(first_record.get("digest_hex", "")),
    }

    summary_path = get_sstm_enrollment_summary_path(select_bits, k_symbols)
    save_json(summary, summary_path)

    print(f"✅ 用户数                : {num_users}")
    print(f"✅ decoder_backends     : {decoder_backends}")
    print(f"✅ all_true_rs          : {summary['all_true_rs']}")
    print(f"✅ security_bits        : {summary['security_bits']}")
    print(f"✅ 数据库文件           : {db_path}")
    print(f"✅ 汇总文件             : {summary_path}")

    return {
        "select_bits_G": int(select_bits),
        "k_symbols": int(k_symbols),
        "security_bits": int(first_record["security_bits"]),
        "num_users": int(num_users),
        "db_path": str(db_path),
        "summary_path": str(summary_path),
        "decoder_backends": decoder_backends,
        "all_true_rs": bool(summary["all_true_rs"]),
    }


# ============================================================
# 3. 主流程
# ============================================================
def main(
    g_list: List[int],
    k_list_override: List[int] = None,
    backend: str = "auto",
    require_true_rs: bool = False,
    fallback_mode: str = "prefix",
) -> None:
    result_dir = make_sstm_result_dir()

    print("🚀 开始构建 SSTM enrollment DB ...")
    print(f"📂 结果目录          : {result_dir}")
    print(f"📌 G 列表           : {g_list}")
    print(f"📌 backend          : {backend}")
    print(f"📌 require_true_rs  : {require_true_rs}")
    print(f"📌 fallback_mode    : {fallback_mode}")

    overall_results = []

    for g in g_list:
        if k_list_override is None or len(k_list_override) == 0:
            k_list = cfg.get_k_list(g)
        else:
            k_list = k_list_override

        print(f"\n################ G={g} | K 列表: {k_list} ################")

        for k in tqdm(k_list, desc=f"Building G={g}"):
            result = build_one_sstm_enrollment_db(
                select_bits=g,
                k_symbols=k,
                backend=backend,
                require_true_rs=require_true_rs,
                fallback_mode=fallback_mode,
            )
            overall_results.append(result)

    overall_summary = {
        "g_list": [int(x) for x in g_list],
        "backend": backend,
        "require_true_rs": bool(require_true_rs),
        "fallback_mode": fallback_mode,
        "results": overall_results,
    }

    overall_summary_path = Path(cfg.SSTM_RESULTS_DIR) / cfg.SSTM_OVERALL_SUMMARY
    save_json(overall_summary, overall_summary_path)

    print("\n🎉 SSTM enrollment DB 全部构建完成！")
    print(f"📝 overall summary: {overall_summary_path}")


# ============================================================
# 4. CLI
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build SSTM enrollment DB from EA_CTM enrollment DB.")
    parser.add_argument(
        "--g",
        type=int,
        nargs="*",
        default=None,
        help="指定 G，例如: --g 512 768；不写则默认使用 [ACTIVE_G]"
    )
    parser.add_argument(
        "--k",
        type=int,
        nargs="*",
        default=None,
        help="指定 K 列表；不写则按 sstm_config 中每个 G 的默认 K 列表"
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

    args = parser.parse_args()

    if args.g is None or len(args.g) == 0:
        g_list = [cfg.ACTIVE_G]
    else:
        g_list = args.g

    main(
        g_list=g_list,
        k_list_override=args.k,
        backend=args.backend,
        require_true_rs=args.require_true_rs,
        fallback_mode=args.fallback_mode,
    )
