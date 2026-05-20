import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

# ============================================================
# 0. 导入 EA_CTM 配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parents[1]   # .../bio
sys.path.append(str(CURRENT_DIR))

import config as cfg

MAIN_G = getattr(cfg, "MAIN_G", 512)
REF_G = getattr(cfg, "REF_G", 768)
G_LIST = getattr(cfg, "G_LIST", [MAIN_G, REF_G])

# ============================================================
# 1. 导入 EA_CTM 公共模块
# ============================================================
from ctm_pipeline import (
    prepare_ctm_runtime,
    load_protocol,
    resolve_probe_key,
    build_ctm_template_from_image_path,
)
from ctm_matcher import (
    normalized_hamming_distance,
    verify_by_threshold,
    build_auth_result,
)


# ============================================================
# 2. 协议记录检索
# ============================================================
def find_protocol_record(protocol, record_id: Optional[int] = None) -> Dict[str, Any]:
    """
    从协议列表中找到指定 record_id。
    若 record_id 为 None，则返回第一条。
    """
    if not protocol:
        raise ValueError("协议文件为空，无法执行认证")

    if record_id is None:
        return protocol[0]

    for item in protocol:
        if int(item["record_id"]) == int(record_id):
            return item

    raise ValueError(f"在协议中找不到 record_id={record_id} 的记录")


# ============================================================
# 3. 单次认证
# ============================================================
def authenticate_from_protocol_record(
    protocol_record: Dict[str, Any],
    runtime: Dict[str, Any],
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    根据一条协议记录执行一次 CTM 认证。

    输入：
        protocol_record: protocol_*.json 中的一条记录
        runtime: prepare_ctm_runtime() 返回的运行环境
        threshold: 可选；若提供则额外输出 accept/reject

    输出：
        result: 单次认证结果字典
    """
    model = runtime["model"]
    device = runtime["device"]
    transform = runtime["transform"]
    enrollment_db = runtime["enrollment_db"]
    enrollment_keys = runtime["enrollment_keys"]
    select_bits = runtime["select_bits"]

    target_user_id = str(protocol_record["target_user_id"])
    probe_user_id = str(protocol_record["probe_user_id"])
    probe_image_path = protocol_record["probe_image_path"]

    if target_user_id not in enrollment_db:
        raise KeyError(f"enrollment_db 中缺少目标用户 {target_user_id}")

    # 1) 取出目标用户 enrollment template
    target_enroll = enrollment_db[target_user_id]
    enroll_template = target_enroll["template"]

    # 2) 根据协议解析 probe key
    probe_key = resolve_probe_key(
        protocol_record=protocol_record,
        enrollment_keys=enrollment_keys
    )

    # 3) probe 图像 -> binary code -> CTM template
    probe_binary_code, probe_template = build_ctm_template_from_image_path(
        image_path=probe_image_path,
        model=model,
        key=probe_key,
        transform=transform,
        device=device
    )

    # 4) 计算距离
    distance = normalized_hamming_distance(enroll_template, probe_template)

    # 5) 封装结果
    result = build_auth_result(
        target_user_id=target_user_id,
        probe_user_id=probe_user_id,
        score_distance=distance,
        threshold=threshold,
        extra={
            "scenario": protocol_record["scenario"],
            "record_id": int(protocol_record["record_id"]),
            "is_genuine": int(protocol_record["is_genuine"]),
            "select_bits_G": int(select_bits),

            "target_enroll_image_path": target_enroll["image_path"],
            "target_enroll_impression_id": int(target_enroll["impression_id"]),

            "probe_image_path": probe_image_path,
            "probe_impression_id": int(protocol_record["probe_impression_id"]),

            "key_mode": protocol_record["key_mode"],
            "key_owner_user_id": str(protocol_record["key_owner_user_id"]),
            "probe_key_length": int(len(probe_key)),
        }
    )

    return result


# ============================================================
# 4. 更便捷的协议入口
# ============================================================
def authenticate_from_protocol_name(
    protocol_name: str,
    select_bits: int = MAIN_G,
    record_id: Optional[int] = None,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """
    从协议文件名直接完成一次认证。

    protocol_name:
        - genuine
        - unknown_key
        - stolen_key
    """
    runtime = prepare_ctm_runtime(select_bits=select_bits)
    protocol = load_protocol(protocol_name)
    record = find_protocol_record(protocol, record_id=record_id)
    result = authenticate_from_protocol_record(
        protocol_record=record,
        runtime=runtime,
        threshold=threshold
    )
    return result


# ============================================================
# 5. 保存结果
# ============================================================
def save_auth_result(result: Dict[str, Any], save_path: str) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)


def print_auth_result(result: Dict[str, Any]) -> None:
    print("\n================ 单次认证结果 ================")
    print(f"record_id              : {result['record_id']}")
    print(f"scenario               : {result['scenario']}")
    print(f"target_user_id         : {result['target_user_id']}")
    print(f"probe_user_id          : {result['probe_user_id']}")
    print(f"target_enroll_image    : {result['target_enroll_image_path']}")
    print(f"probe_image            : {result['probe_image_path']}")
    print(f"key_mode               : {result['key_mode']}")
    print(f"key_owner_user_id      : {result['key_owner_user_id']}")
    print(f"distance               : {result['distance']:.6f}")
    print(f"score                  : {result['score']:.6f}")
    if "threshold" in result:
        print(f"threshold              : {result['threshold']:.6f}")
        print(f"accept                 : {result['accept']}")
    print("================================================")


# ============================================================
# 6. 主函数 / CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Run one CTM authentication trial.")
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
        default=MAIN_G,
        help=f"随机选位长度 G，默认 MAIN_G={MAIN_G}"
    )
    parser.add_argument(
        "--record-id",
        type=int,
        default=None,
        help="协议中的 record_id；不填则默认取第一条"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="可选；如果提供，则输出 accept/reject"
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
        record_id=args.record_id,
        threshold=args.threshold
    )

    print_auth_result(result)

    if args.save_path is not None:
        save_auth_result(result, args.save_path)
        print(f"\n📝 认证结果已保存到: {args.save_path}")


# ============================================================
# 7. 自检
# ============================================================
if __name__ == "__main__":
    main()
