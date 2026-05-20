import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import re
import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np

# ============================================================
# 0. 导入 EA_CTM 配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parents[1]   # .../bio
sys.path.append(str(CURRENT_DIR))

import config as cfg

HASH_BIT = getattr(cfg, "HASH_BIT", 1024)
MAIN_G = getattr(cfg, "MAIN_G", 512)
REF_G = getattr(cfg, "REF_G", 768)
G_LIST = getattr(cfg, "G_LIST", [MAIN_G, REF_G])

ENROLL_INDEX = getattr(cfg, "ENROLL_INDEX", 0)
PROBE_START_INDEX = getattr(cfg, "PROBE_START_INDEX", 1)

RESULTS_DIR = getattr(
    cfg,
    "RESULTS_DIR",
    str(BIO_ROOT / "results")
)
TEST_DIR = getattr(
    cfg,
    "TEST_DIR",
    str(BIO_ROOT / "data" / "processed" / "FVC2004core" / "test")
)

EA_RESULTS_DIR = Path(RESULTS_DIR) / "EA_CTM"
EA_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 1. 常量
# ============================================================
FILENAME_PATTERN = re.compile(r"^(\d+)_(\d+)\.bmp$", re.IGNORECASE)


# ============================================================
# 2. 工具函数
# ============================================================
def collect_test_images(test_dir: str):
    """
    扫描测试集目录，按 finger_id 分组并按 impression 排序。

    返回：
        grouped = {
            "001": [
                {"image_path": ".../001_1.bmp", "impression_id": 1},
                {"image_path": ".../001_2.bmp", "impression_id": 2},
                ...
            ],
            ...
        }
    """
    test_dir = Path(test_dir)
    if not test_dir.exists():
        raise FileNotFoundError(f"测试集目录不存在: {test_dir}")

    grouped = defaultdict(list)

    for path in sorted(test_dir.glob("*.bmp")):
        m = FILENAME_PATTERN.match(path.name)
        if not m:
            continue

        finger_id = m.group(1)
        impression_id = int(m.group(2))

        grouped[finger_id].append({
            "image_path": str(path),
            "impression_id": impression_id,
        })

    for finger_id in grouped:
        grouped[finger_id] = sorted(
            grouped[finger_id],
            key=lambda x: x["impression_id"]
        )

    return dict(grouped)


def load_enrollment_db(db_path: Path):
    """
    读取 enrollment_db_G*.npz

    返回：
        enrollment_map = {
            "001": {
                "user_id": "001",
                "image_path": ".../001_1.bmp",
                "impression_id": 1
            },
            ...
        }
    """
    if not db_path.exists():
        raise FileNotFoundError(f"找不到 enrollment DB: {db_path}")

    data = np.load(db_path, allow_pickle=True)

    user_ids = data["user_ids"]
    image_paths = data["image_paths"]
    impression_ids = data["impression_ids"]

    enrollment_map = {}
    for uid, img_path, imp_id in zip(user_ids, image_paths, impression_ids):
        uid = str(uid)
        enrollment_map[uid] = {
            "user_id": uid,
            "image_path": str(img_path),
            "impression_id": int(imp_id),
        }

    return enrollment_map


def validate_enrollment_protocol(grouped, enrollment_map):
    """
    验证 enrollment DB 是否符合“每个 finger_id 第 1 张图做 enrollment”。
    """
    for user_id in sorted(enrollment_map.keys()):
        if user_id not in grouped:
            raise ValueError(f"测试集分组里找不到 enrollment 用户: {user_id}")

        samples = grouped[user_id]
        if len(samples) <= ENROLL_INDEX:
            raise ValueError(
                f"用户 {user_id} 样本不足，无法验证第 {ENROLL_INDEX + 1} 张 enrollment 规则"
            )

        expected = samples[ENROLL_INDEX]
        actual = enrollment_map[user_id]

        expected_path = Path(expected["image_path"]).resolve()
        actual_path = Path(actual["image_path"]).resolve()

        if expected_path != actual_path:
            raise ValueError(
                f"用户 {user_id} 的 enrollment 图不符合协议："
                f"期望 {expected_path.name}，实际 {actual_path.name}"
            )


def build_probe_map(grouped, enrollment_map):
    """
    根据 enrollment_map，为每个用户构建 probe 样本集合。
    规则：除 enrollment 图外，其余样本均作为 probe。

    返回：
        probe_map = {
            "001": [
                {"image_path": ".../001_2.bmp", "impression_id": 2},
                ...
            ],
            ...
        }
    """
    probe_map = {}

    for user_id in sorted(grouped.keys()):
        if user_id not in enrollment_map:
            continue

        enroll_path = Path(enrollment_map[user_id]["image_path"]).resolve()

        probes = []
        for item in grouped[user_id]:
            item_path = Path(item["image_path"]).resolve()
            if item_path == enroll_path:
                continue
            probes.append({
                "image_path": str(item_path),
                "impression_id": int(item["impression_id"]),
            })

        probe_map[user_id] = probes

    return probe_map


def save_json(obj, save_path: Path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# ============================================================
# 3. 协议构建函数
# ============================================================
def build_genuine_protocol(enrollment_map, probe_map):
    """
    Genuine 场景：
    - target_user = probe_user
    - probe_key_owner = target_user
    """
    protocol = []
    record_id = 0

    for user_id in sorted(enrollment_map.keys()):
        enroll_info = enrollment_map[user_id]
        probes = probe_map[user_id]

        for probe in probes:
            protocol.append({
                "record_id": record_id,
                "scenario": "genuine",
                "is_genuine": 1,

                "target_user_id": user_id,
                "probe_user_id": user_id,

                "enroll_image_path": enroll_info["image_path"],
                "enroll_impression_id": enroll_info["impression_id"],

                "probe_image_path": probe["image_path"],
                "probe_impression_id": probe["impression_id"],

                "key_mode": "same_user_key",
                "key_owner_user_id": user_id,

                "notes": "genuine probe uses the enrolled user's own key"
            })
            record_id += 1

    return protocol


def build_unknown_key_protocol(enrollment_map, probe_map):
    """
    Unknown key 场景：
    - target_user != probe_user
    - 攻击者不知道目标用户 key
    - probe 端使用一把伪造随机 key
    """
    protocol = []
    record_id = 0
    user_ids = sorted(enrollment_map.keys())

    for target_user_id in user_ids:
        target_enroll_info = enrollment_map[target_user_id]

        for attacker_user_id in user_ids:
            if attacker_user_id == target_user_id:
                continue

            attacker_probes = probe_map[attacker_user_id]

            for probe in attacker_probes:
                fake_key_user_id = (
                    f"UNKNOWNKEY::{target_user_id}::"
                    f"{attacker_user_id}::"
                    f"{probe['impression_id']}"
                )

                protocol.append({
                    "record_id": record_id,
                    "scenario": "unknown_key",
                    "is_genuine": 0,

                    "target_user_id": target_user_id,
                    "probe_user_id": attacker_user_id,

                    "enroll_image_path": target_enroll_info["image_path"],
                    "enroll_impression_id": target_enroll_info["impression_id"],

                    "probe_image_path": probe["image_path"],
                    "probe_impression_id": probe["impression_id"],

                    "key_mode": "unknown_random_key",
                    "key_owner_user_id": fake_key_user_id,

                    "notes": "impostor uses own biometric with a synthesized random key"
                })
                record_id += 1

    return protocol


def build_stolen_key_protocol(enrollment_map, probe_map):
    """
    Stolen key 场景：
    - target_user != probe_user
    - 攻击者拿到了目标用户真实 key
    """
    protocol = []
    record_id = 0
    user_ids = sorted(enrollment_map.keys())

    for target_user_id in user_ids:
        target_enroll_info = enrollment_map[target_user_id]

        for attacker_user_id in user_ids:
            if attacker_user_id == target_user_id:
                continue

            attacker_probes = probe_map[attacker_user_id]

            for probe in attacker_probes:
                protocol.append({
                    "record_id": record_id,
                    "scenario": "stolen_key",
                    "is_genuine": 0,

                    "target_user_id": target_user_id,
                    "probe_user_id": attacker_user_id,

                    "enroll_image_path": target_enroll_info["image_path"],
                    "enroll_impression_id": target_enroll_info["impression_id"],

                    "probe_image_path": probe["image_path"],
                    "probe_impression_id": probe["impression_id"],

                    "key_mode": "stolen_target_key",
                    "key_owner_user_id": target_user_id,

                    "notes": "impostor uses own biometric with the target user's stolen key"
                })
                record_id += 1

    return protocol


# ============================================================
# 4. 主流程
# ============================================================
def main(selected_g_list=None):
    print(f"📂 测试集目录: {TEST_DIR}")
    print(f"📦 EA_CTM 输出目录: {EA_RESULTS_DIR}")

    print("\n[1/5] 扫描测试集并按 finger_id 分组...")
    grouped = collect_test_images(TEST_DIR)
    print(f"✅ 共发现 {len(grouped)} 个测试用户")

    if selected_g_list is None:
        selected_g_list = G_LIST

    # 这里用 MAIN_G 对应的 enrollment DB 来校验协议
    # 因为 enrollment 样本选择与 G 无关，任取一个已构建 DB 即可
    anchor_g = selected_g_list[0]
    anchor_db_path = EA_RESULTS_DIR / f"enrollment_db_G{anchor_g}.npz"

    print(f"\n[2/5] 读取 enrollment DB (G={anchor_g})...")
    enrollment_map = load_enrollment_db(anchor_db_path)
    print(f"✅ enrollment 用户数: {len(enrollment_map)}")

    print("\n[3/5] 校验 enrollment 协议...")
    validate_enrollment_protocol(grouped, enrollment_map)
    print(f"✅ 已确认每个用户第 {ENROLL_INDEX + 1} 张图作为 enrollment")

    print("\n[4/5] 构建 probe 样本集合...")
    probe_map = build_probe_map(grouped, enrollment_map)

    probe_stats = {}
    for user_id in sorted(probe_map.keys()):
        probe_stats[user_id] = len(probe_map[user_id])

    unique_probe_counts = sorted(set(probe_stats.values()))
    print(f"✅ 已构建 probe 集合")
    print(f"✅ 每个用户 probe 数量统计: {unique_probe_counts}")

    preview_users = list(sorted(probe_map.keys()))[:5]
    print("\nProbe 样本预览:")
    for user_id in preview_users:
        names = [Path(x["image_path"]).name for x in probe_map[user_id][:3]]
        print(f"  user={user_id} | probe_count={len(probe_map[user_id])} | sample={names}")

    print("\n[5/5] 生成三类协议文件...")

    genuine_protocol = build_genuine_protocol(enrollment_map, probe_map)
    unknown_key_protocol = build_unknown_key_protocol(enrollment_map, probe_map)
    stolen_key_protocol = build_stolen_key_protocol(enrollment_map, probe_map)

    genuine_path = EA_RESULTS_DIR / "protocol_genuine.json"
    unknown_key_path = EA_RESULTS_DIR / "protocol_unknown_key.json"
    stolen_key_path = EA_RESULTS_DIR / "protocol_stolen_key.json"

    save_json(genuine_protocol, genuine_path)
    save_json(unknown_key_protocol, unknown_key_path)
    save_json(stolen_key_protocol, stolen_key_path)

    overall_summary = {
        "hash_bit": HASH_BIT,
        "g_list": selected_g_list,
        "test_dir": TEST_DIR,
        "num_users": len(enrollment_map),
        "enroll_index": ENROLL_INDEX,
        "probe_start_index": PROBE_START_INDEX,
        "probe_count_per_user": {
            "min": int(min(probe_stats.values())),
            "max": int(max(probe_stats.values())),
            "mean": float(np.mean(list(probe_stats.values()))),
        },
        "protocol_counts": {
            "genuine": len(genuine_protocol),
            "unknown_key": len(unknown_key_protocol),
            "stolen_key": len(stolen_key_protocol),
        },
        "protocol_files": {
            "genuine": str(genuine_path),
            "unknown_key": str(unknown_key_path),
            "stolen_key": str(stolen_key_path),
        },
        "anchor_enrollment_db": str(anchor_db_path),
    }

    overall_summary_path = EA_RESULTS_DIR / "protocol_overall_summary.json"
    save_json(overall_summary, overall_summary_path)

    print("\n🎉 CTM 协议构建完成！")
    print(f"📝 Genuine 协议:     {genuine_path}")
    print(f"📝 Unknown key 协议: {unknown_key_path}")
    print(f"📝 Stolen key 协议:  {stolen_key_path}")
    print(f"📝 总汇总文件:       {overall_summary_path}")

    print("\n📌 协议数量统计：")
    print(f"  Genuine:     {len(genuine_protocol)}")
    print(f"  Unknown key: {len(unknown_key_protocol)}")
    print(f"  Stolen key:  {len(stolen_key_protocol)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build CTM evaluation protocols.")
    parser.add_argument(
        "--g",
        type=int,
        nargs="*",
        default=None,
        help="指定用于校验 enrollment DB 的 G，例如: --g 512 768；不写则默认使用 config.G_LIST",
    )
    args = parser.parse_args()

    if args.g is not None and len(args.g) > 0:
        main(selected_g_list=args.g)
    else:
        main(selected_g_list=None)
