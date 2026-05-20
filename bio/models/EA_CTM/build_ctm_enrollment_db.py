import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import re
import json
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# ============================================================
# 0. 导入 EA_CTM 配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parents[1]   # .../bio
sys.path.append(str(CURRENT_DIR))

import config as cfg

# 兼容：如果 config.py 里没写这些，就用默认值
HASH_BIT = getattr(cfg, "HASH_BIT", 1024)
MAIN_G = getattr(cfg, "MAIN_G", 512)
REF_G = getattr(cfg, "REF_G", 768)
G_LIST = getattr(cfg, "G_LIST", [MAIN_G, REF_G])
ENROLL_INDEX = getattr(cfg, "ENROLL_INDEX", 0)
MASTER_SEED = getattr(cfg, "MASTER_SEED", 42)

MODEL_WEIGHTS = getattr(
    cfg,
    "MODEL_WEIGHTS",
    str(BIO_ROOT / "checkpoints" / "best_hashing_model.pth")
)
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
# 1. 导入现有项目模块
# ============================================================
sys.path.append(str(BIO_ROOT / "dataProject"))
sys.path.append(str(BIO_ROOT / "models" / "backbone" / "resnet34"))
sys.path.append(str(BIO_ROOT / "models"))

from dataset import get_dataloaders  # noqa
from model import FingerprintHashNet  # noqa
from random_bit_selection import (  # noqa
    generate_user_keys,
    apply_user_keys_to_codes,
    save_user_keys,
)

# ============================================================
# 2. 工具函数
# ============================================================
FILENAME_PATTERN = re.compile(r"^(\d+)_(\d+)\.bmp$", re.IGNORECASE)


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_transform():
    """
    与当前 dataset.py 保持一致：
    - 读取灰度图后转 RGB
    - ToTensor
    - ImageNet Normalize
    """
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def collect_test_images(test_dir: str):
    """
    扫描测试集目录，按 finger_id 分组并按 impression 排序。

    返回：
        grouped = {
            "001": [("/path/001_1.bmp", 1), ("/path/001_2.bmp", 2), ...],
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
        grouped[finger_id].append((str(path), impression_id))

    for finger_id in grouped:
        grouped[finger_id] = sorted(grouped[finger_id], key=lambda x: x[1])

    return dict(grouped)


def select_enrollment_samples(grouped, enroll_index=0):
    """
    每个 finger_id 固定选第 enroll_index 张图做 enrollment。

    返回：
        enrollment_records = [
            {"user_id": "001", "image_path": ".../001_1.bmp", "impression_id": 1},
            ...
        ]
    """
    enrollment_records = []

    for finger_id in sorted(grouped.keys()):
        samples = grouped[finger_id]
        if len(samples) <= enroll_index:
            raise ValueError(
                f"用户 {finger_id} 的样本数不足，无法选择第 {enroll_index + 1} 张做 enrollment"
            )

        image_path, impression_id = samples[enroll_index]
        enrollment_records.append({
            "user_id": finger_id,
            "image_path": image_path,
            "impression_id": impression_id,
        })

    return enrollment_records


def load_model(device):
    """
    加载当前训练好的 DFB 前端。
    直接从 checkpoint 推断 classifier 形状，避免受数据划分类别数变化影响。
    """
    if not os.path.exists(MODEL_WEIGHTS):
        raise FileNotFoundError(f"找不到模型权重: {MODEL_WEIGHTS}")

    checkpoint = torch.load(MODEL_WEIGHTS, map_location=device, weights_only=True)
    state_dict = checkpoint["model_state_dict"]
    classifier_weight = state_dict.get("classifier.weight")
    if classifier_weight is None:
        raise KeyError("checkpoint 缺少 classifier.weight，无法推断模型形状")

    num_classes = int(classifier_weight.shape[0])
    hash_bit = int(classifier_weight.shape[1])

    model = FingerprintHashNet(
        num_classes=num_classes,
        hash_bit=hash_bit,
        pretrained=False
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def extract_binary_code(image_path: str, model, transform, device, beta_eval=50.0):
    """
    单张图像 -> 1024-bit 二值码 {-1, 1}
    """
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        continuous_h, _ = model(tensor, beta=beta_eval)
        binary_h = torch.sign(continuous_h)
        binary_h[binary_h == 0] = 1

    return binary_h.squeeze(0).cpu().numpy().astype(np.int32)


def save_enrollment_db_npz(
    save_path: Path,
    user_ids,
    image_paths,
    impression_ids,
    binary_codes,
    templates,
):
    """
    保存 enrollment 数据库。
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        save_path,
        user_ids=np.array(user_ids),
        image_paths=np.array(image_paths),
        impression_ids=np.array(impression_ids, dtype=np.int32),
        binary_codes=np.array(binary_codes, dtype=np.int32),
        templates=np.array(templates, dtype=np.int32),
    )


# ============================================================
# 3. 主流程
# ============================================================
def build_enrollment_db_for_g(enrollment_records, binary_codes, select_bits):
    """
    对某个 G 构建一套 enrollment DB。
    """
    user_ids = [item["user_id"] for item in enrollment_records]
    image_paths = [item["image_path"] for item in enrollment_records]
    impression_ids = [item["impression_id"] for item in enrollment_records]

    user_keys = generate_user_keys(
        user_ids=user_ids,
        total_bits=HASH_BIT,
        select_bits=select_bits,
        master_seed=MASTER_SEED,
        sort_indices=True,
    )

    templates = apply_user_keys_to_codes(
        codes=binary_codes,
        labels=user_ids,
        user_keys=user_keys,
    ).astype(np.int32)

    key_save_path = EA_RESULTS_DIR / f"enrollment_keys_G{select_bits}.json"
    save_user_keys(user_keys, key_save_path)

    db_save_path = EA_RESULTS_DIR / f"enrollment_db_G{select_bits}.npz"
    save_enrollment_db_npz(
        save_path=db_save_path,
        user_ids=user_ids,
        image_paths=image_paths,
        impression_ids=impression_ids,
        binary_codes=binary_codes,
        templates=templates,
    )

    summary = {
        "hash_bit": HASH_BIT,
        "select_bits_G": int(select_bits),
        "num_users": int(len(user_ids)),
        "enroll_index": int(ENROLL_INDEX),
        "test_dir": TEST_DIR,
        "model_weights": MODEL_WEIGHTS,
        "key_path": str(key_save_path),
        "db_path": str(db_save_path),
        "template_shape": list(templates.shape),
        "binary_code_shape": list(np.array(binary_codes).shape),
    }

    summary_save_path = EA_RESULTS_DIR / f"enrollment_summary_G{select_bits}.json"
    with open(summary_save_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return {
        "g": select_bits,
        "key_path": str(key_save_path),
        "db_path": str(db_save_path),
        "summary_path": str(summary_save_path),
        "num_users": len(user_ids),
    }


def main(selected_g_list=None):
    set_seed(MASTER_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 当前设备: {device}")
    print(f"📂 测试集目录: {TEST_DIR}")
    print(f"🧠 模型权重: {MODEL_WEIGHTS}")
    print(f"📦 输出目录: {EA_RESULTS_DIR}")

    print("\n[1/5] 扫描测试集并按 finger_id 分组...")
    grouped = collect_test_images(TEST_DIR)
    print(f"✅ 共发现 {len(grouped)} 个测试用户")

    print("\n[2/5] 按协议选择 enrollment 样本...")
    enrollment_records = select_enrollment_samples(
        grouped,
        enroll_index=ENROLL_INDEX
    )
    print(f"✅ 已固定每个用户第 {ENROLL_INDEX + 1} 张图作为 enrollment")
    print(f"✅ enrollment 用户数: {len(enrollment_records)}")

    preview_count = min(10, len(enrollment_records))
    print("\nEnrollment 样本预览:")
    for item in enrollment_records[:preview_count]:
        print(
            f"  user={item['user_id']} | "
            f"impression={item['impression_id']} | "
            f"{Path(item['image_path']).name}"
        )

    print("\n[3/5] 加载模型...")
    model = load_model(device)
    transform = build_transform()
    print("✅ 模型加载完成")

    print("\n[4/5] 提取 enrollment 1024-bit 二值码...")
    binary_codes = []
    for item in tqdm(enrollment_records, desc="Extract enrollment codes"):
        h = extract_binary_code(
            image_path=item["image_path"],
            model=model,
            transform=transform,
            device=device,
            beta_eval=50.0,
        )
        binary_codes.append(h)

    binary_codes = np.array(binary_codes, dtype=np.int32)
    print(f"✅ enrollment 二值码形状: {binary_codes.shape}")

    print("\n[5/5] 构建 enrollment DB...")
    if selected_g_list is None:
        selected_g_list = G_LIST

    results = []
    for g in selected_g_list:
        print(f"\n--- 正在构建 G={g} 的 enrollment DB ---")
        result = build_enrollment_db_for_g(
            enrollment_records=enrollment_records,
            binary_codes=binary_codes,
            select_bits=g,
        )
        results.append(result)
        print(f"✅ G={g} 完成")
        print(f"   key: {result['key_path']}")
        print(f"   db : {result['db_path']}")

    overall_summary = {
        "hash_bit": HASH_BIT,
        "enroll_index": ENROLL_INDEX,
        "test_dir": TEST_DIR,
        "model_weights": MODEL_WEIGHTS,
        "g_list": selected_g_list,
        "num_users": len(enrollment_records),
        "results": results,
    }
    overall_summary_path = EA_RESULTS_DIR / "enrollment_overall_summary.json"
    with open(overall_summary_path, "w", encoding="utf-8") as f:
        json.dump(overall_summary, f, indent=2, ensure_ascii=False)

    print("\n🎉 Enrollment DB 构建完成！")
    print(f"📝 总汇总文件: {overall_summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build CTM enrollment database.")
    parser.add_argument(
        "--g",
        type=int,
        nargs="*",
        default=None,
        help="指定要构建的 G，例如: --g 512 768；不写则默认使用 config.G_LIST",
    )
    args = parser.parse_args()

    if args.g is not None and len(args.g) > 0:
        main(selected_g_list=args.g)
    else:
        main(selected_g_list=None)
