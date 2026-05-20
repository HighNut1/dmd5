import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import sys
import re
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

# ============================================================
# 0. 路径配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent
EA_CTM_DIR = BIO_ROOT / "models" / "EA_CTM"

sys.path.append(str(EA_CTM_DIR))

from ctm_matcher import compute_roc_eer_threshold

# ============================================================
# 1. 基本配置
# ============================================================
DEFAULT_MODEL_WEIGHTS = BIO_ROOT / "checkpoints" / "no_binarization" / "no_binarization_v1_best.pth"
DEFAULT_TEST_DIR = BIO_ROOT / "data" / "processed" / "FVC2004core" / "test"
DEFAULT_RESULT_DIR = BIO_ROOT / "results" / "no_binarization_eval"

FILENAME_PATTERN = re.compile(r"^(\d+)_(\d+)\.bmp$", re.IGNORECASE)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate no-binarization baseline checkpoint.")
    parser.add_argument("--model-weights", type=Path, default=DEFAULT_MODEL_WEIGHTS)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULT_DIR)
    return parser.parse_args()


# ============================================================
# 2. 对照组网络定义
# ============================================================
class RawFeatureNet(nn.Module):
    def __init__(self, num_classes: int, hash_bit: int = 1024, pretrained: bool = False):
        super().__init__()
        print("⏳ 正在加载 ResNet-34 骨干网络...")
        resnet = models.resnet34(weights="DEFAULT" if pretrained else None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        in_features = resnet.fc.in_features
        self.projector = nn.Linear(in_features, hash_bit)
        self.classifier = nn.Linear(hash_bit, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        embedding = self.projector(features)
        logits = self.classifier(embedding)
        return embedding, logits


# ============================================================
# 3. 工具函数
# ============================================================
def set_seed(seed: int = 42):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(obj, save_path: Path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def build_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def infer_model_shape_from_state_dict(state_dict):
    classifier_weight = state_dict.get("classifier.weight")
    projector_weight = state_dict.get("projector.weight")

    if classifier_weight is None or projector_weight is None:
        raise KeyError("checkpoint 缺少 projector/classifier 权重，无法推断模型维度")

    num_classes = int(classifier_weight.shape[0])
    hash_bit = int(projector_weight.shape[0])
    return num_classes, hash_bit


def load_model(model_weights: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_weights, map_location=device, weights_only=True)
    state_dict = checkpoint["model_state_dict"]
    num_classes, hash_bit = infer_model_shape_from_state_dict(state_dict)

    model = RawFeatureNet(
        num_classes=num_classes,
        hash_bit=hash_bit,
        pretrained=False,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, device


def scan_test_images(test_dir: Path):
    grouped = defaultdict(list)

    for path in sorted(test_dir.glob("*.bmp")):
        m = FILENAME_PATTERN.match(path.name)
        if not m:
            continue

        user_id = m.group(1)
        impression_id = int(m.group(2))
        grouped[user_id].append({
            "image_path": str(path),
            "impression_id": impression_id,
        })

    for user_id in grouped:
        grouped[user_id] = sorted(grouped[user_id], key=lambda x: x["impression_id"])

    return dict(grouped)


def extract_embedding_from_image_path(image_path: str, model, transform, device) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding, _ = model(tensor)

    return embedding.squeeze(0).detach().cpu().numpy().astype(np.float32)


def extract_all_embeddings(grouped, model, transform, device):
    embedding_map = {}
    records = []

    print("🧬 正在提取全部测试图像的连续 1024 维表征...")

    all_items = []
    for user_id in sorted(grouped.keys()):
        for item in grouped[user_id]:
            all_items.append((user_id, item["image_path"], item["impression_id"]))

    for user_id, image_path, impression_id in tqdm(all_items, desc="Extract embeddings"):
        embedding = extract_embedding_from_image_path(
            image_path=image_path,
            model=model,
            transform=transform,
            device=device,
        )

        embedding_map[image_path] = embedding
        records.append({
            "user_id": user_id,
            "image_path": image_path,
            "impression_id": impression_id,
            "embedding": embedding,
        })

    return embedding_map, records


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 1.0
    cosine_sim = float(np.dot(a, b) / denom)
    cosine_sim = max(min(cosine_sim, 1.0), -1.0)
    return float(1.0 - cosine_sim)


def normalized_euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) + np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.linalg.norm(a - b) / denom)


def summarize_distances(distances: np.ndarray):
    distances = np.asarray(distances, dtype=np.float32)
    return {
        "mean": float(np.mean(distances)),
        "std": float(np.std(distances)),
        "min": float(np.min(distances)),
        "max": float(np.max(distances)),
        "median": float(np.median(distances)),
        "num": int(len(distances)),
    }


def evaluate_metric(records, distance_fn, metric_name: str):
    genuine = []
    impostor = []

    print(f"\n================ 评估连续表征 | {metric_name} ================")

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            d = distance_fn(records[i]["embedding"], records[j]["embedding"])
            if records[i]["user_id"] == records[j]["user_id"]:
                genuine.append(d)
            else:
                impostor.append(d)

    genuine = np.asarray(genuine, dtype=np.float32)
    impostor = np.asarray(impostor, dtype=np.float32)
    roc_info = compute_roc_eer_threshold(genuine, impostor)

    return {
        "metric": metric_name,
        "genuine": summarize_distances(genuine),
        "impostor": summarize_distances(impostor),
        "eer": float(roc_info["eer"]),
        "auc": float(roc_info["roc_auc"]),
        "eer_threshold": float(roc_info["eer_distance_threshold"]),
    }


def main():
    args = parse_args()
    set_seed(42)

    args.results_dir.mkdir(parents=True, exist_ok=True)

    print(f"🧪 评估模型: {args.model_weights}")
    print(f"📂 测试集目录: {args.test_dir}")
    print(f"📁 输出目录: {args.results_dir}")

    grouped = scan_test_images(args.test_dir)
    if not grouped:
        raise RuntimeError(f"在测试目录下没有找到合法 bmp 文件: {args.test_dir}")

    total_images = sum(len(v) for v in grouped.values())
    print(f"✅ 测试用户数: {len(grouped)}")
    print(f"✅ 测试图像数: {total_images}")

    model, device = load_model(args.model_weights)
    transform = build_transform()
    _, records = extract_all_embeddings(grouped, model, transform, device)

    cosine_result = evaluate_metric(records, cosine_distance, "cosine_distance")
    euclidean_result = evaluate_metric(records, normalized_euclidean_distance, "normalized_euclidean_distance")

    summary = {
        "experiment": "no_binarization_eval",
        "model_weights": str(args.model_weights),
        "test_dir": str(args.test_dir),
        "num_users": int(len(grouped)),
        "num_images": int(total_images),
        "cosine": cosine_result,
        "normalized_euclidean": euclidean_result,
        "note": "该对照组不经过 tanh/beta/sign，不构建二值码，也不进行 CTM 评估。",
    }

    save_path = args.results_dir / "no_binarization_summary.json"
    save_json(summary, save_path)

    print("\n🎉 对照组评估完成！")
    print(f"📄 结果已保存: {save_path}")
    print(f"📌 Cosine   | EER={cosine_result['eer']:.4f}, AUC={cosine_result['auc']:.4f}")
    print(f"📌 Euclidean| EER={euclidean_result['eer']:.4f}, AUC={euclidean_result['auc']:.4f}")


if __name__ == "__main__":
    main()
