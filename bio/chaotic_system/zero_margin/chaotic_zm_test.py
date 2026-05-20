import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import re
import json
import importlib.util
from pathlib import Path
from collections import defaultdict
from typing import Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm


# ============================================================
# 0. 路径配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent                  # .../bio/chaotic_system/zero_margin
CHAOTIC_ROOT = CURRENT_DIR.parent                             # .../bio/chaotic_system
BASE_DIR = CHAOTIC_ROOT / "base"                              # .../bio/chaotic_system/base
BIO_ROOT = CHAOTIC_ROOT.parent                                # .../bio

EA_CTM_DIR = BIO_ROOT / "models" / "EA_CTM"
MODELS_DIR = BIO_ROOT / "models"

FILENAME_PATTERN = re.compile(r"^(\d+)_(\d+)\.bmp$", re.IGNORECASE)


# ============================================================
# 1. 通用：按文件路径显式导入
# ============================================================
def import_from_file(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create spec for {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ============================================================
# 2. 显式导入 zero_margin 自己的配置与模型，避免 config 冲突
# ============================================================
local_config = import_from_file("chaotic_zm_config", CURRENT_DIR / "config.py")
local_model = import_from_file("chaotic_zm_model_mod", CURRENT_DIR / "chaotic_zm_model.py")
base_chaos = import_from_file("chaotic_base_chaos_mod", BASE_DIR / "chaos_utils.py")

EXPERIMENT_NAME = local_config.EXPERIMENT_NAME
CHECKPOINT_DIR = local_config.CHECKPOINT_DIR
RESULT_DIR = local_config.RESULT_DIR
TEST_DIR = Path(local_config.TEST_DIR)
HASH_BIT = int(local_config.HASH_BIT)
MASTER_SEED = int(local_config.MASTER_SEED)
G_LIST = list(local_config.G_LIST)
TAU_MODE = str(local_config.TAU_MODE)
CHAOS_TYPE = str(local_config.CHAOS_TYPE)
CHAOS_R = float(local_config.CHAOS_R)
CHAOS_DISCARD = int(local_config.CHAOS_DISCARD)
TAU_LAMBDA = float(local_config.TAU_LAMBDA)
GLOBAL_CHAOS_SEED = float(local_config.GLOBAL_CHAOS_SEED)

FingerprintHashNet = local_model.FingerprintHashNet
build_tau_vector = base_chaos.build_tau_vector
summarize_array = base_chaos.summarize_array


# ============================================================
# 3. 再处理 EA_CTM 相关模块
# ============================================================
def resolve_file(filename: str) -> Path:
    candidates = [
        EA_CTM_DIR / filename,
        MODELS_DIR / filename,
        CURRENT_DIR / filename,
    ]
    for p in candidates:
        if p.exists():
            return p

    matches = list(BIO_ROOT.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Cannot find {filename} under {BIO_ROOT}")
    return matches[0]


ctm_matcher_mod = import_from_file("ctm_matcher_mod", resolve_file("ctm_matcher.py"))
compute_roc_eer_threshold = ctm_matcher_mod.compute_roc_eer_threshold

rbs_mod = import_from_file("random_bit_selection_mod", resolve_file("random_bit_selection.py"))
generate_user_key = rbs_mod.generate_user_key
apply_key_to_code = rbs_mod.apply_key_to_code


# ============================================================
# 4. 基本配置
# ============================================================
DEFAULT_MODEL_WEIGHTS = CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_best.pth"
DEFAULT_RESULT_DIR = RESULT_DIR
DEFAULT_TEST_DIR = TEST_DIR


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate chaotic zero-margin checkpoint.")
    parser.add_argument("--model-weights", type=Path, default=DEFAULT_MODEL_WEIGHTS)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULT_DIR)
    return parser.parse_args()


# ============================================================
# 5. 工具函数
# ============================================================
def save_json(obj, save_path: Path):
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def strip_module_prefix(state_dict: dict) -> dict:
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            cleaned[k[len("module."):]] = v
        else:
            cleaned[k] = v
    return cleaned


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


def normalized_hamming_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.int32)
    b = np.asarray(b, dtype=np.int32)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float(np.mean(a != b))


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


def infer_model_shape_from_state_dict(state_dict: dict) -> Tuple[int, int]:
    if "classifier.weight" not in state_dict:
        raise KeyError("Cannot infer model shape: missing 'classifier.weight'")

    classifier_weight = state_dict["classifier.weight"]
    num_classes = int(classifier_weight.shape[0])
    hash_bit = int(classifier_weight.shape[1])
    return num_classes, hash_bit


# ============================================================
# 6. 图像预处理
# ============================================================
def build_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


# ============================================================
# 7. 加载模型
# ============================================================
def load_chaotic_zm_model(
    model_weights: str = str(DEFAULT_MODEL_WEIGHTS),
    device: Optional[torch.device] = None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(model_weights, map_location=device)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    state_dict = strip_module_prefix(state_dict)

    num_classes, hash_bit = infer_model_shape_from_state_dict(state_dict)

    model = FingerprintHashNet(
        num_classes=num_classes,
        hash_bit=hash_bit,
        pretrained=False,
    ).to(device)

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    eval_beta = float(ckpt.get("beta", 50.0))

    print("✅ 成功加载 chaotic_zm model 权重")
    print(f"   model_weights : {model_weights}")
    print(f"   num_classes   : {num_classes}")
    print(f"   hash_bit      : {hash_bit}")
    print(f"   eval_beta     : {eval_beta}")
    print(f"   device        : {device}")

    return model, device, eval_beta


# ============================================================
# 8. 构造测试阶段 tau
# ============================================================
def build_eval_tau_tensor(user_id: str, device: torch.device) -> Optional[torch.Tensor]:
    if abs(TAU_LAMBDA) < 1e-12:
        return None

    if TAU_MODE == "global":
        tau_np = build_tau_vector(
            length=HASH_BIT,
            mode="global",
            chaos_type=CHAOS_TYPE,
            lambda_scale=TAU_LAMBDA,
            global_seed=GLOBAL_CHAOS_SEED,
            chaos_r=CHAOS_R,
            discard=CHAOS_DISCARD,
            dtype=np.float32,
        )

    elif TAU_MODE == "user":
        tau_np = build_tau_vector(
            length=HASH_BIT,
            mode="user",
            chaos_type=CHAOS_TYPE,
            lambda_scale=TAU_LAMBDA,
            user_id=str(user_id),
            chaos_r=CHAOS_R,
            discard=CHAOS_DISCARD,
            dtype=np.float32,
        )

    elif TAU_MODE == "user_version":
        tau_np = build_tau_vector(
            length=HASH_BIT,
            mode="user_version",
            chaos_type=CHAOS_TYPE,
            lambda_scale=TAU_LAMBDA,
            user_id=str(user_id),
            version_id=EXPERIMENT_NAME,
            chaos_r=CHAOS_R,
            discard=CHAOS_DISCARD,
            dtype=np.float32,
        )

    else:
        raise ValueError(f"Unsupported TAU_MODE: {TAU_MODE}")

    return torch.tensor(tau_np, dtype=torch.float32, device=device).unsqueeze(0)


# ============================================================
# 9. 单张图像提取二值码
# ============================================================
def extract_binary_code_from_image_path(
    image_path: str,
    model: FingerprintHashNet,
    transform,
    device: torch.device,
    eval_beta: float,
):
    image_name = Path(image_path).name
    m = FILENAME_PATTERN.match(image_name)
    if m is None:
        raise ValueError(f"Invalid filename format: {image_name}")

    user_id = m.group(1)

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    tau_tensor = build_eval_tau_tensor(user_id=user_id, device=device)

    with torch.no_grad():
        _, hash_code, _ = model(
            image_tensor,
            beta=eval_beta,
            chaotic_tau=tau_tensor,
            return_prebinary=True,
        )

    binary_code = (hash_code.squeeze(0) >= 0).to(torch.int32).cpu().numpy()
    return binary_code


# ============================================================
# 10. 提取全部测试图像的 1024-bit 二值码
# ============================================================
def extract_all_binary_codes(grouped, model, transform, device, eval_beta: float):
    code_map = {}
    records = []

    print("🧬 正在提取全部测试图像的 1024-bit 二值码...")

    all_items = []
    for user_id in sorted(grouped.keys()):
        for item in grouped[user_id]:
            all_items.append((user_id, item["image_path"], item["impression_id"]))

    for user_id, image_path, impression_id in tqdm(all_items, desc="Extract codes"):
        code = extract_binary_code_from_image_path(
            image_path=image_path,
            model=model,
            transform=transform,
            device=device,
            eval_beta=eval_beta,
        )
        code = np.asarray(code, dtype=np.int32)

        code_map[image_path] = code
        records.append({
            "user_id": user_id,
            "image_path": image_path,
            "impression_id": impression_id,
            "binary_code": code,
        })

    return code_map, records


# ============================================================
# 11. 原始 1024-bit 哈希评估
# ============================================================
def evaluate_raw_hash(records):
    genuine = []
    impostor = []

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            d = normalized_hamming_distance(records[i]["binary_code"], records[j]["binary_code"])
            if records[i]["user_id"] == records[j]["user_id"]:
                genuine.append(d)
            else:
                impostor.append(d)

    genuine = np.asarray(genuine, dtype=np.float32)
    impostor = np.asarray(impostor, dtype=np.float32)

    roc_info = compute_roc_eer_threshold(genuine, impostor)

    return {
        "genuine": summarize_distances(genuine),
        "impostor": summarize_distances(impostor),
        "eer": float(roc_info["eer"]),
        "auc": float(roc_info["roc_auc"]),
        "eer_threshold": float(roc_info["eer_distance_threshold"]),
    }


# ============================================================
# 12. CTM 评估
# ============================================================
def build_ctm_templates(code_map, grouped, g):
    enrollment_templates = {}
    genuine_distances = []
    unknown_key_distances = []
    stolen_key_distances = []

    user_ids = sorted(grouped.keys())

    enrollment_keys = {
        uid: generate_user_key(
            user_id=uid,
            total_bits=HASH_BIT,
            select_bits=g,
            master_seed=MASTER_SEED,
            sort_indices=True,
        ).astype(np.int64)
        for uid in user_ids
    }

    for uid in user_ids:
        enroll_path = grouped[uid][0]["image_path"]
        enroll_code = code_map[enroll_path]
        enroll_template = apply_key_to_code(enroll_code, enrollment_keys[uid])
        enrollment_templates[uid] = np.asarray(enroll_template, dtype=np.int32)

    print(f"\n================ 评估 CTM | G={g} ================")

    print("📌 genuine ...")
    for uid in tqdm(user_ids, desc=f"Genuine G={g}"):
        enroll_template = enrollment_templates[uid]
        user_key = enrollment_keys[uid]

        for item in grouped[uid][1:]:
            probe_code = code_map[item["image_path"]]
            probe_template = apply_key_to_code(probe_code, user_key)
            d = normalized_hamming_distance(enroll_template, probe_template)
            genuine_distances.append(d)

    print("📌 unknown key ...")
    for target_uid in tqdm(user_ids, desc=f"UnknownKey G={g}"):
        enroll_template = enrollment_templates[target_uid]

        for attacker_uid in user_ids:
            if attacker_uid == target_uid:
                continue

            for item in grouped[attacker_uid][1:]:
                fake_uid = f"UNKNOWNKEY::{target_uid}::{attacker_uid}::{item['impression_id']}"
                fake_key = generate_user_key(
                    user_id=fake_uid,
                    total_bits=HASH_BIT,
                    select_bits=g,
                    master_seed=MASTER_SEED,
                    sort_indices=True,
                ).astype(np.int64)

                probe_code = code_map[item["image_path"]]
                probe_template = apply_key_to_code(probe_code, fake_key)
                d = normalized_hamming_distance(enroll_template, probe_template)
                unknown_key_distances.append(d)

    print("📌 stolen key ...")
    for target_uid in tqdm(user_ids, desc=f"StolenKey G={g}"):
        enroll_template = enrollment_templates[target_uid]
        stolen_key = enrollment_keys[target_uid]

        for attacker_uid in user_ids:
            if attacker_uid == target_uid:
                continue

            for item in grouped[attacker_uid][1:]:
                probe_code = code_map[item["image_path"]]
                probe_template = apply_key_to_code(probe_code, stolen_key)
                d = normalized_hamming_distance(enroll_template, probe_template)
                stolen_key_distances.append(d)

    genuine_distances = np.asarray(genuine_distances, dtype=np.float32)
    unknown_key_distances = np.asarray(unknown_key_distances, dtype=np.float32)
    stolen_key_distances = np.asarray(stolen_key_distances, dtype=np.float32)

    roc_unknown = compute_roc_eer_threshold(genuine_distances, unknown_key_distances)
    roc_stolen = compute_roc_eer_threshold(genuine_distances, stolen_key_distances)

    return {
        "genuine": summarize_distances(genuine_distances),
        "unknown_key": summarize_distances(unknown_key_distances),
        "stolen_key": summarize_distances(stolen_key_distances),
        "genuine_vs_unknown_key": {
            "eer": float(roc_unknown["eer"]),
            "auc": float(roc_unknown["roc_auc"]),
            "eer_threshold": float(roc_unknown["eer_distance_threshold"]),
        },
        "genuine_vs_stolen_key": {
            "eer": float(roc_stolen["eer"]),
            "auc": float(roc_stolen["roc_auc"]),
            "eer_threshold": float(roc_stolen["eer_distance_threshold"]),
        },
    }


# ============================================================
# 13. 主流程
# ============================================================
def main(model_weights: Path, test_dir: Path, results_dir: Path):
    results_dir.mkdir(parents=True, exist_ok=True)
    print("🚀 开始评估 chaotic zero-margin 模型")
    print(f"📂 TEST_DIR       : {test_dir}")
    print(f"🧠 MODEL_WEIGHTS  : {model_weights}")
    print(f"📦 RESULT_DIR     : {results_dir}")
    print(f"📌 TAU_MODE       : {TAU_MODE}")
    print(f"📌 CHAOS_TYPE     : {CHAOS_TYPE}")
    print(f"📌 TAU_LAMBDA     : {TAU_LAMBDA}")

    grouped = scan_test_images(test_dir)
    print(f"✅ 测试用户数: {len(grouped)}")

    model, device, eval_beta = load_chaotic_zm_model(model_weights=str(model_weights))
    transform = build_transform()

    preview_uid = sorted(grouped.keys())[0]
    tau_preview = build_eval_tau_tensor(user_id=preview_uid, device=device)
    if tau_preview is not None:
        tau_stats = summarize_array(tau_preview.detach().cpu().numpy().reshape(-1))
        print("📈 测试阶段 tau 统计预览:")
        print(
            f"   mean={tau_stats['mean']:.6f}, std={tau_stats['std']:.6f}, "
            f"min={tau_stats['min']:.6f}, max={tau_stats['max']:.6f}, "
            f"median={tau_stats['median']:.6f}"
        )

    code_map, records = extract_all_binary_codes(
        grouped=grouped,
        model=model,
        transform=transform,
        device=device,
        eval_beta=eval_beta,
    )

    raw_result = evaluate_raw_hash(records)

    ctm_results = {}
    for g in G_LIST:
        ctm_results[f"G{g}"] = build_ctm_templates(code_map, grouped, g)

    final_result = {
        "model_weights": str(model_weights),
        "eval_beta": eval_beta,
        "tau_mode": TAU_MODE,
        "chaos_type": CHAOS_TYPE,
        "tau_lambda": TAU_LAMBDA,
        "raw_1024bit": raw_result,
        "ctm": ctm_results,
    }

    save_path = results_dir / f"{EXPERIMENT_NAME}_test_summary.json"
    save_json(final_result, save_path)

    print("\n================ 最终结果汇总 ================")
    print("【原始 1024-bit】")
    print(f"  genuine mean   : {raw_result['genuine']['mean']:.6f}")
    print(f"  impostor mean  : {raw_result['impostor']['mean']:.6f}")
    print(f"  EER            : {raw_result['eer']:.4%}")
    print(f"  AUC            : {raw_result['auc']:.4f}")
    print(f"  threshold      : {raw_result['eer_threshold']:.6f}")

    for g in G_LIST:
        r = ctm_results[f"G{g}"]
        print(f"\n【CTM | G={g}】")
        print(f"  genuine mean         : {r['genuine']['mean']:.6f}")
        print(f"  unknown key mean     : {r['unknown_key']['mean']:.6f}")
        print(f"  stolen key mean      : {r['stolen_key']['mean']:.6f}")
        print(f"  unknown key EER      : {r['genuine_vs_unknown_key']['eer']:.4%}")
        print(f"  unknown key AUC      : {r['genuine_vs_unknown_key']['auc']:.4f}")
        print(f"  unknown key thr      : {r['genuine_vs_unknown_key']['eer_threshold']:.6f}")
        print(f"  stolen key EER       : {r['genuine_vs_stolen_key']['eer']:.4%}")
        print(f"  stolen key AUC       : {r['genuine_vs_stolen_key']['auc']:.4f}")
        print(f"  stolen key thr       : {r['genuine_vs_stolen_key']['eer_threshold']:.6f}")

    print(f"\n📝 结果已保存到: {save_path}")
    print("🎉 测试完成。")


if __name__ == "__main__":
    args = parse_args()
    main(
        model_weights=args.model_weights,
        test_dir=args.test_dir,
        results_dir=args.results_dir,
    )
