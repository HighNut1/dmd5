import os
os.environ["OMP_NUM_THREADS"] = "1"

import re
import json
import time
import copy
import random
import importlib.util
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.optim as optim
from PIL import Image
from torchvision import transforms
from tqdm import tqdm


# ============================================================
# 0. 路径配置
# ============================================================
CURRENT_DIR = Path(__file__).resolve().parent                  # .../bio/chaotic_system/intra_consistency
CHAOTIC_ROOT = CURRENT_DIR.parent                             # .../bio/chaotic_system
BASE_DIR = CHAOTIC_ROOT / "base"                              # .../bio/chaotic_system/base
BIO_ROOT = CHAOTIC_ROOT.parent                                # .../bio

DATASET_DIR = BIO_ROOT / "dataProject"
EA_CTM_DIR = BIO_ROOT / "models" / "EA_CTM"
MODELS_DIR = BIO_ROOT / "models"

CHECKPOINT_DIR = CHAOTIC_ROOT / "checkpoints" / "a4_search"
RESULT_DIR = CHAOTIC_ROOT / "results" / "a4_search"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

FILENAME_PATTERN = re.compile(r"^(\d+)_(\d+)\.bmp$", re.IGNORECASE)
EXPERIMENT_NAME = "a4_search_v1"


# ============================================================
# 1. 显式导入模块，避免 config 冲突
# ============================================================
def import_from_file(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create spec for {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


local_config = import_from_file("chaotic_ic_config", CURRENT_DIR / "config.py")
local_model = import_from_file("chaotic_ic_model_mod", CURRENT_DIR / "chaotic_ic_model.py")
base_chaos = import_from_file("chaotic_base_chaos_mod", BASE_DIR / "chaos_utils.py")

FingerprintHashNet = local_model.FingerprintHashNet
ChaoticICLoss = local_model.ChaoticICLoss
build_tau_vector = base_chaos.build_tau_vector
summarize_array = base_chaos.summarize_array

# 数据加载
import sys
sys.path.insert(0, str(DATASET_DIR))
from dataset import get_dataloaders  # noqa: E402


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
# 2. 继承固定配置
# ============================================================
SEED = int(local_config.SEED)
HASH_BIT = int(local_config.HASH_BIT)
PRETRAINED = bool(local_config.PRETRAINED)

# 当前脚本固定 cand_03 那组混沌参数
USE_CHAOTIC_THRESHOLD = bool(local_config.USE_CHAOTIC_THRESHOLD)
TAU_MODE = str(local_config.TAU_MODE)
TAU_LAMBDA = float(local_config.TAU_LAMBDA)
CHAOS_TYPE = str(local_config.CHAOS_TYPE)
CHAOS_R = float(local_config.CHAOS_R)
CHAOS_DISCARD = int(local_config.CHAOS_DISCARD)
GLOBAL_CHAOS_SEED = float(local_config.GLOBAL_CHAOS_SEED)

# 训练基础参数
EPOCHS = 30          # 搜索先短跑；正式确认后可改回 50
BATCH_SIZE = int(local_config.BATCH_SIZE)
LEARNING_RATE = float(local_config.LEARNING_RATE)
WEIGHT_DECAY = float(local_config.WEIGHT_DECAY)

ALPHA_2 = float(local_config.ALPHA_2)
ALPHA_3 = float(local_config.ALPHA_3)

BETA_START = float(local_config.BETA_START)
BETA_END = float(local_config.BETA_END)

# 测试参数
TEST_DIR = Path(local_config.TEST_DIR)
MASTER_SEED = int(local_config.MASTER_SEED)
G_LIST = list(local_config.G_LIST)

# 搜索空间
SEARCH_ALPHA4_LIST = [0.0, 0.001, 0.002, 0.005, 0.01]

# 保存开关
SAVE_PER_ALPHA_CHECKPOINT = True
SAVE_PER_ALPHA_RESULT_JSON = True


# ============================================================
# 3. 工具函数
# ============================================================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_linear_beta(epoch: int, total_epochs: int, beta_start: float, beta_end: float) -> float:
    if total_epochs <= 1:
        return float(beta_end)
    ratio = (epoch - 1) / (total_epochs - 1)
    return float(beta_start + (beta_end - beta_start) * ratio)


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


def build_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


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


def summarize_history(history: List[dict]) -> dict:
    if not history:
        return {}
    best_total = min(x["total_loss"] for x in history)
    last = history[-1]
    return {
        "best_total_loss": float(best_total),
        "final_total_loss": float(last["total_loss"]),
        "final_e1": float(last["e1_semantic"]),
        "final_e2": float(last["e2_binary"]),
        "final_e3": float(last["e3_balance"]),
        "final_intra": float(last["l_intra"]),
        "final_hash_abs_mean": float(last["hash_abs_mean"]),
    }


# ============================================================
# 4. tau 构造
# ============================================================
def build_global_tau_tensor(device: torch.device) -> torch.Tensor:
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
    return torch.tensor(tau_np, dtype=torch.float32, device=device).unsqueeze(0)


def build_user_tau_tensor(finger_ids, device: torch.device) -> torch.Tensor:
    tau_list = []
    for finger_id in finger_ids:
        tau_np = build_tau_vector(
            length=HASH_BIT,
            mode="user",
            chaos_type=CHAOS_TYPE,
            lambda_scale=TAU_LAMBDA,
            user_id=str(finger_id),
            chaos_r=CHAOS_R,
            discard=CHAOS_DISCARD,
            dtype=np.float32,
        )
        tau_list.append(tau_np)

    return torch.tensor(np.stack(tau_list, axis=0), dtype=torch.float32, device=device)


def build_batch_tau(
    finger_ids,
    device: torch.device,
    cached_global_tau: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    if not USE_CHAOTIC_THRESHOLD:
        return None

    if TAU_MODE == "global":
        if cached_global_tau is None:
            raise ValueError("cached_global_tau is required when TAU_MODE='global'")
        return cached_global_tau

    if TAU_MODE == "user":
        return build_user_tau_tensor(finger_ids=finger_ids, device=device)

    raise ValueError(f"Unsupported TAU_MODE: {TAU_MODE}")


def build_eval_tau_tensor(user_id: str, device: torch.device) -> Optional[torch.Tensor]:
    if not USE_CHAOTIC_THRESHOLD or abs(TAU_LAMBDA) < 1e-12:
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
    else:
        raise ValueError(f"Unsupported TAU_MODE: {TAU_MODE}")

    return torch.tensor(tau_np, dtype=torch.float32, device=device).unsqueeze(0)


# ============================================================
# 5. 单个 alpha4 的训练
# ============================================================
def train_one_alpha4(
    alpha_4: float,
    train_loader,
    num_classes: int,
    device: torch.device,
) -> dict:
    set_seed(SEED)

    model = FingerprintHashNet(
        num_classes=num_classes,
        hash_bit=HASH_BIT,
        pretrained=PRETRAINED,
    ).to(device)

    criterion = ChaoticICLoss(
        alpha_2=ALPHA_2,
        alpha_3=ALPHA_3,
        alpha_4=alpha_4,
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_total_loss = float("inf")
    best_state = None
    best_epoch = -1
    history = []

    cached_global_tau = None
    if USE_CHAOTIC_THRESHOLD and TAU_MODE == "global":
        cached_global_tau = build_global_tau_tensor(device=device)

    for epoch in range(1, EPOCHS + 1):
        current_beta = get_linear_beta(
            epoch=epoch,
            total_epochs=EPOCHS,
            beta_start=BETA_START,
            beta_end=BETA_END,
        )

        model.train()

        running_total = 0.0
        running_e1 = 0.0
        running_e2 = 0.0
        running_e3 = 0.0
        running_intra = 0.0
        running_hash_abs_mean = 0.0

        for images, labels, finger_ids in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            tau_tensor = build_batch_tau(
                finger_ids=finger_ids,
                device=device,
                cached_global_tau=cached_global_tau,
            )

            optimizer.zero_grad()

            _, hash_code, logits = model(
                images,
                beta=current_beta,
                chaotic_tau=tau_tensor,
                return_prebinary=True,
            )

            total_loss, e1, e2, e3, l_intra = criterion(hash_code, logits, labels)

            total_loss.backward()
            optimizer.step()

            running_total += total_loss.item()
            running_e1 += e1.item()
            running_e2 += e2.item()
            running_e3 += e3.item()
            running_intra += l_intra.item()
            running_hash_abs_mean += torch.mean(torch.abs(hash_code)).item()

        avg_total = running_total / len(train_loader)
        avg_e1 = running_e1 / len(train_loader)
        avg_e2 = running_e2 / len(train_loader)
        avg_e3 = running_e3 / len(train_loader)
        avg_intra = running_intra / len(train_loader)
        avg_hash_abs_mean = running_hash_abs_mean / len(train_loader)

        history.append({
            "epoch": epoch,
            "beta": float(current_beta),
            "total_loss": float(avg_total),
            "e1_semantic": float(avg_e1),
            "e2_binary": float(avg_e2),
            "e3_balance": float(avg_e3),
            "l_intra": float(avg_intra),
            "hash_abs_mean": float(avg_hash_abs_mean),
        })

        if avg_total < best_total_loss:
            best_total_loss = avg_total
            best_epoch = epoch
            best_state = {
                "epoch": epoch,
                "beta": float(current_beta),
                "alpha_4": float(alpha_4),
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "optimizer_state_dict": copy.deepcopy(optimizer.state_dict()),
            }

    if best_state is None:
        raise RuntimeError("best_state is None after training")

    return {
        "best_state": best_state,
        "best_epoch": best_epoch,
        "history": history,
        "train_summary": summarize_history(history),
    }


# ============================================================
# 6. 单个 alpha4 的测试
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

    return (hash_code.squeeze(0) >= 0).to(torch.int32).cpu().numpy()


def extract_all_binary_codes(
    grouped,
    model,
    transform,
    device,
    eval_beta: float,
):
    code_map = {}
    records = []

    all_items = []
    for user_id in sorted(grouped.keys()):
        for item in grouped[user_id]:
            all_items.append((user_id, item["image_path"], item["impression_id"]))

    for user_id, image_path, impression_id in tqdm(all_items, desc="Extract codes", leave=False):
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

    for uid in user_ids:
        enroll_template = enrollment_templates[uid]
        user_key = enrollment_keys[uid]
        for item in grouped[uid][1:]:
            probe_code = code_map[item["image_path"]]
            probe_template = apply_key_to_code(probe_code, user_key)
            genuine_distances.append(normalized_hamming_distance(enroll_template, probe_template))

    for target_uid in user_ids:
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
                unknown_key_distances.append(normalized_hamming_distance(enroll_template, probe_template))

    for target_uid in user_ids:
        enroll_template = enrollment_templates[target_uid]
        stolen_key = enrollment_keys[target_uid]
        for attacker_uid in user_ids:
            if attacker_uid == target_uid:
                continue
            for item in grouped[attacker_uid][1:]:
                probe_code = code_map[item["image_path"]]
                probe_template = apply_key_to_code(probe_code, stolen_key)
                stolen_key_distances.append(normalized_hamming_distance(enroll_template, probe_template))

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


def evaluate_one_alpha4(
    best_state: dict,
    device: torch.device,
    num_classes: int,
):
    model = FingerprintHashNet(
        num_classes=num_classes,
        hash_bit=HASH_BIT,
        pretrained=False,
    ).to(device)

    model.load_state_dict(strip_module_prefix(best_state["model_state_dict"]), strict=True)
    model.eval()

    eval_beta = float(best_state["beta"])
    transform = build_transform()
    grouped = scan_test_images(TEST_DIR)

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

    return {
        "eval_beta": eval_beta,
        "raw_1024bit": raw_result,
        "ctm": ctm_results,
    }


# ============================================================
# 7. 排序分数
# ============================================================
def compute_score(result: dict) -> dict:
    raw_eer = result["test_result"]["raw_1024bit"]["eer"]

    g512 = result["test_result"]["ctm"]["G512"]
    g768 = result["test_result"]["ctm"]["G768"]

    stolen_512 = g512["genuine_vs_stolen_key"]["eer"]
    stolen_768 = g768["genuine_vs_stolen_key"]["eer"]
    unknown_512 = g512["genuine_vs_unknown_key"]["eer"]
    unknown_768 = g768["genuine_vs_unknown_key"]["eer"]

    mean_stolen = 0.5 * (stolen_512 + stolen_768)
    mean_unknown = 0.5 * (unknown_512 + unknown_768)

    # 这次更偏重“raw 改善但别把安全性丢太多”
    score = (
        1.2 * mean_stolen
        - 1.0 * raw_eer
        - 0.15 * mean_unknown
    )

    return {
        "score": float(score),
        "raw_eer": float(raw_eer),
        "mean_stolen_eer": float(mean_stolen),
        "mean_unknown_eer": float(mean_unknown),
        "stolen_eer_g512": float(stolen_512),
        "stolen_eer_g768": float(stolen_768),
        "unknown_eer_g512": float(unknown_512),
        "unknown_eer_g768": float(unknown_768),
    }


# ============================================================
# 8. 主流程
# ============================================================
def main():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 当前使用设备: {device}")
    print(f"🧪 实验名: {EXPERIMENT_NAME}")
    print(f"📌 固定混沌配置:")
    print(f"   TAU_MODE      = {TAU_MODE}")
    print(f"   TAU_LAMBDA    = {TAU_LAMBDA}")
    print(f"   CHAOS_R       = {CHAOS_R}")
    print(f"   CHAOS_DISCARD = {CHAOS_DISCARD}")
    print(f"   BETA_END      = {BETA_END}")
    print(f"📌 搜索 ALPHA_4: {SEARCH_ALPHA4_LIST}")
    print(f"📌 EPOCHS        = {EPOCHS}")

    print("\n📦 正在加载 DataLoader...")
    train_loader, test_loader, num_classes = get_dataloaders(
        batch_size=BATCH_SIZE,
        return_finger_id=True,
    )
    print(f"✅ num_classes = {num_classes}")
    print(f"✅ train batches = {len(train_loader)}")
    print(f"✅ test batches  = {len(test_loader)}")

    all_results = []
    start_time = time.time()

    for idx, alpha_4 in enumerate(SEARCH_ALPHA4_LIST, start=1):
        name = f"a4_{alpha_4:.4f}".replace(".", "p")
        print("\n" + "=" * 100)
        print(f"[{idx}/{len(SEARCH_ALPHA4_LIST)}] Search alpha_4 = {alpha_4}")
        print("=" * 100)

        t0 = time.time()
        train_info = train_one_alpha4(
            alpha_4=alpha_4,
            train_loader=train_loader,
            num_classes=num_classes,
            device=device,
        )
        train_sec = time.time() - t0

        if SAVE_PER_ALPHA_CHECKPOINT:
            torch.save(
                train_info["best_state"],
                CHECKPOINT_DIR / f"{name}_best.pth",
            )

        t1 = time.time()
        test_result = evaluate_one_alpha4(
            best_state=train_info["best_state"],
            device=device,
            num_classes=num_classes,
        )
        test_sec = time.time() - t1

        result = {
            "name": name,
            "alpha_4": float(alpha_4),
            "best_epoch": int(train_info["best_epoch"]),
            "train_seconds": float(train_sec),
            "test_seconds": float(test_sec),
            "train_summary": train_info["train_summary"],
            "test_result": test_result,
        }

        score_info = compute_score({
            "train_info": train_info,
            "test_result": test_result,
        })
        result["score_info"] = score_info

        all_results.append(result)

        if SAVE_PER_ALPHA_RESULT_JSON:
            save_json(result, RESULT_DIR / f"{name}.json")

        print("📌 本组结果摘要：")
        print(f"  best_epoch            : {result['best_epoch']}")
        print(f"  raw_eer               : {score_info['raw_eer']:.4%}")
        print(f"  mean_stolen_eer       : {score_info['mean_stolen_eer']:.4%}")
        print(f"  mean_unknown_eer      : {score_info['mean_unknown_eer']:.4%}")
        print(f"  score                 : {score_info['score']:.6f}")
        print(f"  stolen_g512 / g768    : {score_info['stolen_eer_g512']:.4%} / {score_info['stolen_eer_g768']:.4%}")
        print(f"  unknown_g512 / g768   : {score_info['unknown_eer_g512']:.4%} / {score_info['unknown_eer_g768']:.4%}")

    ranked = sorted(
        all_results,
        key=lambda x: (x["score_info"]["score"], -x["score_info"]["raw_eer"]),
        reverse=True,
    )

    summary = {
        "experiment_name": EXPERIMENT_NAME,
        "fixed_setting": {
            "tau_mode": TAU_MODE,
            "tau_lambda": TAU_LAMBDA,
            "chaos_type": CHAOS_TYPE,
            "chaos_r": CHAOS_R,
            "chaos_discard": CHAOS_DISCARD,
            "beta_end": BETA_END,
        },
        "search_alpha4_list": SEARCH_ALPHA4_LIST,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "alpha_2": ALPHA_2,
        "alpha_3": ALPHA_3,
        "total_time_sec": float(time.time() - start_time),
        "ranked_results": ranked,
    }

    save_path = RESULT_DIR / "a4_search_v1_summary.json"
    save_json(summary, save_path)

    print("\n" + "#" * 100)
    print("🎉 A4 搜索完成！排序结果：")
    print("#" * 100)
    for i, r in enumerate(ranked, start=1):
        sc = r["score_info"]
        print(
            f"[{i:02d}] "
            f"alpha_4={r['alpha_4']:.4f} | "
            f"raw_eer={sc['raw_eer']:.4%} | "
            f"mean_stolen={sc['mean_stolen_eer']:.4%} | "
            f"mean_unknown={sc['mean_unknown_eer']:.4%} | "
            f"score={sc['score']:.6f}"
        )

    print(f"\n📝 汇总文件已保存到: {save_path}")
    print(f"📂 单组结果目录: {RESULT_DIR}")
    print(f"📦 checkpoint 目录: {CHECKPOINT_DIR}")


if __name__ == "__main__":
    main()
