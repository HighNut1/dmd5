import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import time
import json
import math
import random
import copy
import itertools
import importlib.util
import re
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
# 当前脚本预期位置: bio/chaotic_system/para_search/para_search_v1.py
CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent                       # .../bio/chaotic_system
BASE_DIR = CHAOTIC_ROOT / "base"                       # .../bio/chaotic_system/base
BIO_ROOT = CHAOTIC_ROOT.parent                         # .../bio

DATASET_DIR = BIO_ROOT / "dataProject"
EA_CTM_DIR = BIO_ROOT / "models" / "EA_CTM"
MODELS_DIR = BIO_ROOT / "models"

CHECKPOINT_DIR = CHAOTIC_ROOT / "checkpoints" / "para_search_v1"
RESULT_DIR = CHAOTIC_ROOT / "results" / "para_search_v1"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

FILENAME_PATTERN = re.compile(r"^(\d+)_(\d+)\.bmp$", re.IGNORECASE)


# ============================================================
# 1. 显式导入 base 目录下的模块，避免 config 名称冲突
# ============================================================
def import_from_file(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create spec for {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base_config = import_from_file("chaotic_base_config", BASE_DIR / "config.py")
base_model_mod = import_from_file("chaotic_base_model", BASE_DIR / "chaotic_model.py")
base_chaos_mod = import_from_file("chaotic_base_chaos", BASE_DIR / "chaos_utils.py")

FingerprintHashNet = base_model_mod.FingerprintHashNet
HashLoss = base_model_mod.HashLoss
build_tau_vector = base_chaos_mod.build_tau_vector
summarize_array = base_chaos_mod.summarize_array

# 原数据加载模块
sys.path.insert(0, str(DATASET_DIR))
from dataset import get_dataloaders  # noqa: E402


# ============================================================
# 2. 导入 EA_CTM 模块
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
# 3. 搜索总配置
# ============================================================
EXPERIMENT_NAME = "para_search_v1"

# ---- 基础参数（默认继承 base） ----
SEED = int(getattr(base_config, "SEED", 42))
HASH_BIT = int(getattr(base_config, "HASH_BIT", 1024))
PRETRAINED = bool(getattr(base_config, "PRETRAINED", True))

# 搜索时先短跑；筛出好参数后，再 full-run
SEARCH_EPOCHS = 12
BATCH_SIZE = int(getattr(base_config, "BATCH_SIZE", 16))
LEARNING_RATE = float(getattr(base_config, "LEARNING_RATE", 1e-4))
WEIGHT_DECAY = float(getattr(base_config, "WEIGHT_DECAY", 1e-5))

ALPHA_2 = float(getattr(base_config, "ALPHA_2", 0.01))
ALPHA_3 = float(getattr(base_config, "ALPHA_3", 0.01))
BETA_START = float(getattr(base_config, "BETA_START", 1.0))
GLOBAL_CHAOS_SEED = float(getattr(base_config, "GLOBAL_CHAOS_SEED", 0.31415926))

# 评估配置
TEST_DIR = Path(getattr(base_config, "TEST_DIR"))
MASTER_SEED = int(getattr(base_config, "MASTER_SEED", 42))
G_LIST = list(getattr(base_config, "G_LIST", [512, 768]))

# 是否保存每组参数的 checkpoint / 详细 json
SAVE_PER_SETTING_CHECKPOINT = False
SAVE_PER_SETTING_TEST_JSON = True

# 搜索空间
SEARCH_SPACE = {
    "tau_mode": ["global", "user"],
    "tau_lambda": [0.00, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10],
    "chaos_r": [3.95, 3.97, 3.99],
    "chaos_discard": [200, 500],
    "beta_end": [30.0, 50.0],
}

# 想先少跑一点的话改成 True
USE_SMALL_SEARCH = False
if USE_SMALL_SEARCH:
    SEARCH_SPACE = {
        "tau_mode": ["global", "user"],
        "tau_lambda": [0.01, 0.02, 0.03, 0.05],
        "chaos_r": [3.99],
        "chaos_discard": [500],
        "beta_end": [50.0],
    }


# ============================================================
# 4. 工具函数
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
        "final_hash_abs_mean": float(last["hash_abs_mean"]),
    }


def make_setting_name(setting: Dict[str, object]) -> str:
    return (
        f"mode-{setting['tau_mode']}"
        f"__lam-{setting['tau_lambda']:.3f}"
        f"__r-{setting['chaos_r']:.2f}"
        f"__dis-{setting['chaos_discard']}"
        f"__bend-{setting['beta_end']:.1f}"
    )


# ============================================================
# 5. 构造 tau
# ============================================================
def build_global_tau_tensor(
    device: torch.device,
    tau_lambda: float,
    chaos_r: float,
    chaos_discard: int,
) -> torch.Tensor:
    tau_np = build_tau_vector(
        length=HASH_BIT,
        mode="global",
        chaos_type="logistic",
        lambda_scale=tau_lambda,
        global_seed=GLOBAL_CHAOS_SEED,
        chaos_r=chaos_r,
        discard=chaos_discard,
        dtype=np.float32,
    )
    return torch.tensor(tau_np, dtype=torch.float32, device=device).unsqueeze(0)


def build_user_tau_tensor(
    finger_ids,
    device: torch.device,
    tau_lambda: float,
    chaos_r: float,
    chaos_discard: int,
) -> torch.Tensor:
    tau_list = []
    for finger_id in finger_ids:
        tau_np = build_tau_vector(
            length=HASH_BIT,
            mode="user",
            chaos_type="logistic",
            lambda_scale=tau_lambda,
            user_id=str(finger_id),
            chaos_r=chaos_r,
            discard=chaos_discard,
            dtype=np.float32,
        )
        tau_list.append(tau_np)

    tau_np = np.stack(tau_list, axis=0)
    return torch.tensor(tau_np, dtype=torch.float32, device=device)


def build_batch_tau(
    finger_ids,
    device: torch.device,
    *,
    tau_mode: str,
    tau_lambda: float,
    chaos_r: float,
    chaos_discard: int,
    cached_global_tau: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    if math.isclose(tau_lambda, 0.0, abs_tol=1e-12):
        return None

    if tau_mode == "global":
        if cached_global_tau is None:
            raise ValueError("cached_global_tau is required when tau_mode='global'")
        return cached_global_tau

    if tau_mode == "user":
        return build_user_tau_tensor(
            finger_ids=finger_ids,
            device=device,
            tau_lambda=tau_lambda,
            chaos_r=chaos_r,
            chaos_discard=chaos_discard,
        )

    raise ValueError(f"Unsupported tau_mode: {tau_mode}")


# ============================================================
# 6. 单组设置训练
# ============================================================
def run_one_setting(
    train_loader,
    num_classes: int,
    device: torch.device,
    tau_mode: str,
    tau_lambda: float,
    chaos_r: float,
    chaos_discard: int,
    beta_end: float,
) -> dict:
    set_seed(SEED)

    model = FingerprintHashNet(
        num_classes=num_classes,
        hash_bit=HASH_BIT,
        pretrained=PRETRAINED,
    ).to(device)

    criterion = HashLoss(alpha_2=ALPHA_2, alpha_3=ALPHA_3)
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
    if tau_mode == "global" and tau_lambda > 0:
        cached_global_tau = build_global_tau_tensor(
            device=device,
            tau_lambda=tau_lambda,
            chaos_r=chaos_r,
            chaos_discard=chaos_discard,
        )

    for epoch in range(1, SEARCH_EPOCHS + 1):
        current_beta = get_linear_beta(
            epoch=epoch,
            total_epochs=SEARCH_EPOCHS,
            beta_start=BETA_START,
            beta_end=beta_end,
        )

        model.train()

        running_total = 0.0
        running_e1 = 0.0
        running_e2 = 0.0
        running_e3 = 0.0
        running_hash_abs_mean = 0.0
        tau_mean_accum = 0.0
        tau_std_accum = 0.0
        tau_batches = 0

        for images, labels, finger_ids in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            tau_tensor = build_batch_tau(
                finger_ids=finger_ids,
                device=device,
                tau_mode=tau_mode,
                tau_lambda=tau_lambda,
                chaos_r=chaos_r,
                chaos_discard=chaos_discard,
                cached_global_tau=cached_global_tau,
            )

            optimizer.zero_grad()

            _, hash_code, logits = model(
                images,
                beta=current_beta,
                chaotic_tau=tau_tensor,
                return_prebinary=True,
            )

            total_loss, e1, e2, e3 = criterion(hash_code, logits, labels)
            total_loss.backward()
            optimizer.step()

            running_total += total_loss.item()
            running_e1 += e1.item()
            running_e2 += e2.item()
            running_e3 += e3.item()
            running_hash_abs_mean += torch.mean(torch.abs(hash_code)).item()

            if tau_tensor is not None:
                tau_stats = summarize_array(tau_tensor.detach().cpu().numpy().reshape(-1))
                tau_mean_accum += tau_stats["mean"]
                tau_std_accum += tau_stats["std"]
                tau_batches += 1

        avg_total = running_total / len(train_loader)
        avg_e1 = running_e1 / len(train_loader)
        avg_e2 = running_e2 / len(train_loader)
        avg_e3 = running_e3 / len(train_loader)
        avg_hash_abs_mean = running_hash_abs_mean / len(train_loader)
        avg_tau_mean = tau_mean_accum / tau_batches if tau_batches > 0 else 0.0
        avg_tau_std = tau_std_accum / tau_batches if tau_batches > 0 else 0.0

        history.append({
            "epoch": epoch,
            "beta": float(current_beta),
            "total_loss": float(avg_total),
            "e1_semantic": float(avg_e1),
            "e2_binary": float(avg_e2),
            "e3_balance": float(avg_e3),
            "hash_abs_mean": float(avg_hash_abs_mean),
            "tau_mean": float(avg_tau_mean),
            "tau_std": float(avg_tau_std),
        })

        if avg_total < best_total_loss:
            best_total_loss = avg_total
            best_epoch = epoch
            best_state = {
                "epoch": epoch,
                "beta": float(current_beta),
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
# 7. 用训练后的最佳模型做评估
# ============================================================
def build_eval_tau_tensor(
    user_id: str,
    device: torch.device,
    *,
    tau_mode: str,
    tau_lambda: float,
    chaos_r: float,
    chaos_discard: int,
) -> Optional[torch.Tensor]:
    if math.isclose(tau_lambda, 0.0, abs_tol=1e-12):
        return None

    if tau_mode == "global":
        tau_np = build_tau_vector(
            length=HASH_BIT,
            mode="global",
            chaos_type="logistic",
            lambda_scale=tau_lambda,
            global_seed=GLOBAL_CHAOS_SEED,
            chaos_r=chaos_r,
            discard=chaos_discard,
            dtype=np.float32,
        )

    elif tau_mode == "user":
        tau_np = build_tau_vector(
            length=HASH_BIT,
            mode="user",
            chaos_type="logistic",
            lambda_scale=tau_lambda,
            user_id=str(user_id),
            chaos_r=chaos_r,
            discard=chaos_discard,
            dtype=np.float32,
        )

    else:
        raise ValueError(f"Unsupported tau_mode: {tau_mode}")

    return torch.tensor(tau_np, dtype=torch.float32, device=device).unsqueeze(0)


def extract_binary_code_from_image_path(
    image_path: str,
    model: FingerprintHashNet,
    transform,
    device: torch.device,
    *,
    eval_beta: float,
    tau_mode: str,
    tau_lambda: float,
    chaos_r: float,
    chaos_discard: int,
):
    image_name = Path(image_path).name
    m = FILENAME_PATTERN.match(image_name)
    if m is None:
        raise ValueError(f"Invalid filename format: {image_name}")

    user_id = m.group(1)

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    tau_tensor = build_eval_tau_tensor(
        user_id=user_id,
        device=device,
        tau_mode=tau_mode,
        tau_lambda=tau_lambda,
        chaos_r=chaos_r,
        chaos_discard=chaos_discard,
    )

    with torch.no_grad():
        _, hash_code, _ = model(
            image_tensor,
            beta=eval_beta,
            chaotic_tau=tau_tensor,
            return_prebinary=True,
        )

    binary_code = (hash_code.squeeze(0) >= 0).to(torch.int32).cpu().numpy()
    return binary_code


def extract_all_binary_codes(
    grouped,
    model,
    transform,
    device,
    *,
    eval_beta: float,
    tau_mode: str,
    tau_lambda: float,
    chaos_r: float,
    chaos_discard: int,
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
            tau_mode=tau_mode,
            tau_lambda=tau_lambda,
            chaos_r=chaos_r,
            chaos_discard=chaos_discard,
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
            d = normalized_hamming_distance(enroll_template, probe_template)
            genuine_distances.append(d)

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
                d = normalized_hamming_distance(enroll_template, probe_template)
                unknown_key_distances.append(d)

    for target_uid in user_ids:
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


def evaluate_setting(
    best_state: dict,
    device: torch.device,
    num_classes: int,
    *,
    tau_mode: str,
    tau_lambda: float,
    chaos_r: float,
    chaos_discard: int,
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
        tau_mode=tau_mode,
        tau_lambda=tau_lambda,
        chaos_r=chaos_r,
        chaos_discard=chaos_discard,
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
# 8. 综合评分：用于排序
# ============================================================
def compute_score(result: dict) -> dict:
    """
    目标：
    - 惩罚 raw EER 高
    - 奖励 stolen-key EER 高
    - 轻度奖励 unknown-key EER 低
    """
    raw_eer = result["test_result"]["raw_1024bit"]["eer"]

    g512 = result["test_result"]["ctm"]["G512"]
    g768 = result["test_result"]["ctm"]["G768"]

    stolen_512 = g512["genuine_vs_stolen_key"]["eer"]
    stolen_768 = g768["genuine_vs_stolen_key"]["eer"]
    unknown_512 = g512["genuine_vs_unknown_key"]["eer"]
    unknown_768 = g768["genuine_vs_unknown_key"]["eer"]

    mean_stolen = 0.5 * (stolen_512 + stolen_768)
    mean_unknown = 0.5 * (unknown_512 + unknown_768)

    # 分数越高越好
    # raw_eer 作为主要惩罚项，stolen-key 作为主要奖励项
    score = (
        2.0 * mean_stolen
        - 1.5 * raw_eer
        - 0.25 * mean_unknown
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
# 9. 主流程
# ============================================================
def main():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 当前使用设备: {device}")
    print(f"🧪 实验名: {EXPERIMENT_NAME}")
    print(f"📌 SEARCH_EPOCHS = {SEARCH_EPOCHS}")
    print(f"📌 HASH_BIT      = {HASH_BIT}")
    print(f"📌 BATCH_SIZE    = {BATCH_SIZE}")
    print(f"📌 LR            = {LEARNING_RATE}")
    print(f"📌 WEIGHT_DECAY  = {WEIGHT_DECAY}")
    print(f"📌 SEARCH_SPACE  = {SEARCH_SPACE}")

    print("\n📦 正在加载 DataLoader...")
    train_loader, test_loader, num_classes = get_dataloaders(
        batch_size=BATCH_SIZE,
        return_finger_id=True,
    )
    print(f"✅ num_classes = {num_classes}")
    print(f"✅ train batches = {len(train_loader)}")
    print(f"✅ test batches  = {len(test_loader)}")

    keys = list(SEARCH_SPACE.keys())
    values = [SEARCH_SPACE[k] for k in keys]
    combinations = [dict(zip(keys, combo)) for combo in itertools.product(*values)]

    print(f"\n🚀 开始参数搜索，共 {len(combinations)} 组组合...")
    start_time = time.time()

    all_results = []

    for idx, setting in enumerate(combinations, start=1):
        setting_name = make_setting_name(setting)

        print("\n" + "=" * 100)
        print(f"[{idx}/{len(combinations)}] {setting_name}")
        print("=" * 100)

        set_seed(SEED)

        t0 = time.time()
        train_info = run_one_setting(
            train_loader=train_loader,
            num_classes=num_classes,
            device=device,
            tau_mode=setting["tau_mode"],
            tau_lambda=setting["tau_lambda"],
            chaos_r=setting["chaos_r"],
            chaos_discard=setting["chaos_discard"],
            beta_end=setting["beta_end"],
        )
        train_sec = time.time() - t0

        t1 = time.time()
        test_result = evaluate_setting(
            best_state=train_info["best_state"],
            device=device,
            num_classes=num_classes,
            tau_mode=setting["tau_mode"],
            tau_lambda=setting["tau_lambda"],
            chaos_r=setting["chaos_r"],
            chaos_discard=setting["chaos_discard"],
        )
        test_sec = time.time() - t1

        score_info = compute_score({
            "train_info": train_info,
            "test_result": test_result,
        })

        result = {
            "setting_name": setting_name,
            "setting": setting,
            "train_seconds": float(train_sec),
            "test_seconds": float(test_sec),
            "best_epoch": int(train_info["best_epoch"]),
            "train_summary": train_info["train_summary"],
            "score_info": score_info,
            "test_result": test_result,
        }

        all_results.append(result)

        if SAVE_PER_SETTING_TEST_JSON:
            save_json(
                result,
                RESULT_DIR / f"{setting_name}.json",
            )

        if SAVE_PER_SETTING_CHECKPOINT:
            torch.save(
                train_info["best_state"],
                CHECKPOINT_DIR / f"{setting_name}.pth",
            )

        print("📌 本组结果摘要：")
        print(f"  best_epoch            : {result['best_epoch']}")
        print(f"  final_train_total     : {result['train_summary']['final_total_loss']:.6f}")
        print(f"  raw_eer               : {score_info['raw_eer']:.4%}")
        print(f"  mean_stolen_eer       : {score_info['mean_stolen_eer']:.4%}")
        print(f"  mean_unknown_eer      : {score_info['mean_unknown_eer']:.4%}")
        print(f"  score                 : {score_info['score']:.6f}")
        print(f"  stolen_g512 / g768    : {score_info['stolen_eer_g512']:.4%} / {score_info['stolen_eer_g768']:.4%}")
        print(f"  unknown_g512 / g768   : {score_info['unknown_eer_g512']:.4%} / {score_info['unknown_eer_g768']:.4%}")

    total_time = time.time() - start_time

    # 排序：score 高的优先；若相同，raw_eer 更低的优先
    ranked = sorted(
        all_results,
        key=lambda x: (x["score_info"]["score"], -x["score_info"]["raw_eer"]),
        reverse=True,
    )

    summary = {
        "experiment_name": EXPERIMENT_NAME,
        "device": str(device),
        "search_epochs": SEARCH_EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "alpha_2": ALPHA_2,
        "alpha_3": ALPHA_3,
        "beta_start": BETA_START,
        "search_space": SEARCH_SPACE,
        "total_combinations": len(combinations),
        "total_time_sec": float(total_time),
        "ranked_results": ranked,
    }

    save_path = RESULT_DIR / "para_search_v1_summary.json"
    save_json(summary, save_path)

    print("\n" + "#" * 100)
    print("🎉 参数搜索完成！Top 15 结果：")
    print("#" * 100)
    for i, r in enumerate(ranked[:15], start=1):
        s = r["setting"]
        sc = r["score_info"]
        print(
            f"[{i:02d}] "
            f"mode={s['tau_mode']:<6} | "
            f"lambda={s['tau_lambda']:<5.2f} | "
            f"r={s['chaos_r']:<4.2f} | "
            f"discard={s['chaos_discard']:<4d} | "
            f"beta_end={s['beta_end']:<4.1f} | "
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
