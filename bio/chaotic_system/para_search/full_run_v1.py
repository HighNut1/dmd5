import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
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
CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BASE_DIR = CHAOTIC_ROOT / "base"
BIO_ROOT = CHAOTIC_ROOT.parent

DATASET_DIR = BIO_ROOT / "dataProject"
EA_CTM_DIR = BIO_ROOT / "models" / "EA_CTM"
MODELS_DIR = BIO_ROOT / "models"

CHECKPOINT_DIR = CHAOTIC_ROOT / "checkpoints" / "full_run_v1"
RESULT_DIR = CHAOTIC_ROOT / "results" / "full_run_v1"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATE_JSON = CURRENT_DIR / "full_run_candidates.json"
FILENAME_PATTERN = re.compile(r"^(\d+)_(\d+)\.bmp$", re.IGNORECASE)


# ============================================================
# 1. 显式导入模块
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
# 2. 继承基础配置
# ============================================================
SEED = int(getattr(base_config, "SEED", 42))
HASH_BIT = int(getattr(base_config, "HASH_BIT", 1024))
PRETRAINED = bool(getattr(base_config, "PRETRAINED", True))
BATCH_SIZE = int(getattr(base_config, "BATCH_SIZE", 16))
LEARNING_RATE = float(getattr(base_config, "LEARNING_RATE", 1e-4))
WEIGHT_DECAY = float(getattr(base_config, "WEIGHT_DECAY", 1e-5))
ALPHA_2 = float(getattr(base_config, "ALPHA_2", 0.01))
ALPHA_3 = float(getattr(base_config, "ALPHA_3", 0.01))
BETA_START = float(getattr(base_config, "BETA_START", 1.0))
GLOBAL_CHAOS_SEED = float(getattr(base_config, "GLOBAL_CHAOS_SEED", 0.31415926))
TEST_DIR = Path(getattr(base_config, "TEST_DIR"))
MASTER_SEED = int(getattr(base_config, "MASTER_SEED", 42))
G_LIST = list(getattr(base_config, "G_LIST", [512, 768]))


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


# ============================================================
# 4. tau 构造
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

    return torch.tensor(np.stack(tau_list, axis=0), dtype=torch.float32, device=device)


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
    if abs(tau_lambda) < 1e-12:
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
# 5. 训练
# ============================================================
def train_one_candidate(
    candidate: Dict[str, object],
    train_loader,
    num_classes: int,
    device: torch.device,
    train_epochs: int,
) -> dict:
    set_seed(SEED)

    tau_mode = str(candidate["tau_mode"])
    tau_lambda = float(candidate["tau_lambda"])
    chaos_r = float(candidate["chaos_r"])
    chaos_discard = int(candidate["chaos_discard"])
    beta_end = float(candidate["beta_end"])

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

    for epoch in range(1, train_epochs + 1):
        current_beta = get_linear_beta(
            epoch=epoch,
            total_epochs=train_epochs,
            beta_start=BETA_START,
            beta_end=beta_end,
        )

        model.train()

        running_total = 0.0
        running_e1 = 0.0
        running_e2 = 0.0
        running_e3 = 0.0
        running_hash_abs_mean = 0.0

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

        avg_total = running_total / len(train_loader)
        avg_e1 = running_e1 / len(train_loader)
        avg_e2 = running_e2 / len(train_loader)
        avg_e3 = running_e3 / len(train_loader)
        avg_hash_abs_mean = running_hash_abs_mean / len(train_loader)

        history.append({
            "epoch": epoch,
            "beta": float(current_beta),
            "total_loss": float(avg_total),
            "e1_semantic": float(avg_e1),
            "e2_binary": float(avg_e2),
            "e3_balance": float(avg_e3),
            "hash_abs_mean": float(avg_hash_abs_mean),
        })

        print(
            f"Epoch [{epoch:02d}/{train_epochs}] "
            f"| beta={current_beta:.2f} "
            f"| total={avg_total:.4f} "
            f"| e1={avg_e1:.4f} "
            f"| e2={avg_e2:.4f} "
            f"| e3={avg_e3:.4f} "
            f"| |hash|={avg_hash_abs_mean:.4f}"
        )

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
    }


# ============================================================
# 6. 评估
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
    if abs(tau_lambda) < 1e-12:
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

    return (hash_code.squeeze(0) >= 0).to(torch.int32).cpu().numpy()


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

    for user_id, image_path, impression_id in tqdm(all_items, desc="Extract codes"):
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


def evaluate_candidate(
    best_state: dict,
    device: torch.device,
    num_classes: int,
    candidate: Dict[str, object],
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
        tau_mode=str(candidate["tau_mode"]),
        tau_lambda=float(candidate["tau_lambda"]),
        chaos_r=float(candidate["chaos_r"]),
        chaos_discard=int(candidate["chaos_discard"]),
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
# 7. 主流程
# ============================================================
def main():
    set_seed(SEED)

    if not CANDIDATE_JSON.exists():
        raise FileNotFoundError(f"Missing candidate json: {CANDIDATE_JSON}")

    with open(CANDIDATE_JSON, "r", encoding="utf-8") as f:
        candidate_cfg = json.load(f)

    candidates = candidate_cfg["candidates"]
    train_epochs = int(candidate_cfg.get("default_train_epochs", 50))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 当前使用设备: {device}")
    print(f"🧪 实验名: {candidate_cfg.get('experiment_name', 'full_run_v1')}")
    print(f"📌 full-run candidates 数量: {len(candidates)}")
    print(f"📌 train_epochs = {train_epochs}")

    print("\n📦 正在加载 DataLoader...")
    train_loader, test_loader, num_classes = get_dataloaders(
        batch_size=BATCH_SIZE,
        return_finger_id=True,
    )
    print(f"✅ num_classes = {num_classes}")
    print(f"✅ train batches = {len(train_loader)}")
    print(f"✅ test batches  = {len(test_loader)}")

    all_results = []
    global_start = time.time()

    for idx, candidate in enumerate(candidates, start=1):
        name = candidate["name"]
        print("\n" + "=" * 100)
        print(f"[{idx}/{len(candidates)}] Full run: {name}")
        print(json.dumps(candidate, indent=2, ensure_ascii=False))
        print("=" * 100)

        t0 = time.time()
        train_info = train_one_candidate(
            candidate=candidate,
            train_loader=train_loader,
            num_classes=num_classes,
            device=device,
            train_epochs=train_epochs,
        )
        train_sec = time.time() - t0

        best_state = train_info["best_state"]

        ckpt_path = CHECKPOINT_DIR / f"{name}_best.pth"
        torch.save(best_state, ckpt_path)

        t1 = time.time()
        test_result = evaluate_candidate(
            best_state=best_state,
            device=device,
            num_classes=num_classes,
            candidate=candidate,
        )
        test_sec = time.time() - t1

        result = {
            "name": name,
            "candidate": candidate,
            "best_epoch": train_info["best_epoch"],
            "train_seconds": float(train_sec),
            "test_seconds": float(test_sec),
            "history": train_info["history"],
            "test_result": test_result,
            "checkpoint_path": str(ckpt_path),
        }

        save_json(result, RESULT_DIR / f"{name}.json")
        all_results.append(result)

        raw = test_result["raw_1024bit"]
        g512 = test_result["ctm"]["G512"]
        g768 = test_result["ctm"]["G768"]

        print("\n================ 最终结果汇总 ================")
        print("【原始 1024-bit】")
        print(f"  genuine mean   : {raw['genuine']['mean']:.6f}")
        print(f"  impostor mean  : {raw['impostor']['mean']:.6f}")
        print(f"  EER            : {raw['eer']:.4%}")
        print(f"  AUC            : {raw['auc']:.4f}")
        print(f"  threshold      : {raw['eer_threshold']:.6f}")

        print("\n【CTM | G=512】")
        print(f"  genuine mean         : {g512['genuine']['mean']:.6f}")
        print(f"  unknown key mean     : {g512['unknown_key']['mean']:.6f}")
        print(f"  stolen key mean      : {g512['stolen_key']['mean']:.6f}")
        print(f"  unknown key EER      : {g512['genuine_vs_unknown_key']['eer']:.4%}")
        print(f"  stolen key EER       : {g512['genuine_vs_stolen_key']['eer']:.4%}")

        print("\n【CTM | G=768】")
        print(f"  genuine mean         : {g768['genuine']['mean']:.6f}")
        print(f"  unknown key mean     : {g768['unknown_key']['mean']:.6f}")
        print(f"  stolen key mean      : {g768['stolen_key']['mean']:.6f}")
        print(f"  unknown key EER      : {g768['genuine_vs_unknown_key']['eer']:.4%}")
        print(f"  stolen key EER       : {g768['genuine_vs_stolen_key']['eer']:.4%}")

    summary = {
        "experiment_name": candidate_cfg.get("experiment_name", "full_run_v1"),
        "train_epochs": train_epochs,
        "total_time_sec": float(time.time() - global_start),
        "results": all_results,
    }

    save_json(summary, RESULT_DIR / "full_run_v1_summary.json")
    print(f"\n📝 汇总结果已保存到: {RESULT_DIR / 'full_run_v1_summary.json'}")


if __name__ == "__main__":
    main()
