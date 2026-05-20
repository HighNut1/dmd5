from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent

LOCAL_EXPANSION_TEST_PATH = BIO_ROOT / "chaotic_system_1" / "base" / "local_expansion_test.py"
MODEL_WEIGHTS = BIO_ROOT / "chaotic_system_1" / "checkpoints" / "local_expansion" / "local_expansion_v2_best.pth"
TRAIN_DIR = BIO_ROOT / "data" / "processed" / "FVC2004enhance" / "train"
TEST_DIR = BIO_ROOT / "data" / "processed" / "FVC2004core" / "test"
CACHE_PATH = CURRENT_DIR / "local_expansion_v2_cache.npz"

TRAIN_FILENAME_PATTERN = re.compile(r"^(\d+)_(\d+)_(orig|aug\d+)\.bmp$", re.IGNORECASE)
TEST_FILENAME_PATTERN = re.compile(r"^(\d+)_(\d+)\.bmp$", re.IGNORECASE)

_LOCAL_EXPANSION_MODULE = None


def import_from_file(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create import spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_local_expansion_module():
    global _LOCAL_EXPANSION_MODULE
    if _LOCAL_EXPANSION_MODULE is None:
        _LOCAL_EXPANSION_MODULE = import_from_file(
            "bio_new_local_expansion_test",
            LOCAL_EXPANSION_TEST_PATH,
        )
    return _LOCAL_EXPANSION_MODULE


def save_json(obj: dict[str, Any], save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def scan_train_images(train_dir: Path = TRAIN_DIR) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    for path in sorted(train_dir.glob("*.bmp")):
        match = TRAIN_FILENAME_PATTERN.match(path.name)
        if match is None:
            continue

        user_id = match.group(1)
        impression_id = int(match.group(2))
        variant = match.group(3)
        group_id = f"{user_id}_{impression_id:02d}"

        items.append(
            {
                "user_id": user_id,
                "impression_id": impression_id,
                "variant": variant,
                "group_id": group_id,
                "image_path": str(path),
            }
        )

    return items


def scan_test_images(test_dir: Path = TEST_DIR) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    for path in sorted(test_dir.glob("*.bmp")):
        match = TEST_FILENAME_PATTERN.match(path.name)
        if match is None:
            continue

        user_id = match.group(1)
        impression_id = int(match.group(2))

        items.append(
            {
                "user_id": user_id,
                "impression_id": impression_id,
                "image_path": str(path),
            }
        )

    return items


def extract_binary_code_and_confidence(
    image_path: str,
    model,
    transform,
    device: torch.device,
    eval_beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        _, hash_code, _ = model(image_tensor, beta=eval_beta)

    hash_code = hash_code.squeeze(0)
    binary_code = (hash_code >= 0).to(torch.uint8).cpu().numpy()
    confidence = torch.abs(hash_code).cpu().numpy().astype(np.float32)
    return binary_code, confidence


def extract_or_load_cache(force_reextract: bool = False) -> dict[str, Any]:
    if CACHE_PATH.exists() and not force_reextract:
        cached = np.load(CACHE_PATH)
        return {
            "cache_path": str(CACHE_PATH),
            "model_weights": str(cached["model_weights"].item()),
            "eval_beta": float(cached["eval_beta"].item()),
            "hash_bit": int(cached["hash_bit"].item()),
            "train_codes": cached["train_codes"].astype(np.uint8, copy=False),
            "train_conf_h": cached["train_conf_h"].astype(np.float32, copy=False),
            "train_group_ids": cached["train_group_ids"].astype(str, copy=False),
            "train_user_ids": cached["train_user_ids"].astype(str, copy=False),
            "train_paths": cached["train_paths"].astype(str, copy=False),
            "test_codes": cached["test_codes"].astype(np.uint8, copy=False),
            "test_conf_h": cached["test_conf_h"].astype(np.float32, copy=False),
            "test_labels": cached["test_labels"].astype(str, copy=False),
            "test_paths": cached["test_paths"].astype(str, copy=False),
        }

    module = get_local_expansion_module()
    model, device, eval_beta, hash_bit = module.load_local_expansion_model(
        model_weights=str(MODEL_WEIGHTS),
        beta_eval=None,
    )
    transform = module.build_transform()

    train_items = scan_train_images()
    test_items = scan_test_images()

    train_codes = np.empty((len(train_items), hash_bit), dtype=np.uint8)
    train_conf_h = np.empty((len(train_items), hash_bit), dtype=np.float16)
    train_group_ids: list[str] = []
    train_user_ids: list[str] = []
    train_paths: list[str] = []

    for idx, item in enumerate(tqdm(train_items, desc="Extract train codes")):
        binary_code, confidence = extract_binary_code_and_confidence(
            image_path=item["image_path"],
            model=model,
            transform=transform,
            device=device,
            eval_beta=eval_beta,
        )
        train_codes[idx] = binary_code
        train_conf_h[idx] = confidence.astype(np.float16)
        train_group_ids.append(item["group_id"])
        train_user_ids.append(item["user_id"])
        train_paths.append(item["image_path"])

    test_codes = np.empty((len(test_items), hash_bit), dtype=np.uint8)
    test_conf_h = np.empty((len(test_items), hash_bit), dtype=np.float16)
    test_labels: list[str] = []
    test_paths: list[str] = []

    for idx, item in enumerate(tqdm(test_items, desc="Extract test codes")):
        binary_code, confidence = extract_binary_code_and_confidence(
            image_path=item["image_path"],
            model=model,
            transform=transform,
            device=device,
            eval_beta=eval_beta,
        )
        test_codes[idx] = binary_code
        test_conf_h[idx] = confidence.astype(np.float16)
        test_labels.append(item["user_id"])
        test_paths.append(item["image_path"])

    np.savez_compressed(
        CACHE_PATH,
        model_weights=str(MODEL_WEIGHTS),
        eval_beta=np.float32(eval_beta),
        hash_bit=np.int32(hash_bit),
        train_codes=train_codes,
        train_conf_h=train_conf_h,
        train_group_ids=np.asarray(train_group_ids, dtype=np.str_),
        train_user_ids=np.asarray(train_user_ids, dtype=np.str_),
        train_paths=np.asarray(train_paths, dtype=np.str_),
        test_codes=test_codes,
        test_conf_h=test_conf_h,
        test_labels=np.asarray(test_labels, dtype=np.str_),
        test_paths=np.asarray(test_paths, dtype=np.str_),
    )

    return {
        "cache_path": str(CACHE_PATH),
        "model_weights": str(MODEL_WEIGHTS),
        "eval_beta": float(eval_beta),
        "hash_bit": int(hash_bit),
        "train_codes": train_codes,
        "train_conf_h": train_conf_h.astype(np.float32, copy=False),
        "train_group_ids": np.asarray(train_group_ids, dtype=np.str_),
        "train_user_ids": np.asarray(train_user_ids, dtype=np.str_),
        "train_paths": np.asarray(train_paths, dtype=np.str_),
        "test_codes": test_codes,
        "test_conf_h": test_conf_h.astype(np.float32, copy=False),
        "test_labels": np.asarray(test_labels, dtype=np.str_),
        "test_paths": np.asarray(test_paths, dtype=np.str_),
    }


def compute_train_bit_statistics(cache: dict[str, Any]) -> dict[str, np.ndarray]:
    train_codes = cache["train_codes"].astype(np.float32, copy=False)
    train_conf_h = cache["train_conf_h"].astype(np.float32, copy=False)
    train_group_ids = cache["train_group_ids"]

    group_ids = sorted(set(train_group_ids.tolist()))
    hash_bit = int(cache["hash_bit"])

    stability = np.zeros(hash_bit, dtype=np.float64)
    confidence = np.zeros(hash_bit, dtype=np.float64)

    for group_id in group_ids:
        group_mask = train_group_ids == group_id
        group_codes = train_codes[group_mask]
        group_conf_h = train_conf_h[group_mask]
        majority = (group_codes.mean(axis=0) >= 0.5).astype(np.float32)

        stability += (group_codes == majority).mean(axis=0)
        confidence += group_conf_h.mean(axis=0)

    stability /= max(len(group_ids), 1)
    confidence /= max(len(group_ids), 1)

    one_ratio = train_codes.mean(axis=0)
    balance = 4.0 * one_ratio * (1.0 - one_ratio)
    bit_score = stability * (0.7 + 0.3 * balance)

    return {
        "train_bit_stability": stability.astype(np.float32),
        "train_bit_confidence": confidence.astype(np.float32),
        "train_bit_balance": balance.astype(np.float32),
        "train_bit_score": bit_score.astype(np.float32),
    }


def build_context(force_reextract: bool = False) -> dict[str, Any]:
    cache = extract_or_load_cache(force_reextract=force_reextract)
    stats = compute_train_bit_statistics(cache)
    return {**cache, **stats}


def summarize_distances(distances: np.ndarray) -> dict[str, Any]:
    distances = np.asarray(distances, dtype=np.float32)
    return {
        "mean": float(np.mean(distances)),
        "std": float(np.std(distances)),
        "min": float(np.min(distances)),
        "max": float(np.max(distances)),
        "median": float(np.median(distances)),
        "num": int(len(distances)),
    }


def evaluate_pairwise_scheme(
    context: dict[str, Any],
    distance_fn: Callable[[int, np.ndarray], np.ndarray],
) -> dict[str, Any]:
    labels = context["test_labels"]
    genuine_chunks: list[np.ndarray] = []
    impostor_chunks: list[np.ndarray] = []

    for i in range(len(labels)):
        js = np.arange(i + 1, len(labels), dtype=np.int32)
        if len(js) == 0:
            continue

        distances = np.asarray(distance_fn(i, js), dtype=np.float32)
        same_mask = labels[js] == labels[i]
        genuine_chunks.append(distances[same_mask])
        impostor_chunks.append(distances[~same_mask])

    genuine = np.concatenate(genuine_chunks).astype(np.float32, copy=False)
    impostor = np.concatenate(impostor_chunks).astype(np.float32, copy=False)

    module = get_local_expansion_module()
    roc_info = module.compute_roc_eer_threshold(genuine, impostor)

    return {
        "genuine": summarize_distances(genuine),
        "impostor": summarize_distances(impostor),
        "eer": float(roc_info["eer"]),
        "auc": float(roc_info["roc_auc"]),
        "eer_threshold": float(roc_info["eer_distance_threshold"]),
        "margin": float(np.mean(impostor) - np.mean(genuine)),
    }


def fmt_pct(value: float) -> str:
    return f"{value * 100:.3f}%"


def fmt_float(value: float) -> str:
    return f"{value:.6f}"
