from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from shared import (
    compute_roc_eer_threshold,
    get_device,
    infer_classifier_shape_from_state_dict,
    save_json,
    strip_module_prefix,
)


FILENAME_PATTERN = re.compile(r"^(\d+)_(\d+)\.bmp$", re.IGNORECASE)


def build_eval_argparser(description: str, default_weights: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model-weights", type=Path, default=default_weights)
    parser.add_argument("--test-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--beta-eval", type=float, default=None)
    parser.add_argument("--limit-users", type=int, default=None)
    return parser


def build_transform():
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def scan_test_images(test_dir: Path, limit_users: int | None = None) -> dict[str, list[dict[str, Any]]]:
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)

    for path in sorted(test_dir.glob("*.bmp")):
        match = FILENAME_PATTERN.match(path.name)
        if match is None:
            continue

        user_id = match.group(1)
        impression_id = int(match.group(2))
        grouped[user_id].append(
            {
                "image_path": str(path),
                "impression_id": impression_id,
            }
        )

    user_ids = sorted(grouped.keys())
    if limit_users is not None:
        user_ids = user_ids[:limit_users]

    result: dict[str, list[dict[str, Any]]] = {}
    for user_id in user_ids:
        result[user_id] = sorted(grouped[user_id], key=lambda item: item["impression_id"])
    return result


def load_checkpoint_model(
    *,
    model_weights: Path,
    build_model: Callable[[int, int, bool], torch.nn.Module],
    beta_eval: float | None,
) -> tuple[torch.nn.Module, torch.device, float, int]:
    device = get_device()
    checkpoint = torch.load(model_weights, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    state_dict = strip_module_prefix(state_dict)
    num_classes, hash_bit = infer_classifier_shape_from_state_dict(state_dict)

    model = build_model(num_classes=num_classes, hash_bit=hash_bit, pretrained=False).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    resolved_beta = float(beta_eval if beta_eval is not None else checkpoint.get("beta", 50.0))
    return model, device, resolved_beta, hash_bit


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
        outputs = model(image_tensor, beta=eval_beta)

    hash_code = outputs["hash_code"].squeeze(0)
    binary_code = (hash_code >= 0).to(torch.int32).cpu().numpy()
    confidence = torch.abs(hash_code).cpu().numpy().astype(np.float32)
    return binary_code, confidence


def extract_all_binary_codes(
    grouped: dict[str, list[dict[str, Any]]],
    model,
    transform,
    device: torch.device,
    eval_beta: float,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    all_items: list[tuple[str, str, int]] = []

    for user_id in sorted(grouped.keys()):
        for item in grouped[user_id]:
            all_items.append((user_id, item["image_path"], item["impression_id"]))

    for user_id, image_path, impression_id in tqdm(all_items, desc="Extract hashes"):
        binary_code, confidence = extract_binary_code_and_confidence(
            image_path=image_path,
            model=model,
            transform=transform,
            device=device,
            eval_beta=eval_beta,
        )
        records.append(
            {
                "user_id": user_id,
                "image_path": image_path,
                "impression_id": impression_id,
                "binary_code": binary_code,
                "confidence": confidence,
            }
        )

    return records


def normalized_hamming_distance(a: np.ndarray, b: np.ndarray) -> float:
    a_i = np.asarray(a, dtype=np.int32)
    b_i = np.asarray(b, dtype=np.int32)
    return float(np.mean(a_i != b_i))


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


def evaluate_raw_hash(records: list[dict[str, Any]]) -> dict[str, Any]:
    genuine: list[float] = []
    impostor: list[float] = []

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            distance = normalized_hamming_distance(
                records[i]["binary_code"],
                records[j]["binary_code"],
            )
            if records[i]["user_id"] == records[j]["user_id"]:
                genuine.append(distance)
            else:
                impostor.append(distance)

    genuine_arr = np.asarray(genuine, dtype=np.float32)
    impostor_arr = np.asarray(impostor, dtype=np.float32)
    roc_info = compute_roc_eer_threshold(genuine_arr, impostor_arr)

    return {
        "genuine": summarize_distances(genuine_arr),
        "impostor": summarize_distances(impostor_arr),
        "eer": float(roc_info["eer"]),
        "auc": float(roc_info["roc_auc"]),
        "eer_threshold": float(roc_info["eer_distance_threshold"]),
    }


def run_test_evaluation(
    *,
    args: argparse.Namespace,
    build_model: Callable[[int, int, bool], torch.nn.Module],
    default_test_dir: Path,
    default_results_dir: Path,
    scheme_name: str,
) -> dict[str, Any]:
    test_dir = args.test_dir if args.test_dir is not None else default_test_dir
    results_dir = args.results_dir if args.results_dir is not None else default_results_dir
    model, device, eval_beta, hash_bit = load_checkpoint_model(
        model_weights=args.model_weights,
        build_model=build_model,
        beta_eval=args.beta_eval,
    )
    transform = build_transform()
    grouped = scan_test_images(test_dir=test_dir, limit_users=args.limit_users)
    records = extract_all_binary_codes(
        grouped=grouped,
        model=model,
        transform=transform,
        device=device,
        eval_beta=eval_beta,
    )
    raw_result = evaluate_raw_hash(records)
    summary = {
        "scheme": scheme_name,
        "model_weights": str(args.model_weights),
        "test_dir": str(test_dir),
        "num_users": len(grouped),
        "num_records": len(records),
        "hash_bit": hash_bit,
        "eval_beta": eval_beta,
        "raw_hash": raw_result,
    }
    save_json(summary, results_dir / "test_summary.json")
    return summary

