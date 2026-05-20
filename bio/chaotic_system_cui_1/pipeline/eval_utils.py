from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch


CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bio.chaotic_system_cui_1.config import ChaosTransformConfig, dataclass_to_dict
from bio.chaotic_system_cui_1.data.key_utils import derive_key_bits, flip_key_bits_numpy
from bio.chaotic_system_cui_1.data.protocol import (
    binary_hamming_distance,
    compare_distance_sets,
    cosine_distance,
    evaluate_cross_version_linkability,
    evaluate_same_version_matching,
    evaluate_stolen_key_attack,
    evaluate_unknown_key_attack,
    group_records_by_user,
    load_embedding_records,
    summarize_values,
)
from bio.chaotic_system_cui_1.models.chaotic_transform import KeyedNeuralChaosTransform


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(obj: dict[str, Any], save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)


def build_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device | None = None,
) -> tuple[KeyedNeuralChaosTransform, dict[str, Any], torch.device]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(checkpoint_path, map_location=device)
    chaos_cfg = ChaosTransformConfig(**payload["chaos_config"])
    embedding_dim = int(payload["embedding_config"]["embedding_dim"])
    model = KeyedNeuralChaosTransform(cfg=chaos_cfg, input_dim=embedding_dim)
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload, device


def default_eval_beta_from_payload(payload: dict[str, Any]) -> float:
    train_cfg = payload.get("train_config", {}) or {}
    beta_eval = float(train_cfg.get("beta_eval", 0.0) or 0.0)
    if beta_eval > 0.0:
        return beta_eval

    beta_schedule = str(train_cfg.get("beta_schedule", "")).lower()
    if beta_schedule == "fixed":
        return float(train_cfg.get("beta_fixed_value", payload["chaos_config"]["beta_end"]))
    return float(payload["chaos_config"]["beta_end"])


def _template_builders(
    model: KeyedNeuralChaosTransform,
    device: torch.device,
    key_dim: int,
    beta: float,
) -> tuple[Callable, Callable]:
    cache: dict[tuple[str, str, str, str], dict[str, np.ndarray]] = {}

    def _forward(record, user_id: str, version_id: str, master_key: str) -> dict[str, np.ndarray]:
        cache_key = (str(record.image_path), str(user_id), str(version_id), str(master_key))
        if cache_key not in cache:
            embedding = torch.from_numpy(np.asarray(record.norm_embedding, dtype=np.float32)).unsqueeze(0).to(device)
            key_bits = torch.from_numpy(derive_key_bits(user_id, version_id, master_key, key_dim)).unsqueeze(0).to(device)
            with torch.no_grad():
                outputs = model(embedding, key_bits, beta=beta)
            cache[cache_key] = {
                "continuous": outputs["normalized_template"].squeeze(0).detach().cpu().numpy().astype(np.float32),
                "binary": outputs["binary_code"].squeeze(0).detach().cpu().numpy().astype(np.int8),
            }
        return cache[cache_key]

    def continuous_builder(record, user_id: str, version_id: str, master_key: str) -> np.ndarray:
        return _forward(record, user_id, version_id, master_key)["continuous"]

    def binary_builder(record, user_id: str, version_id: str, master_key: str) -> np.ndarray:
        return _forward(record, user_id, version_id, master_key)["binary"]

    return continuous_builder, binary_builder


def _evaluate_one_space(
    grouped,
    template_builder: Callable,
    distance_fn: Callable,
    version_id: str,
    revocation_version_id: str,
    master_key: str,
) -> dict[str, object]:
    genuine, impostor = evaluate_same_version_matching(grouped, template_builder, distance_fn, version_id, master_key)
    unknown_key = evaluate_unknown_key_attack(grouped, template_builder, distance_fn, version_id, master_key)
    stolen_key = evaluate_stolen_key_attack(grouped, template_builder, distance_fn, version_id, master_key)
    revocation = evaluate_cross_version_linkability(
        grouped,
        template_builder,
        distance_fn,
        version_a=version_id,
        version_b=revocation_version_id,
        master_key=master_key,
    )
    return {
        "same_key": compare_distance_sets(genuine, impostor, negative_name="impostor"),
        "unknown_key": compare_distance_sets(genuine, unknown_key, negative_name="attack"),
        "stolen_key": compare_distance_sets(genuine, stolen_key, negative_name="attack"),
        "revocation": revocation,
    }


def _trajectory_growth(states_a: list[torch.Tensor], states_b: list[torch.Tensor]) -> np.ndarray:
    if len(states_a) < 2:
        batch_size = states_a[0].shape[0]
        return np.zeros(batch_size, dtype=np.float32)

    stack_a = torch.stack(states_a, dim=1)
    stack_b = torch.stack(states_b, dim=1)
    deltas = torch.linalg.norm(stack_a - stack_b, dim=-1).clamp_min(1e-6)
    growth = torch.log(deltas[:, 1:] / deltas[:, :-1]).mean(dim=1)
    return growth.detach().cpu().numpy().astype(np.float32)


def evaluate_key_sensitivity(
    model: KeyedNeuralChaosTransform,
    records,
    device: torch.device,
    key_dim: int,
    version_id: str,
    master_key: str,
    flip_counts: tuple[int, ...] = (1, 5),
    max_records: int = 256,
    beta: float = 12.0,
) -> dict[str, object]:
    subset = list(records[: int(max_records)]) if max_records > 0 else list(records)
    if not subset:
        return {"num_records": 0}

    embeddings_np = np.stack([np.asarray(record.norm_embedding, dtype=np.float32) for record in subset]).astype(np.float32)
    base_keys_np = np.stack(
        [derive_key_bits(record.user_id, version_id, master_key, key_dim) for record in subset]
    ).astype(np.float32)

    embeddings = torch.from_numpy(embeddings_np).to(device)
    base_keys = torch.from_numpy(base_keys_np).to(device)

    with torch.no_grad():
        base_outputs = model(embeddings, base_keys, beta=beta)

    summary: dict[str, object] = {"num_records": len(subset)}
    base_cont = base_outputs["normalized_template"]
    base_bin = base_outputs["binary_code"]

    for flips in flip_counts:
        neighbor_keys_np = np.stack(
            [
                flip_key_bits_numpy(
                    base_keys_np[index],
                    flips,
                    salt=f"{subset[index].user_id}::{subset[index].image_path}::{flips}",
                )
                for index in range(len(subset))
            ]
        ).astype(np.float32)
        neighbor_keys = torch.from_numpy(neighbor_keys_np).to(device)
        with torch.no_grad():
            neighbor_outputs = model(embeddings, neighbor_keys, beta=beta)

        continuous_distance = 1.0 - torch.sum(
            base_cont * neighbor_outputs["normalized_template"],
            dim=1,
        )
        binary_distance = torch.mean((base_bin != neighbor_outputs["binary_code"]).float(), dim=1)
        lyapunov_proxy = _trajectory_growth(base_outputs["state_sequence"], neighbor_outputs["state_sequence"])

        summary[f"flip_{int(flips)}_bit"] = {
            "continuous_distance": summarize_values(continuous_distance.detach().cpu().numpy().astype(np.float32)),
            "binary_distance": summarize_values(binary_distance.detach().cpu().numpy().astype(np.float32)),
            "lyapunov_proxy": summarize_values(np.asarray(lyapunov_proxy, dtype=np.float32)),
        }

    return summary


def evaluate_transform_model(
    model: KeyedNeuralChaosTransform,
    embeddings_path: Path,
    device: torch.device,
    key_dim: int,
    master_key: str,
    version_id: str,
    revocation_version_id: str,
    beta: float,
    flip_counts: tuple[int, ...] = (1, 5),
    max_key_sensitivity_records: int = 256,
) -> dict[str, object]:
    records = load_embedding_records(Path(embeddings_path))
    grouped = group_records_by_user(records)
    continuous_builder, binary_builder = _template_builders(model, device, key_dim=key_dim, beta=beta)

    continuous = _evaluate_one_space(
        grouped=grouped,
        template_builder=continuous_builder,
        distance_fn=cosine_distance,
        version_id=version_id,
        revocation_version_id=revocation_version_id,
        master_key=master_key,
    )
    binary = _evaluate_one_space(
        grouped=grouped,
        template_builder=binary_builder,
        distance_fn=binary_hamming_distance,
        version_id=version_id,
        revocation_version_id=revocation_version_id,
        master_key=master_key,
    )
    key_sensitivity = evaluate_key_sensitivity(
        model=model,
        records=records,
        device=device,
        key_dim=key_dim,
        version_id=version_id,
        master_key=master_key,
        flip_counts=flip_counts,
        max_records=max_key_sensitivity_records,
        beta=beta,
    )

    return {
        "embeddings_path": str(embeddings_path),
        "num_records": int(len(records)),
        "num_users": int(len(grouped)),
        "beta_eval": float(beta),
        "continuous": continuous,
        "binary": binary,
        "key_sensitivity": key_sensitivity,
    }


def payload_to_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "experiment_name": payload.get("experiment_name"),
        "epoch": payload.get("epoch"),
        "best_binary_same_key_eer": payload.get("best_binary_same_key_eer"),
        "default_eval_beta": default_eval_beta_from_payload(payload),
        "embedding_config": dataclass_to_dict(payload.get("embedding_config", {})),
        "chaos_config": dataclass_to_dict(payload.get("chaos_config", {})),
        "train_config": dataclass_to_dict(payload.get("train_config", {})),
    }
