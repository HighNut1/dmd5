from __future__ import annotations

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

from bio.chaotic_system_cui_3_v1.chaos_nn.chaotic_transform_model import ChaoticTransformModel
from bio.chaotic_system_cui_3_v1.chaos_nn.key_encoder import HashKeyGenerator
from bio.chaotic_system_cui_3_v1.chaos_nn.lyapunov import trajectory_growth
from bio.chaotic_system_cui_3_v1.config import ChaosModelConfig, EmbeddingConfig
from bio.chaotic_system_cui_3_v1.data.protocol import (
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


def build_model_from_checkpoint(
    checkpoint: Path,
    device: torch.device | None = None,
) -> tuple[ChaoticTransformModel, dict[str, Any], torch.device]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(Path(checkpoint), map_location=device)
    cfg = ChaosModelConfig(**payload["model_config"])
    model = ChaoticTransformModel(cfg=cfg, num_classes=int(payload.get("num_classes", 0)))
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    return model, payload, device


def _record_embedding(record, use_normalized_embedding: bool) -> np.ndarray:
    return record.norm_embedding if use_normalized_embedding else record.embedding


def template_builders(
    model: ChaoticTransformModel,
    device: torch.device,
    key_generator: HashKeyGenerator,
    use_normalized_embedding: bool = True,
) -> tuple[Callable, Callable]:
    cache: dict[tuple[str, str, str, str], dict[str, np.ndarray]] = {}

    def _forward(record, user_id: str, version_id: str, master_key: str) -> dict[str, np.ndarray]:
        cache_key = (str(record.image_path), str(user_id), str(version_id), str(master_key))
        if cache_key not in cache:
            generator = HashKeyGenerator(key_dim=key_generator.key_dim, master_key=master_key)
            z_np = _record_embedding(record, use_normalized_embedding)
            key_np = generator.key(user_id, version_id)
            z = torch.from_numpy(np.asarray(z_np, dtype=np.float32)).unsqueeze(0).to(device)
            key_vec = torch.from_numpy(key_np.astype(np.float32)).unsqueeze(0).to(device)
            with torch.no_grad():
                outputs = model(z, key_vec, return_trajectory=False)
            cache[cache_key] = {
                "continuous": outputs["protected_embedding"].squeeze(0).detach().cpu().numpy().astype(np.float32),
                "binary": outputs["binary_template"].squeeze(0).detach().cpu().numpy().astype(np.int8),
            }
        return cache[cache_key]

    def continuous(record, user_id: str, version_id: str, master_key: str) -> np.ndarray:
        return _forward(record, user_id, version_id, master_key)["continuous"]

    def binary(record, user_id: str, version_id: str, master_key: str) -> np.ndarray:
        return _forward(record, user_id, version_id, master_key)["binary"]

    return continuous, binary


def evaluate_one_space(
    grouped,
    template_builder: Callable,
    distance_fn: Callable,
    version_id: str,
    revocation_version_id: str,
    master_key: str,
) -> dict[str, object]:
    genuine, impostor = evaluate_same_version_matching(
        grouped, template_builder, distance_fn, version_id=version_id, master_key=master_key
    )
    unknown = evaluate_unknown_key_attack(grouped, template_builder, distance_fn, version_id, master_key)
    stolen = evaluate_stolen_key_attack(grouped, template_builder, distance_fn, version_id, master_key)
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
        "unknown_key": compare_distance_sets(genuine, unknown, negative_name="attack"),
        "stolen_key": compare_distance_sets(genuine, stolen, negative_name="attack"),
        "revocation": revocation,
    }


def evaluate_key_sensitivity(
    model: ChaoticTransformModel,
    records,
    device: torch.device,
    key_generator: HashKeyGenerator,
    version_id: str,
    master_key: str,
    use_normalized_embedding: bool = True,
    flip_counts: tuple[int, ...] = (1, 5),
    max_records: int = 256,
) -> dict[str, object]:
    subset = list(records[: int(max_records)]) if max_records > 0 else list(records)
    if not subset:
        return {"num_records": 0}

    z_np = np.stack([_record_embedding(record, use_normalized_embedding) for record in subset]).astype(np.float32)
    base_keys = np.stack([key_generator.key(record.user_id, version_id) for record in subset]).astype(np.float32)
    z = torch.from_numpy(z_np).to(device)
    key_base = torch.from_numpy(base_keys).to(device)

    with torch.no_grad():
        base_outputs = model(z, key_base, return_trajectory=True)

    summary: dict[str, object] = {"num_records": int(len(subset))}
    for flips in flip_counts:
        near_keys = np.stack(
            [
                key_generator.nearby_key(
                    record.user_id,
                    version_id,
                    num_flips=int(flips),
                    salt=f"{record.user_id}::{record.image_path}::{flips}",
                )
                for record in subset
            ]
        ).astype(np.float32)
        key_near = torch.from_numpy(near_keys).to(device)
        with torch.no_grad():
            near_outputs = model(z, key_near, return_trajectory=True)

        continuous_distance = 1.0 - torch.sum(
            base_outputs["protected_embedding"] * near_outputs["protected_embedding"],
            dim=1,
        )
        binary_distance = torch.mean(
            (base_outputs["binary_template"] != near_outputs["binary_template"]).float(),
            dim=1,
        )
        growth = trajectory_growth(base_outputs["states"], near_outputs["states"])
        summary[f"flip_{int(flips)}_bit"] = {
            "continuous_distance": summarize_values(continuous_distance.detach().cpu().numpy().astype(np.float32)),
            "binary_distance": summarize_values(binary_distance.detach().cpu().numpy().astype(np.float32)),
            "lyapunov_proxy": summarize_values(growth),
        }
    return summary


def evaluate_transform_model(
    model: ChaoticTransformModel,
    embeddings_path: Path,
    device: torch.device,
    key_dim: int,
    master_key: str,
    version_id: str,
    revocation_version_id: str,
    use_normalized_embedding: bool = True,
    max_records: int = 0,
    max_key_sensitivity_records: int = 256,
    flip_counts: tuple[int, ...] = (1, 5),
) -> dict[str, object]:
    records = load_embedding_records(Path(embeddings_path), max_records=max_records)
    grouped = group_records_by_user(records)
    key_generator = HashKeyGenerator(key_dim=key_dim, master_key=master_key)
    continuous_builder, binary_builder = template_builders(
        model,
        device,
        key_generator=key_generator,
        use_normalized_embedding=use_normalized_embedding,
    )
    continuous = evaluate_one_space(
        grouped,
        continuous_builder,
        cosine_distance,
        version_id=version_id,
        revocation_version_id=revocation_version_id,
        master_key=master_key,
    )
    binary = evaluate_one_space(
        grouped,
        binary_builder,
        binary_hamming_distance,
        version_id=version_id,
        revocation_version_id=revocation_version_id,
        master_key=master_key,
    )
    key_sensitivity = evaluate_key_sensitivity(
        model=model,
        records=records,
        device=device,
        key_generator=key_generator,
        version_id=version_id,
        master_key=master_key,
        use_normalized_embedding=use_normalized_embedding,
        flip_counts=flip_counts,
        max_records=max_key_sensitivity_records,
    )
    return {
        "embeddings_path": str(embeddings_path),
        "num_records": int(len(records)),
        "num_users": int(len(grouped)),
        "continuous": continuous,
        "binary": binary,
        "key_sensitivity": key_sensitivity,
    }


def evaluate_checkpoint(
    checkpoint: Path,
    embeddings_path: Path | None,
    master_key: str,
    version_id: str,
    revocation_version_id: str,
    device: torch.device | None = None,
    max_records: int = 0,
    max_key_sensitivity_records: int = 256,
) -> dict[str, object]:
    model, payload, runtime_device = build_model_from_checkpoint(checkpoint, device=device)
    embedding_cfg = payload.get("embedding_config", {})
    if embeddings_path is None:
        embeddings_path = Path(embedding_cfg.get("test_embeddings_path", EmbeddingConfig().test_embeddings_path))
    summary = evaluate_transform_model(
        model=model,
        embeddings_path=Path(embeddings_path),
        device=runtime_device,
        key_dim=int(payload["model_config"]["key_dim"]),
        master_key=master_key,
        version_id=version_id,
        revocation_version_id=revocation_version_id,
        use_normalized_embedding=bool(embedding_cfg.get("use_normalized_embedding", True)),
        max_records=max_records,
        max_key_sensitivity_records=max_key_sensitivity_records,
    )
    summary["checkpoint"] = str(checkpoint)
    summary["device"] = str(runtime_device)
    summary["stage"] = payload.get("stage_name")
    summary["epoch"] = payload.get("epoch")
    summary["best_metric"] = payload.get("best_metric")
    return summary

