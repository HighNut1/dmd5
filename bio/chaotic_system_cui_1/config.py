from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any


CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent
REPO_ROOT = BIO_ROOT.parent

SOURCE_ROOT = BIO_ROOT / "chaotic_system_2"
SOURCE_CHECKPOINT = SOURCE_ROOT / "checkpoints" / "arcface_resnet50_512d_best_embedding_model.pth"
SOURCE_TRAIN_EMBEDDINGS = SOURCE_ROOT / "results" / "embeddings" / "train_embeddings.npz"
SOURCE_TEST_EMBEDDINGS = SOURCE_ROOT / "results" / "embeddings" / "test_embeddings.npz"

RESULT_DIR = CURRENT_DIR / "results"
CHECKPOINT_DIR = RESULT_DIR / "checkpoints"
REPORT_RESULT_DIR = RESULT_DIR / "reports"
TEMPLATE_RESULT_DIR = RESULT_DIR / "templates"

DEFAULT_EXPERIMENT_NAME = "keyed_neural_chaos_v1"
DEFAULT_MASTER_KEY = "chaotic_system_cui_1_master_key"
DEFAULT_VERSION_ID = "v1"
DEFAULT_REVOCATION_VERSION_ID = "v2"


@dataclass(frozen=True)
class EmbeddingCacheConfig:
    train_embeddings_path: Path = SOURCE_TRAIN_EMBEDDINGS
    test_embeddings_path: Path = SOURCE_TEST_EMBEDDINGS
    embedding_dim: int = 512
    use_normalized_embedding: bool = True


@dataclass(frozen=True)
class ChaosTransformConfig:
    key_dim: int = 128
    key_hidden_dim: int = 256
    state_dim: int = 512
    template_dim: int = 512
    num_steps: int = 4
    residual_alpha: float = 0.35
    mu_min: float = 3.6
    mu_max: float = 4.0
    beta_start: float = 1.0
    beta_end: float = 12.0


@dataclass(frozen=True)
class TrainConfig:
    experiment_name: str = DEFAULT_EXPERIMENT_NAME
    epochs: int = 30
    batch_size: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 0
    seed: int = 42
    grad_clip_norm: float = 5.0
    eval_every: int = 1
    max_train_samples: int = 0
    beta_schedule: str = "linear"
    beta_hold_ratio: float = 0.0
    beta_fixed_value: float = 4.0
    beta_eval: float = 0.0
    near_key_flips: int = 2
    triplet_margin: float = 0.20
    unlink_margin: float = 0.45
    key_margin: float = 0.30
    lyapunov_target: float = 0.02
    match_weight: float = 1.0
    triplet_weight: float = 1.0
    unlink_weight: float = 0.7
    key_weight: float = 0.5
    lyapunov_weight: float = 0.1
    decor_weight: float = 0.02
    quant_weight: float = 0.01
    balance_weight: float = 0.01
    hamming_match_weight: float = 0.0
    hamming_negative_weight: float = 0.0
    hamming_key_weight: float = 0.0
    hamming_impostor_margin: float = 0.24
    hamming_key_margin: float = 0.18


@dataclass(frozen=True)
class EvalConfig:
    master_key: str = DEFAULT_MASTER_KEY
    version_id: str = DEFAULT_VERSION_ID
    revocation_version_id: str = DEFAULT_REVOCATION_VERSION_ID
    key_sensitivity_flip_counts: tuple[int, ...] = (1, 5)
    max_key_sensitivity_records: int = 256


def ensure_runtime_dirs() -> None:
    for path in (RESULT_DIR, CHECKPOINT_DIR, REPORT_RESULT_DIR, TEMPLATE_RESULT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def checkpoint_path(experiment_name: str = DEFAULT_EXPERIMENT_NAME) -> Path:
    return CHECKPOINT_DIR / f"{experiment_name}.pth"


def last_checkpoint_path(experiment_name: str = DEFAULT_EXPERIMENT_NAME) -> Path:
    return CHECKPOINT_DIR / f"{experiment_name}.last.pth"


def report_path(experiment_name: str = DEFAULT_EXPERIMENT_NAME) -> Path:
    return REPORT_RESULT_DIR / f"{experiment_name}_train_report.json"


def eval_report_path(experiment_name: str = DEFAULT_EXPERIMENT_NAME) -> Path:
    return REPORT_RESULT_DIR / f"{experiment_name}_eval_summary.json"


def dataclass_to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return dataclass_to_dict(asdict(obj))
    if isinstance(obj, dict):
        return {str(key): dataclass_to_dict(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [dataclass_to_dict(value) for value in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


ensure_runtime_dirs()
