from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any


CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent
REPO_ROOT = BIO_ROOT.parent

TRAIN_DIR = BIO_ROOT / "data" / "processed" / "FVC2004enhance" / "train"
TEST_DIR = BIO_ROOT / "data" / "processed" / "FVC2004core" / "test"

CHECKPOINT_DIR = CURRENT_DIR / "checkpoints"
RESULT_DIR = CURRENT_DIR / "results"
EMBEDDING_RESULT_DIR = RESULT_DIR / "embeddings"
TEMPLATE_RESULT_DIR = RESULT_DIR / "templates"
SECURITY_RESULT_DIR = RESULT_DIR / "security"
REPORT_RESULT_DIR = RESULT_DIR / "reports"
SCRIPT_DIR = CURRENT_DIR / "scripts"

DEFAULT_EXPERIMENT_NAME = "arcface_resnet50_512d"
DEFAULT_MASTER_KEY = "chaotic_system_2_master_key"
DEFAULT_VERSION_ID = "v1"
DEFAULT_REVOCATION_VERSION_ID = "v2"
DEFAULT_CHAOS_MAP = "logistic"

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class EmbeddingTrainConfig:
    experiment_name: str = DEFAULT_EXPERIMENT_NAME
    embedding_dim: int = 512
    arcface_margin: float = 0.5
    arcface_scale: float = 64.0
    epochs: int = 40
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    pretrained: bool = True
    label_smoothing: float = 0.0
    balanced_batch: bool = True
    identities_per_batch: int = 4
    instances_per_identity: int = 8
    eval_every: int = 1
    seed: int = 42
    train_dir: Path = TRAIN_DIR
    test_dir: Path = TEST_DIR


@dataclass(frozen=True)
class ExportConfig:
    embedding_file_prefix: str = "embeddings"
    batch_size: int = 64
    num_workers: int = 4
    seed: int = 42
    output_dir: Path = EMBEDDING_RESULT_DIR


@dataclass(frozen=True)
class ChaosConfig:
    map_name: str = DEFAULT_CHAOS_MAP
    burn_in: int = 256
    sequence_eps: float = 1e-6
    lyapunov_burn_in: int = 1000
    lyapunov_num_steps: int = 5000


@dataclass(frozen=True)
class IoMConfig:
    window_size: int = 8
    stride: int = 4
    selector: str = "argmax"


@dataclass(frozen=True)
class RNLSHConfig:
    projection_dim: int = 512
    num_hyperplanes: int = 256
    bucket_bits: int = 4
    normalize_projected: bool = True


@dataclass(frozen=True)
class SecurityEvalConfig:
    master_key: str = DEFAULT_MASTER_KEY
    version_id: str = DEFAULT_VERSION_ID
    revocation_version_id: str = DEFAULT_REVOCATION_VERSION_ID
    save_attack_details: bool = False


def ensure_runtime_dirs() -> None:
    for path in (
        CHECKPOINT_DIR,
        RESULT_DIR,
        EMBEDDING_RESULT_DIR,
        TEMPLATE_RESULT_DIR,
        SECURITY_RESULT_DIR,
        REPORT_RESULT_DIR,
        SCRIPT_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def checkpoint_path(experiment_name: str = DEFAULT_EXPERIMENT_NAME) -> Path:
    return CHECKPOINT_DIR / f"{experiment_name}_best_embedding_model.pth"


def embedding_eval_path(experiment_name: str = DEFAULT_EXPERIMENT_NAME) -> Path:
    return REPORT_RESULT_DIR / f"{experiment_name}_embedding_eval_summary.json"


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
