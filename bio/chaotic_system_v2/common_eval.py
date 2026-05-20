from __future__ import annotations

import importlib.util
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent
LEGACY_NEW_DIR = BIO_ROOT / "new"


def import_from_file(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create import spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


legacy_common_eval = import_from_file(
    "bio_chaotic_system_v2_legacy_common_eval",
    LEGACY_NEW_DIR / "common_eval.py",
)

TEST_DIR = legacy_common_eval.TEST_DIR
TEST_FILENAME_PATTERN = legacy_common_eval.TEST_FILENAME_PATTERN
TRAIN_DIR = legacy_common_eval.TRAIN_DIR
CACHE_PATH = legacy_common_eval.CACHE_PATH
MODEL_WEIGHTS = legacy_common_eval.MODEL_WEIGHTS

build_context = legacy_common_eval.build_context
get_local_expansion_module = legacy_common_eval.get_local_expansion_module
save_json = legacy_common_eval.save_json
fmt_pct = legacy_common_eval.fmt_pct
fmt_float = legacy_common_eval.fmt_float
