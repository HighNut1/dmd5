from __future__ import annotations

import hashlib
import os
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str | None:
    path = Path(path)
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(int(chunk_size))
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def file_hash_record(path: Path) -> dict[str, Any]:
    path = Path(path)
    record: dict[str, Any] = {
        "path": str(path),
        "found": bool(path.exists() and path.is_file()),
        "sha256": None,
        "size_bytes": None,
        "modified_time": None,
    }
    if record["found"]:
        stat = path.stat()
        record.update(
            {
                "sha256": sha256_file(path),
                "size_bytes": int(stat.st_size),
                "modified_time": float(stat.st_mtime),
            }
        )
    return record


def set_determinism(seed: int) -> dict[str, Any]:
    seed = int(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    deterministic_algorithms_requested = False
    deterministic_algorithms_error = ""
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        deterministic_algorithms_requested = True
    except Exception as exc:  # pragma: no cover - depends on torch build.
        deterministic_algorithms_error = repr(exc)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return {
        "seed": seed,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "random_seed_set": True,
        "numpy_seed_set": True,
        "torch_manual_seed_set": True,
        "torch_cuda_manual_seed_all_set": bool(torch.cuda.is_available()),
        "torch_deterministic_algorithms_enabled": bool(torch.are_deterministic_algorithms_enabled()),
        "torch_deterministic_algorithms_requested_warn_only": deterministic_algorithms_requested,
        "torch_deterministic_algorithms_error": deterministic_algorithms_error,
        "cudnn_deterministic": bool(getattr(torch.backends.cudnn, "deterministic", False)),
        "cudnn_benchmark": bool(getattr(torch.backends.cudnn, "benchmark", False)),
    }


def runtime_environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda": getattr(torch.version, "cuda", None),
        "cudnn": torch.backends.cudnn.version() if hasattr(torch.backends, "cudnn") else None,
        "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
    }
