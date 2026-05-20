from __future__ import annotations

from pathlib import Path

from .common import write_json


def write_augmentation_policies(configs_dir: Path) -> dict[str, str]:
    safe_policy = {
        "name": "augmentation_policy_safe",
        "actual_augmentation_images_generated": False,
        "brightness": {"enabled": True, "range": [0.85, 1.15]},
        "contrast": {"enabled": True, "range": [0.85, 1.15]},
        "gaussian_noise": {"enabled": True, "std_range": [0.0, 0.025]},
        "blur": {"enabled": True, "sigma_range": [0.0, 0.8]},
        "small_rotation": {
            "enabled": "optional_only_if_prior_recomputed_after_augmentation",
            "degrees": [-5, 5],
        },
        "elastic_transform": {
            "enabled": False,
            "reason": "first version does not recommend elastic transform unless prior is recomputed after augmentation",
        },
        "prior_rule": "if geometry changes, regenerate orientation/quality prior from the augmented image or jointly transform image+prior",
    }
    ssl_policy = {
        "name": "augmentation_policy_ssl",
        "actual_augmentation_images_generated": False,
        "crop": {"enabled": True, "scale": [0.85, 1.0]},
        "contrast": {"enabled": True, "range": [0.7, 1.3]},
        "blur": {"enabled": True, "sigma_range": [0.0, 1.2]},
        "noise": {"enabled": True, "std_range": [0.0, 0.04]},
        "small_rotation": {"enabled": True, "degrees": [-8, 8]},
        "cutout": {"enabled": True, "max_fraction": 0.12},
        "prior_rule": "disable prior for SSL augmented views unless prior is recomputed from the augmented image or joint image+prior transform is used",
    }
    safe_path = configs_dir / "augmentation_policy_safe.json"
    ssl_path = configs_dir / "augmentation_policy_ssl.json"
    write_json(safe_path, safe_policy)
    write_json(ssl_path, ssl_policy)
    return {"safe_supervised_policy": str(safe_path), "ssl_policy": str(ssl_path)}

