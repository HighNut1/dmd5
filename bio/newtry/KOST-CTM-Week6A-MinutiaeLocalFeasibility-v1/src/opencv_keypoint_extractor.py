"""OpenCV ORB keypoint extraction for DB1 diagnostic local descriptors."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import ROOT, write_json
from .db1_image_loader import image_inventory


def _empty_desc() -> np.ndarray:
    return np.zeros((0, 32), dtype=np.uint8)


def run(config: dict[str, Any], tool_audit: dict[str, Any]) -> dict[str, Any]:
    output = ROOT / "local_features/opencv_keypoints_orb_db1.npz"
    if not tool_audit.get("opencv_orb_available"):
        np.savez_compressed(
            output,
            image_paths=np.asarray([], dtype=object),
            keypoints=np.asarray([], dtype=object),
            descriptors=np.asarray([], dtype=object),
        )
        payload = {
            "detector": "ORB",
            "opencv_orb_available": False,
            "images_processed": 0,
            "failed_images": [],
            "mean_keypoints": 0.0,
            "descriptor_shape": [0, 32],
            "no_training": True,
        }
        write_json(ROOT / "results/opencv_keypoint_extractor_report.json", payload)
        return payload

    import cv2  # type: ignore

    params = config.get("opencv_orb", {})
    nfeatures = int(params.get("nfeatures", 384))
    keep = int(params.get("keep_keypoints", 128))
    orb = cv2.ORB_create(
        nfeatures=nfeatures,
        scaleFactor=float(params.get("scaleFactor", 1.2)),
        nlevels=int(params.get("nlevels", 8)),
        edgeThreshold=int(params.get("edgeThreshold", 16)),
        patchSize=int(params.get("patchSize", 31)),
        fastThreshold=int(params.get("fastThreshold", 10)),
    )

    max_images = config.get("_runtime", {}).get("max_images")
    images = image_inventory(config, max_images=max_images)
    image_paths: list[str] = []
    keypoint_arrays: list[np.ndarray] = []
    descriptor_arrays: list[np.ndarray] = []
    failed_images: list[str] = []
    counts: list[int] = []

    for item in images:
        image_paths.append(item["rel_path"])
        img = cv2.imread(str(item["path"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            failed_images.append(item["rel_path"])
            keypoint_arrays.append(np.zeros((0, 7), dtype=np.float32))
            descriptor_arrays.append(_empty_desc())
            counts.append(0)
            continue
        if bool(params.get("equalize_hist", True)):
            img = cv2.equalizeHist(img)
        kps, desc = orb.detectAndCompute(img, None)
        kps = list(kps or [])
        if desc is None:
            desc = _empty_desc()
        order = np.argsort([-float(k.response) for k in kps]) if kps else np.asarray([], dtype=np.int64)
        order = order[:keep]
        selected = [kps[int(i)] for i in order]
        if len(order) and desc.shape[0] >= len(kps):
            desc = desc[order]
        else:
            desc = _empty_desc()
        arr = np.asarray(
            [
                [kp.pt[0], kp.pt[1], kp.angle if math.isfinite(kp.angle) else -1.0, kp.response, kp.size, kp.octave, kp.class_id]
                for kp in selected
            ],
            dtype=np.float32,
        )
        if arr.size == 0:
            arr = np.zeros((0, 7), dtype=np.float32)
        keypoint_arrays.append(arr)
        descriptor_arrays.append(desc.astype(np.uint8, copy=False))
        counts.append(int(arr.shape[0]))

    np.savez_compressed(
        output,
        image_paths=np.asarray(image_paths, dtype=object),
        keypoints=np.asarray(keypoint_arrays, dtype=object),
        descriptors=np.asarray(descriptor_arrays, dtype=object),
        detector_params=np.asarray([params], dtype=object),
    )
    payload = {
        "detector": "ORB",
        "opencv_orb_available": True,
        "images_processed": len(image_paths),
        "failed_images": failed_images,
        "failed_image_count": len(failed_images),
        "keypoints_per_image_min": min(counts) if counts else 0,
        "keypoints_per_image_mean": float(np.mean(counts)) if counts else 0.0,
        "keypoints_per_image_median": float(np.median(counts)) if counts else 0.0,
        "keypoints_per_image_max": max(counts) if counts else 0,
        "descriptor_shape": [None, 32],
        "detector_params_fixed": params,
        "no_training": True,
    }
    write_json(ROOT / "results/opencv_keypoint_extractor_report.json", payload)
    return payload

