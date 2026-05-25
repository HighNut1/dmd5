"""Handcrafted local patch descriptors around minutiae or ORB keypoints."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import BIO_ROOT, ROOT, write_json


def _hog_like(patch: np.ndarray, cells: int = 4, bins: int = 8) -> np.ndarray:
    patch = patch.astype(np.float32) / 255.0
    gy, gx = np.gradient(patch)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + np.pi) % np.pi
    h, w = patch.shape
    cell_h = max(h // cells, 1)
    cell_w = max(w // cells, 1)
    feats: list[float] = []
    for cy in range(cells):
        for cx in range(cells):
            y0 = cy * cell_h
            x0 = cx * cell_w
            y1 = h if cy == cells - 1 else min((cy + 1) * cell_h, h)
            x1 = w if cx == cells - 1 else min((cx + 1) * cell_w, w)
            m = mag[y0:y1, x0:x1].reshape(-1)
            a = ang[y0:y1, x0:x1].reshape(-1)
            hist, _ = np.histogram(a, bins=bins, range=(0.0, np.pi), weights=m)
            feats.extend(hist.tolist())
    vec = np.asarray(feats, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else vec


def _raw_downsample(patch: np.ndarray, size: int = 8) -> np.ndarray:
    import cv2  # type: ignore

    small = cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    small = small - float(np.mean(small))
    norm = float(np.linalg.norm(small))
    return (small.reshape(-1) / norm).astype(np.float32) if norm > 1e-9 else small.reshape(-1).astype(np.float32)


def _extract_patch(img: np.ndarray, x: float, y: float, angle: float, patch_size: int, rotate: bool) -> np.ndarray | None:
    import cv2  # type: ignore

    h, w = img.shape[:2]
    half = patch_size / 2.0
    if x < half or y < half or x >= w - half or y >= h - half:
        return None
    if rotate and angle >= 0:
        mat = cv2.getRotationMatrix2D((float(x), float(y)), float(angle), 1.0)
        img = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    patch = cv2.getRectSubPix(img, (patch_size, patch_size), (float(x), float(y)))
    return patch if patch is not None else None


def run(config: dict[str, Any], tool_audit: dict[str, Any]) -> dict[str, Any]:
    import cv2  # type: ignore

    kp_path = ROOT / "local_features/opencv_keypoints_orb_db1.npz"
    if not kp_path.exists():
        raise FileNotFoundError(kp_path)
    data = np.load(kp_path, allow_pickle=True)
    image_paths = [str(x) for x in data["image_paths"].tolist()]
    keypoints = data["keypoints"].tolist()

    params = config.get("local_patch", {})
    patch_size = int(params.get("patch_size", 32))
    max_patches = int(params.get("max_patches_per_image", 64))
    rotate = bool(params.get("orientation_normalized", True))

    descriptor_arrays: list[np.ndarray] = []
    xy_arrays: list[np.ndarray] = []
    aggregate_vectors: list[np.ndarray] = []
    failed_images: list[str] = []
    patch_counts: list[int] = []
    contrast_values: list[float] = []

    for rel_path, kp_arr in zip(image_paths, keypoints):
        img = cv2.imread(str(BIO_ROOT / rel_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            failed_images.append(rel_path)
            descriptor_arrays.append(np.zeros((0, 192), dtype=np.float32))
            xy_arrays.append(np.zeros((0, 2), dtype=np.float32))
            aggregate_vectors.append(np.zeros((386,), dtype=np.float32))
            patch_counts.append(0)
            contrast_values.append(0.0)
            continue
        img = cv2.equalizeHist(img)
        descs: list[np.ndarray] = []
        xys: list[list[float]] = []
        for row in np.asarray(kp_arr, dtype=np.float32)[:max_patches]:
            patch = _extract_patch(img, float(row[0]), float(row[1]), float(row[2]), patch_size, rotate)
            if patch is None:
                continue
            vec = np.concatenate([_hog_like(patch), _raw_downsample(patch)], axis=0).astype(np.float32)
            descs.append(vec)
            xys.append([float(row[0]), float(row[1])])
        if descs:
            dmat = np.vstack(descs).astype(np.float32)
            mean = dmat.mean(axis=0)
            std = dmat.std(axis=0)
        else:
            dmat = np.zeros((0, 192), dtype=np.float32)
            mean = np.zeros((192,), dtype=np.float32)
            std = np.zeros((192,), dtype=np.float32)
        contrast = float(np.std(img) / 255.0)
        aggregate = np.concatenate(
            [mean, std, np.asarray([len(descs) / max(max_patches, 1), contrast], dtype=np.float32)],
            axis=0,
        )
        descriptor_arrays.append(dmat)
        xy_arrays.append(np.asarray(xys, dtype=np.float32) if xys else np.zeros((0, 2), dtype=np.float32))
        aggregate_vectors.append(aggregate.astype(np.float32))
        patch_counts.append(int(dmat.shape[0]))
        contrast_values.append(contrast)

    np.savez_compressed(
        ROOT / "local_features/local_patch_descriptors.npz",
        image_paths=np.asarray(image_paths, dtype=object),
        patch_descriptors=np.asarray(descriptor_arrays, dtype=object),
        patch_xy=np.asarray(xy_arrays, dtype=object),
        patch_aggregate=np.vstack(aggregate_vectors).astype(np.float32) if aggregate_vectors else np.zeros((0, 386), dtype=np.float32),
        descriptor_type=np.asarray(["hog_like_plus_raw8x8"], dtype=object),
    )
    too_few = int(sum(1 for c in patch_counts if c < int(params.get("too_few_patch_threshold", 8))))
    payload = {
        "source": "opencv_orb_keypoints" if image_paths else "none",
        "patch_size": patch_size,
        "orientation_normalized_when_angle_available": rotate,
        "descriptor": "HOG-like 4x4x8 plus raw 8x8 intensity",
        "lbp_used": False,
        "images_processed": len(image_paths),
        "failed_images": failed_images,
        "failed_image_count": len(failed_images),
        "patches_per_image_min": min(patch_counts) if patch_counts else 0,
        "patches_per_image_mean": float(np.mean(patch_counts)) if patch_counts else 0.0,
        "patches_per_image_median": float(np.median(patch_counts)) if patch_counts else 0.0,
        "patches_per_image_max": max(patch_counts) if patch_counts else 0,
        "images_with_too_few_keypoints": too_few,
        "mean_patch_contrast": float(np.mean(contrast_values)) if contrast_values else 0.0,
        "no_training": True,
    }
    write_json(ROOT / "results/local_patch_descriptor_report.json", payload)
    return payload

