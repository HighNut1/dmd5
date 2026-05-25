"""Simple graph descriptors from minutiae or ORB keypoint geometry."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import BIO_ROOT, ROOT, write_json


def _graph_vector(points: np.ndarray, image_shape: tuple[int, int], q: int, k: int) -> np.ndarray:
    if points.size == 0:
        return np.zeros((50,), dtype=np.float32)
    pts = points[:q].astype(np.float32)
    xy = pts[:, :2]
    angle = pts[:, 2] if pts.shape[1] > 2 else np.full((pts.shape[0],), -1.0, dtype=np.float32)
    quality = pts[:, 3] if pts.shape[1] > 3 else np.ones((pts.shape[0],), dtype=np.float32)
    h, w = image_shape
    diag = float(np.sqrt(h * h + w * w))
    if len(xy) < 2:
        dist_hist = np.zeros(16, dtype=np.float32)
        nn_hist = np.zeros(16, dtype=np.float32)
        rel_angle_hist = np.zeros(8, dtype=np.float32)
    else:
        diff = xy[:, None, :] - xy[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=2)) / max(diag, 1e-9)
        tri = dist[np.triu_indices(len(xy), k=1)]
        dist_hist, _ = np.histogram(tri, bins=16, range=(0.0, 1.0), density=False)
        dist_sorted = np.sort(dist + np.eye(len(xy), dtype=np.float32) * 999.0, axis=1)
        nn = dist_sorted[:, : min(k, max(1, len(xy) - 1))].reshape(-1)
        nn_hist, _ = np.histogram(nn, bins=16, range=(0.0, 0.5), density=False)
        valid_angle = angle >= 0
        if valid_angle.sum() >= 2:
            aa = np.deg2rad(angle[valid_angle] % 180.0)
            rel = np.abs(aa[:, None] - aa[None, :])
            rel = np.minimum(rel, np.pi - rel)
            vals = rel[np.triu_indices(rel.shape[0], k=1)]
            rel_angle_hist, _ = np.histogram(vals, bins=8, range=(0.0, np.pi / 2), density=False)
        else:
            rel_angle_hist = np.zeros(8, dtype=np.float32)
    stats = np.asarray(
        [
            len(xy) / max(q, 1),
            float(np.mean(quality)) if len(quality) else 0.0,
            float(np.std(quality)) if len(quality) else 0.0,
            float(np.mean(xy[:, 0]) / max(w, 1)),
            float(np.mean(xy[:, 1]) / max(h, 1)),
            float(np.std(xy[:, 0]) / max(w, 1)),
            float(np.std(xy[:, 1]) / max(h, 1)),
            float(np.mean(angle[angle >= 0]) / 180.0) if np.any(angle >= 0) else 0.0,
            float(np.std(angle[angle >= 0]) / 180.0) if np.any(angle >= 0) else 0.0,
            1.0,
        ],
        dtype=np.float32,
    )
    vec = np.concatenate([dist_hist, nn_hist, rel_angle_hist, stats]).astype(np.float32)
    total = float(np.sum(np.abs(vec[:40])))
    if total > 1e-9:
        vec[:40] /= total
    return vec


def run(config: dict[str, Any]) -> dict[str, Any]:
    import cv2  # type: ignore

    kp_path = ROOT / "local_features/opencv_keypoints_orb_db1.npz"
    if not kp_path.exists():
        raise FileNotFoundError(kp_path)
    data = np.load(kp_path, allow_pickle=True)
    image_paths = [str(x) for x in data["image_paths"].tolist()]
    keypoints = data["keypoints"].tolist()
    params = config.get("graph_descriptor", {})
    q = int(params.get("top_q_points", 64))
    k = int(params.get("knn_k", 5))

    vectors: list[np.ndarray] = []
    counts: list[int] = []
    failed_images: list[str] = []
    for rel_path, kp_arr in zip(image_paths, keypoints):
        img = cv2.imread(str(BIO_ROOT / rel_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            failed_images.append(rel_path)
            vectors.append(np.zeros((50,), dtype=np.float32))
            counts.append(0)
            continue
        arr = np.asarray(kp_arr, dtype=np.float32)
        vectors.append(_graph_vector(arr, img.shape[:2], q=q, k=k))
        counts.append(int(min(arr.shape[0], q)))

    mat = np.vstack(vectors).astype(np.float32) if vectors else np.zeros((0, 50), dtype=np.float32)
    np.savez_compressed(
        ROOT / "local_features/minutiae_graph_descriptors.npz",
        image_paths=np.asarray(image_paths, dtype=object),
        graph_vectors=mat,
        source=np.asarray(["opencv_orb_keypoints_fallback"], dtype=object),
    )
    payload = {
        "source": "opencv_orb_keypoints_fallback",
        "top_q_points": q,
        "knn_k": k,
        "images_processed": len(image_paths),
        "failed_images": failed_images,
        "failed_image_count": len(failed_images),
        "points_per_image_min": min(counts) if counts else 0,
        "points_per_image_mean": float(np.mean(counts)) if counts else 0.0,
        "points_per_image_median": float(np.median(counts)) if counts else 0.0,
        "points_per_image_max": max(counts) if counts else 0,
        "descriptor_dim": int(mat.shape[1]) if mat.ndim == 2 else 0,
        "no_training": True,
    }
    write_json(ROOT / "results/minutiae_graph_descriptor_report.json", payload)
    return payload

