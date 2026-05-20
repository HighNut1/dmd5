import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import numpy as np
from sklearn.metrics import roc_curve, auc


# ============================================================
# 1. 基础匹配函数
# ============================================================
def validate_binary_template(template: np.ndarray, name: str = "template") -> np.ndarray:
    """
    校验模板是否合法：
    - 必须是一维数组
    - 取值只能是 {-1, 1} 或 {0, 1}

    返回：
        numpy.ndarray
    """
    template = np.asarray(template)

    if template.ndim != 1:
        raise ValueError(f"{name} 必须是一维数组，当前 shape={template.shape}")

    unique_vals = set(np.unique(template).tolist())
    allowed_sets = [
        {-1, 1},
        {0, 1},
        {-1},
        {1},
        {0},
    ]

    if unique_vals not in allowed_sets:
        raise ValueError(
            f"{name} 取值非法，当前 unique={sorted(unique_vals)}，"
            f"只支持 {{-1,1}} 或 {{0,1}}"
        )

    return template


def normalized_hamming_distance(template_a: np.ndarray, template_b: np.ndarray) -> float:
    """
    计算归一化汉明距离，范围 [0, 1]。

    支持两种输入：
    - {-1, 1}
    - {0, 1}

    对于 {-1, 1}：
        dist = (G - dot(a, b)) / (2G)

    对于 {0, 1}：
        dist = mean(a != b)
    """
    template_a = validate_binary_template(template_a, "template_a")
    template_b = validate_binary_template(template_b, "template_b")

    if template_a.shape != template_b.shape:
        raise ValueError(
            f"template_a 与 template_b 维度不一致，"
            f"{template_a.shape} vs {template_b.shape}"
        )

    unique_vals = set(np.unique(np.concatenate([template_a, template_b])).tolist())
    g = len(template_a)

    # {-1, 1} 风格
    if unique_vals.issubset({-1, 1}):
        a = template_a.astype(np.int32)
        b = template_b.astype(np.int32)
        dot_val = int(np.dot(a, b))
        dist = (g - dot_val) / (2.0 * g)
        return float(dist)

    # {0, 1} 风格
    a = template_a.astype(np.int32)
    b = template_b.astype(np.int32)
    dist = np.mean(a != b)
    return float(dist)


def similarity_score_from_distance(distance: float) -> float:
    """
    将距离转换为“分数越大越相似”的形式。
    这里简单定义为 score = -distance
    """
    return -float(distance)


def verify_by_threshold(distance: float, threshold: float) -> bool:
    """
    基于距离阈值进行判决：
    - distance <= threshold -> accept
    - distance > threshold  -> reject
    """
    return float(distance) <= float(threshold)


# ============================================================
# 2. 批量分数处理
# ============================================================
def compute_distances_from_pairs(pairs) -> np.ndarray:
    """
    输入：
        pairs = [
            (template_a, template_b),
            ...
        ]

    输出：
        distances: np.ndarray shape [N]
    """
    distances = []
    for template_a, template_b in pairs:
        distances.append(normalized_hamming_distance(template_a, template_b))
    return np.array(distances, dtype=np.float32)


def build_binary_classification_arrays(
    genuine_distances: np.ndarray,
    impostor_distances: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    构建 ROC/EER 所需的：
    - y_true: genuine=1, impostor=0
    - y_score: score 越大越像 genuine，这里用 -distance
    """
    genuine_distances = np.asarray(genuine_distances, dtype=np.float32)
    impostor_distances = np.asarray(impostor_distances, dtype=np.float32)

    y_true = np.concatenate([
        np.ones_like(genuine_distances, dtype=np.int32),
        np.zeros_like(impostor_distances, dtype=np.int32)
    ])

    y_score = -np.concatenate([genuine_distances, impostor_distances]).astype(np.float32)
    return y_true, y_score


# ============================================================
# 3. ROC / EER / 阈值
# ============================================================
def compute_roc_eer_threshold(
    genuine_distances: np.ndarray,
    impostor_distances: np.ndarray
) -> Dict[str, Any]:
    """
    根据 genuine / impostor 距离计算：
    - ROC
    - AUC
    - EER
    - EER 对应阈值（距离域）
    """
    y_true, y_score = build_binary_classification_arrays(
        genuine_distances=genuine_distances,
        impostor_distances=impostor_distances
    )

    fpr, tpr, thresholds_score = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    fnr = 1.0 - tpr
    eer_index = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float(fpr[eer_index])

    # roc_curve 返回的是 score 阈值，这里 score = -distance
    eer_score_threshold = float(thresholds_score[eer_index])
    eer_distance_threshold = float(-eer_score_threshold)

    return {
        "fpr": fpr.astype(np.float32),
        "tpr": tpr.astype(np.float32),
        "thresholds_score": thresholds_score.astype(np.float32),
        "roc_auc": float(roc_auc),
        "fnr": fnr.astype(np.float32),
        "eer_index": eer_index,
        "eer": eer,
        "eer_score_threshold": eer_score_threshold,
        "eer_distance_threshold": eer_distance_threshold,
    }


def summarize_distance_statistics(
    genuine_distances: np.ndarray,
    impostor_distances: np.ndarray
) -> Dict[str, Any]:
    """
    输出常用统计量。
    """
    genuine_distances = np.asarray(genuine_distances, dtype=np.float32)
    impostor_distances = np.asarray(impostor_distances, dtype=np.float32)

    return {
        "num_genuine": int(len(genuine_distances)),
        "num_impostor": int(len(impostor_distances)),
        "genuine_mean": float(np.mean(genuine_distances)) if len(genuine_distances) > 0 else None,
        "genuine_std": float(np.std(genuine_distances)) if len(genuine_distances) > 0 else None,
        "genuine_min": float(np.min(genuine_distances)) if len(genuine_distances) > 0 else None,
        "genuine_max": float(np.max(genuine_distances)) if len(genuine_distances) > 0 else None,
        "impostor_mean": float(np.mean(impostor_distances)) if len(impostor_distances) > 0 else None,
        "impostor_std": float(np.std(impostor_distances)) if len(impostor_distances) > 0 else None,
        "impostor_min": float(np.min(impostor_distances)) if len(impostor_distances) > 0 else None,
        "impostor_max": float(np.max(impostor_distances)) if len(impostor_distances) > 0 else None,
    }


def save_matcher_summary(summary: Dict[str, Any], save_path: str) -> None:
    """
    保存 matcher 结果汇总为 json。
    自动将 numpy 数组转成 list。
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    def to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        return obj

    serializable = {}
    for k, v in summary.items():
        serializable[k] = to_serializable(v)

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)


# ============================================================
# 4. 单次认证结果封装
# ============================================================
def build_auth_result(
    target_user_id: str,
    probe_user_id: str,
    score_distance: float,
    threshold: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    单次认证结果封装。
    """
    result = {
        "target_user_id": str(target_user_id),
        "probe_user_id": str(probe_user_id),
        "distance": float(score_distance),
        "score": float(similarity_score_from_distance(score_distance)),
    }

    if threshold is not None:
        result["threshold"] = float(threshold)
        result["accept"] = bool(verify_by_threshold(score_distance, threshold))

    if extra is not None:
        result.update(extra)

    return result


# ============================================================
# 5. 自检
# ============================================================
if __name__ == "__main__":
    print("🚀 ctm_matcher.py 自检开始...")

    # 例子：{-1, 1} 模板
    t1 = np.array([1, -1, 1, -1, 1, -1], dtype=np.int32)
    t2 = np.array([1, -1, 1, -1, 1, -1], dtype=np.int32)
    t3 = np.array([-1, 1, -1, 1, -1, 1], dtype=np.int32)
    t4 = np.array([1, -1, -1, -1, 1, 1], dtype=np.int32)

    d_same = normalized_hamming_distance(t1, t2)
    d_diff = normalized_hamming_distance(t1, t3)
    d_mid = normalized_hamming_distance(t1, t4)

    print(f"✅ d_same = {d_same:.4f} (期望接近 0)")
    print(f"✅ d_diff = {d_diff:.4f} (期望接近 1)")
    print(f"✅ d_mid  = {d_mid:.4f}")

    genuine = np.array([0.10, 0.12, 0.15, 0.18, 0.20], dtype=np.float32)
    impostor = np.array([0.40, 0.45, 0.50, 0.52, 0.55], dtype=np.float32)

    stats = summarize_distance_statistics(genuine, impostor)
    roc_info = compute_roc_eer_threshold(genuine, impostor)

    print("\n✅ 距离统计：")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print("\n✅ ROC / EER 信息：")
    print(f"  AUC                 : {roc_info['roc_auc']:.4f}")
    print(f"  EER                 : {roc_info['eer']:.4%}")
    print(f"  EER distance thresh : {roc_info['eer_distance_threshold']:.4f}")

    auth_result = build_auth_result(
        target_user_id="001",
        probe_user_id="001",
        score_distance=d_same,
        threshold=roc_info["eer_distance_threshold"],
        extra={"scenario": "debug"}
    )

    print("\n✅ 单次认证结果示例：")
    for k, v in auth_result.items():
        print(f"  {k}: {v}")

    print("\n🎉 自检完成。")
