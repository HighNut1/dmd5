from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from .reporting import BIO_ROOT, ROOT


MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
_MODEL_CACHE: dict[str, Any] = {}


def foreground_center_crop(image: Image.Image, margin_ratio: float = 0.10) -> Image.Image:
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    # FVC backgrounds are light; keep a conservative foreground mask.
    threshold = min(245, int(np.percentile(gray, 75)))
    mask = gray < threshold
    if int(mask.sum()) < 64:
        return image.resize((224, 224), Image.BILINEAR)
    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    w, h = x1 - x0, y1 - y0
    margin = int(max(w, h) * float(margin_ratio))
    x0 = max(0, x0 - margin)
    y0 = max(0, y0 - margin)
    x1 = min(image.width, x1 + margin)
    y1 = min(image.height, y1 + margin)
    crop = image.crop((x0, y0, x1, y1))
    return crop.resize((224, 224), Image.BILINEAR)


def shifted_canvas(image: Image.Image, dx: int, dy: int) -> Image.Image:
    src = image.resize((224, 224), Image.BILINEAR).convert("RGB")
    canvas = Image.new("RGB", (224, 224), (255, 255, 255))
    src_x0 = max(0, -int(dx))
    src_y0 = max(0, -int(dy))
    src_x1 = min(224, 224 - int(dx))
    src_y1 = min(224, 224 - int(dy))
    dst_x0 = max(0, int(dx))
    dst_y0 = max(0, int(dy))
    if src_x1 > src_x0 and src_y1 > src_y0:
        patch = src.crop((src_x0, src_y0, src_x1, src_y1))
        canvas.paste(patch, (dst_x0, dst_y0))
    return canvas


def pil_to_tensor(image: Image.Image) -> "Any":
    import torch

    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(arr.astype(np.float32))


def transform_for_variant(variant: str, dx: int = 0, dy: int = 0) -> Callable[[Image.Image], Image.Image]:
    if variant == "foreground_centered_grid":
        return foreground_center_crop
    if variant.startswith("shifted_4x4_grid"):
        return lambda image: shifted_canvas(image, dx=dx, dy=dy)
    return lambda image: image.resize((224, 224), Image.BILINEAR)


def load_hash_model(device: "Any") -> tuple["Any", dict[str, Any]]:
    import torch

    cache_key = str(device)
    if cache_key in _MODEL_CACHE:
        model, audit = _MODEL_CACHE[cache_key]
        return model, {**audit, "cache_hit": True}

    model_dir = BIO_ROOT / "models" / "backbone" / "resnet34"
    if str(model_dir) not in sys.path:
        sys.path.insert(0, str(model_dir))
    from model import FingerprintHashNet  # type: ignore

    ckpt = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve" / "checkpoints" / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6" / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth"
    payload = torch.load(ckpt, map_location=device)
    state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
    classifier = state.get("classifier.weight")
    num_classes = int(classifier.shape[0]) if classifier is not None else 100
    hash_weight = state.get("hash_layer.fc.weight")
    hash_bit = int(hash_weight.shape[0]) if hash_weight is not None else 1024
    model = FingerprintHashNet(num_classes=num_classes, hash_bit=hash_bit, pretrained=False)
    missing, unexpected = model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    audit = {
        "checkpoint": str(ckpt),
        "num_classes": num_classes,
        "hash_bit": hash_bit,
        "missing_keys": list(missing)[:20],
        "unexpected_keys": list(unexpected)[:20],
    }
    _MODEL_CACHE[cache_key] = (model, audit)
    return model, audit


def extract_variant_embeddings(
    variant_name: str,
    sample_paths: list[str],
    transform: Callable[[Image.Image], Image.Image],
    batch_size: int = 64,
    force: bool = False,
) -> tuple[Path | None, dict[str, Any]]:
    cache_path = ROOT / "cache" / f"{variant_name}_embeddings.npz"
    if cache_path.exists() and not force:
        return cache_path, {"variant": variant_name, "status": "cache_hit", "path": str(cache_path)}
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        return None, {"variant": variant_name, "status": "unavailable", "reason": f"torch import failed: {exc}"}
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, model_audit = load_hash_model(device)
        records: list[np.ndarray] = []
        labels: list[int] = []
        user_ids: list[str] = []
        impression_ids: list[int] = []
        paths_out: list[str] = []
        batch: list[Any] = []
        batch_meta: list[tuple[str, int, str, int]] = []
        with torch.no_grad():
            for path_str in sample_paths:
                path = Path(path_str)
                image = Image.open(path).convert("RGB")
                tensor = pil_to_tensor(transform(image))
                stem = path.stem
                parts = stem.split("_")
                fid = parts[0]
                imp = int("".join(ch for ch in parts[1] if ch.isdigit()) or 0) if len(parts) > 1 else 0
                batch.append(tensor)
                batch_meta.append((path_str, 0, fid, imp))
                if len(batch) >= int(batch_size):
                    x = torch.stack(batch, dim=0).to(device)
                    features = model.backbone(x).view(x.size(0), -1)
                    z = model.hash_layer.fc(features).detach().cpu().numpy().astype(np.float32)
                    records.extend([z[i] for i in range(z.shape[0])])
                    for p, lab, fid2, imp2 in batch_meta:
                        paths_out.append(p)
                        labels.append(lab)
                        user_ids.append(fid2)
                        impression_ids.append(imp2)
                    batch.clear()
                    batch_meta.clear()
            if batch:
                x = torch.stack(batch, dim=0).to(device)
                features = model.backbone(x).view(x.size(0), -1)
                z = model.hash_layer.fc(features).detach().cpu().numpy().astype(np.float32)
                records.extend([z[i] for i in range(z.shape[0])])
                for p, lab, fid2, imp2 in batch_meta:
                    paths_out.append(p)
                    labels.append(lab)
                    user_ids.append(fid2)
                    impression_ids.append(imp2)
        embeddings = np.stack(records).astype(np.float32)
        denom = np.linalg.norm(embeddings, axis=1, keepdims=True).clip(min=1e-12)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            embeddings=embeddings,
            norm_embeddings=(embeddings / denom).astype(np.float32),
            labels=np.asarray(labels, dtype=np.int64),
            user_ids=np.asarray(user_ids, dtype=np.str_),
            impression_ids=np.asarray(impression_ids, dtype=np.int32),
            image_paths=np.asarray(paths_out, dtype=np.str_),
        )
        return cache_path, {"variant": variant_name, "status": "rebuilt", "path": str(cache_path), "num_samples": len(paths_out), "device": str(device), "model": model_audit}
    except Exception as exc:
        return None, {"variant": variant_name, "status": "unavailable", "reason": repr(exc)}
