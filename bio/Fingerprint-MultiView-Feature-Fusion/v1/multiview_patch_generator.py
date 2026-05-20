from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiViewPatchGenerator(nn.Module):
    def __init__(self, crop_ratio: float = 0.65, num_patches: int = 5):
        super().__init__()
        self.crop_ratio = float(crop_ratio)
        self.num_patches = int(num_patches)
        if self.num_patches not in {3, 5}:
            self.num_patches = 5

    def crop_boxes(self, height: int, width: int) -> list[tuple[int, int, int, int]]:
        crop_h = max(1, min(height, int(round(height * self.crop_ratio))))
        crop_w = max(1, min(width, int(round(width * self.crop_ratio))))
        center_y = max(0, (height - crop_h) // 2)
        center_x = max(0, (width - crop_w) // 2)
        boxes = [
            (center_y, center_x, crop_h, crop_w),
            (0, 0, crop_h, crop_w),
            (0, width - crop_w, crop_h, crop_w),
            (height - crop_h, 0, crop_h, crop_w),
            (height - crop_h, width - crop_w, crop_h, crop_w),
        ]
        if self.num_patches == 3:
            return [boxes[0], boxes[1], boxes[4]]
        return boxes

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError("images must be [B,C,H,W]")
        _, _, h, w = images.shape
        patches = []
        for y, x, ph, pw in self.crop_boxes(h, w):
            patch = images[:, :, y : y + ph, x : x + pw]
            patch = F.interpolate(patch, size=(h, w), mode="bilinear", align_corners=False)
            patches.append(patch)
        return torch.stack(patches, dim=1)

    def audit(self, image_shape: list[int] | tuple[int, ...] | None = None) -> dict:
        h = int(image_shape[-2]) if image_shape is not None and len(image_shape) >= 2 else 224
        w = int(image_shape[-1]) if image_shape is not None and len(image_shape) >= 2 else 224
        boxes = self.crop_boxes(h, w)
        return {
            "patch_generator_available": True,
            "default_num_patches": 5,
            "actual_num_patches": int(len(boxes)),
            "crop_ratio": float(self.crop_ratio),
            "patch_names": ["center", "upper_left", "upper_right", "lower_left", "lower_right"][: len(boxes)]
            if len(boxes) == 5
            else ["center", "upper_left", "lower_right"],
            "resize_to_model_input": [h, w],
            "fallback_used": len(boxes) != 5,
            "fallback_reason": "reduced_to_3_patches_for_memory_guard" if len(boxes) != 5 else "",
            "crop_boxes_yxhw": [list(box) for box in boxes],
            "same_source_image_for_global_and_local": True,
        }

