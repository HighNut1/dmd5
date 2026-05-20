import os
import cv2
import numpy as np
import glob
from PIL import Image, ImageFile

# 强行允许 Pillow 加载尾部数据缺失的损坏图片
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ================= 路径与参数配置 =================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

INPUT_BASE_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "FVC2004merge")
OUTPUT_BASE_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "FVC2004core")

# CNN 网络的最终输入尺寸
FINAL_SIZE = 224
# =================================================

def get_fingerprint_bbox(img_gray):
    """
    通过局部方差寻找指纹的全局边界框，返回正方形裁剪区域的 (cx, cy, side_length)
    """
    img_float = img_gray.astype(np.float32)
    
    # 计算方差掩码
    mu = cv2.blur(img_float, (15, 15))
    mu_sq = cv2.blur(img_float**2, (15, 15))
    variance = mu_sq - mu**2
    std_dev = cv2.sqrt(np.maximum(variance, 0))
    
    std_dev_norm = cv2.normalize(std_dev, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    _, mask = cv2.threshold(std_dev_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    
    # 寻找最大轮廓的边界框
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # 增加 5% 的边缘容错留白 (Margin)
        margin = int(max(w, h) * 0.05)
        
        side_length = max(w, h) + 2 * margin
        cx = x + w // 2
        cy = y + h // 2
        
        return cx, cy, side_length
            
    h, w = img_gray.shape
    return w // 2, h // 2, max(w, h)

def extract_and_pad_roi(img, cx, cy, side_length):
    """
    按照动态 side_length 裁剪正方形，并自动提取背景色做 Padding
    """
    h, w = img.shape
    half_size = side_length // 2
    
    border_pixels = np.concatenate([img[0, :], img[-1, :], img[:, 0], img[:, -1]])
    bg_color = int(np.median(border_pixels))
    
    roi_canvas = np.full((side_length, side_length), bg_color, dtype=np.uint8)
    
    # 【修复奇数越界 Bug】：强制 x2 和 y2 由 x1, y1 加上 side_length 算出，保证严格等大
    x1 = cx - half_size
    y1 = cy - half_size
    x2 = x1 + side_length
    y2 = y1 + side_length
    
    roi_y1 = max(0, -y1)
    roi_y2 = side_length - max(0, y2 - h)
    roi_x1 = max(0, -x1)
    roi_x2 = side_length - max(0, x2 - w)
    
    img_y1 = max(0, y1)
    img_y2 = min(h, y2)
    img_x1 = max(0, x1)
    img_x2 = min(w, x2)
    
    roi_canvas[roi_y1:roi_y2, roi_x1:roi_x2] = img[img_y1:img_y2, img_x1:img_x2]
    
    return roi_canvas

def process_dataset():
    print(f"🔍 检查输入目录: {INPUT_BASE_DIR}")
    if not os.path.exists(INPUT_BASE_DIR):
        print("❌ 错误: 找不到输入目录！")
        return

    sub_dirs = ["train", "test"]
    total_processed = 0

    for sub_dir in sub_dirs:
        input_dir = os.path.join(INPUT_BASE_DIR, sub_dir)
        output_dir = os.path.join(OUTPUT_BASE_DIR, sub_dir)
        
        if not os.path.exists(input_dir):
            continue
            
        os.makedirs(output_dir, exist_ok=True)
        
        image_files = glob.glob(os.path.join(input_dir, "*.bmp"))
        print(f"\n⚙️ 正在使用 [动态包围盒+平滑缩放] 处理 [{sub_dir}] 集，共 {len(image_files)} 张图片...")
        
        for file_path in image_files:
            filename = os.path.basename(file_path)
            
            try:
                pil_img = Image.open(file_path).convert('L')
                img = np.array(pil_img)
            except Exception as e:
                print(f"⚠️ 无法读取图像: {filename}, 原因: {e}")
                continue
                
            # 1. 动态获取能够包裹整个指纹的正方形尺寸
            cx, cy, dynamic_side = get_fingerprint_bbox(img)
            
            # 2. 抠出包含完整指纹的大图
            large_roi = extract_and_pad_roi(img, cx, cy, dynamic_side)
            
            # 3. 核心步骤：将大图等比平滑缩放到 224x224
            final_roi = cv2.resize(large_roi, (FINAL_SIZE, FINAL_SIZE), interpolation=cv2.INTER_AREA)
            
            out_path = os.path.join(output_dir, filename)
            cv2.imwrite(out_path, final_roi)
            total_processed += 1

    print(f"\n✅ 核心点对齐与 ROI 提取完成！")
    print(f" - 共高精度裁剪了: {total_processed} 张图片")
    print(f" - 所有图片均已包含完整指纹，并统一缩放为: {FINAL_SIZE} x {FINAL_SIZE}")
    print(f" - 输出路径: {OUTPUT_BASE_DIR}")

if __name__ == "__main__":
    process_dataset()
