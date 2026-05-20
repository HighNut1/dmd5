import os
import cv2
import numpy as np
import glob
import random

# ================= 路径与参数配置 =================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# 输入目录：必须是上一阶段精准裁剪后的 FVC2004core/train
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "FVC2004core", "train")

# 输出目录：扩增后的新训练集 FVC2004enhance/train
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "FVC2004enhance", "train")

# 扩增倍数：每张原图生成多少张变体？
# 原本 8 张图。生成 5 张变体 + 1 张原图 = 6 张。6 * 8 = 48 张/手指（完美符合目标）
N_AUGMENTATIONS = 5 
# =================================================

def elastic_transform(image, alpha, sigma):
    """
    基于 OpenCV 的弹性形变算子，模拟手指按压面板时的皮肤软组织扭曲
    :param image: 输入图像
    :param alpha: 形变强度控制
    :param sigma: 平滑度控制 (高斯核的标准差)
    """
    shape = image.shape
    
    # 1. 生成 [-1, 1] 之间的随机位移场
    dx = np.random.uniform(-1, 1, shape).astype(np.float32)
    dy = np.random.uniform(-1, 1, shape).astype(np.float32)
    
    # 2. 使用高斯滤波平滑位移场
    ksize = int(6 * sigma) | 1 # 保证 kernel size 是奇数
    dx = cv2.GaussianBlur(dx, (ksize, ksize), sigma) * alpha
    dy = cv2.GaussianBlur(dy, (ksize, ksize), sigma) * alpha
    
    # 3. 创建网格矩阵
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    
    # 4. 施加位移
    map_x = np.float32(x + dx)
    map_y = np.float32(y + dy)
    
    # 5. 重映射 (使用 BORDER_REFLECT_101 避免边缘出现生硬黑边)
    distorted = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    
    return distorted

def spatial_transform(image, max_angle=15.0, max_trans=10.0):
    """
    空间变换：随机小角度旋转和微小平移
    """
    h, w = image.shape
    center = (w // 2, h // 2)
    
    # 随机生成旋转角度和平移距离
    angle = random.uniform(-max_angle, max_angle)
    tx = random.uniform(-max_trans, max_trans)
    ty = random.uniform(-max_trans, max_trans)
    
    # 获取旋转矩阵
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    
    # 将平移量加入旋转矩阵
    M[0, 2] += tx
    M[1, 2] += ty
    
    # 仿射变换
    transformed = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    
    return transformed

def augment_dataset():
    print(f"🔍 检查输入目录: {INPUT_DIR}")
    if not os.path.exists(INPUT_DIR):
        print("❌ 错误: 找不到输入目录，请确保上一步 pinpoint.py 已成功执行！")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    image_files = glob.glob(os.path.join(INPUT_DIR, "*.bmp"))
    print(f"\n⚙️ 正在对训练集进行 [重度数据增强]...")
    print(f"   - 发现基础图片: {len(image_files)} 张")
    print(f"   - 扩增策略: 1 原图 + {N_AUGMENTATIONS} 张增强图")
    print(f"   - 目标总数: {len(image_files) * (N_AUGMENTATIONS + 1)} 张\n")
    
    total_saved = 0
    
    for file_path in image_files:
        filename = os.path.basename(file_path)
        base_name, ext = os.path.splitext(filename)
        
        # 读取原图 (由于已经是 224x224 干净的图，直接读取即可)
        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
            
        # 1. 首先把【原汁原味】的原图保存到新目录
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"{base_name}_orig{ext}"), img)
        total_saved += 1
        
        # 2. 生成 N_AUGMENTATIONS 张增强图
        for i in range(N_AUGMENTATIONS):
            aug_img = img.copy()
            
            # A. 空间变换 (旋转和平移)
            aug_img = spatial_transform(aug_img, max_angle=15.0, max_trans=10.0)
            
            # B. 弹性形变 (每次赋予随机的强度 alpha 和平滑度 sigma)
            # 对于 224x224 的图，alpha 在 20~40 之间，sigma 在 5~8 之间非常逼近真实形变
            rand_alpha = random.uniform(20.0, 40.0)
            rand_sigma = random.uniform(5.0, 8.0)
            aug_img = elastic_transform(aug_img, alpha=rand_alpha, sigma=rand_sigma)
            
            # 保存增强后的图像
            out_name = f"{base_name}_aug{i+1}{ext}"
            cv2.imwrite(os.path.join(OUTPUT_DIR, out_name), aug_img)
            total_saved += 1

    print(f"✅ 训练集数据扩增完美收官！")
    print(f" - 共生成入库图片: {total_saved} 张 (含原图)")
    print(f" - 每根手指的样本量已扩充至原来的 {N_AUGMENTATIONS + 1} 倍！")
    print(f" - 你的网络终于有足够的弹药去学习二值化哈希的鲁棒性了。")
    print(f" - 输出路径: {OUTPUT_DIR}")
    print(f"\n⚠️ 注意: 测试集绝对不要运行此脚本，测试时直接使用 FVC2004core/test 即可。")

if __name__ == "__main__":
    augment_dataset()
