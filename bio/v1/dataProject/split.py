import os
import shutil
import random
import re

# ================= 路径动态配置 =================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# 输入目录：之前合并好的数据
INPUT_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "FVC2004merge")

# 输出目录：处理后的训练/测试集 (根据你的需求设为 FVC2004merge)
# 注意：如果你确实需要 FVC2006merge 这个名字，可以手动修改下方字符串
PROCESSED_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "FVC2004merge")
TRAIN_DIR = os.path.join(PROCESSED_DIR, "train")
TEST_DIR = os.path.join(PROCESSED_DIR, "test")

# 划分比例
TRAIN_RATIO = 0.7
# ===============================================

def split_dataset():
    print(f"🔍 检查原始合并数据: {INPUT_DIR}")
    if not os.path.exists(INPUT_DIR):
        print("❌ 错误: 找不到 FVC2004merge 目录，请先运行 FVC2004merge.py！")
        return

    # 1. 获取所有图片并提取唯一的手指 ID
    # 文件名格式: 001_1.bmp
    all_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith('.bmp')]
    
    # 使用集合提取唯一 ID
    finger_ids = list(set([f.split('_')[0] for f in all_files]))
    finger_ids.sort() # 排序保证可复现性（在 shuffle 之前）
    
    total_fingers = len(finger_ids)
    print(f"📊 检测到总手指数量: {total_fingers}")

    if total_fingers == 0:
        print("⚠️ 目录中没有发现有效的指纹图片。")
        return

    # 2. 随机打乱手指 ID 顺序
    # 设置随机种子可以保证你每次运行结果一致，方便调试
    random.seed(42) 
    random.shuffle(finger_ids)

    # 3. 计算切分点
    split_idx = int(total_fingers * TRAIN_RATIO)
    train_ids = set(finger_ids[:split_idx])
    test_ids = set(finger_ids[split_idx:])

    print(f"⚖️ 划分结果: 训练集 {len(train_ids)} 根手指, 测试集 {len(test_ids)} 根手指")

    # 4. 创建目录
    for path in [TRAIN_DIR, TEST_DIR]:
        if os.path.exists(path):
            shutil.rmtree(path) # 清空旧数据
        os.makedirs(path, exist_ok=True)

    # 5. 分发文件
    print("🚚 正在分发文件，请稍候...")
    copy_count = 0
    for filename in all_files:
        finger_id = filename.split('_')[0]
        src_path = os.path.join(INPUT_DIR, filename)
        
        if finger_id in train_ids:
            dst_path = os.path.join(TRAIN_DIR, filename)
        else:
            dst_path = os.path.join(TEST_DIR, filename)
        
        shutil.copy2(src_path, dst_path)
        copy_count += 1

    print(f"\n✅ 划分完成！")
    print(f" - 训练集路径: {TRAIN_DIR}")
    print(f" - 测试集路径: {TEST_DIR}")
    print(f" - 共移动图片: {copy_count} 张")

if __name__ == "__main__":
    split_dataset()
