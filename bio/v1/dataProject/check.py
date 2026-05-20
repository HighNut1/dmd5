from PIL import Image
import os

# 数据集路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
train_dir = os.path.join(PROJECT_ROOT, 'data', 'processed', 'train')
test_dir = os.path.join(PROJECT_ROOT, 'data', 'processed', 'test')

# 检查函数
def check_images(dir_path):
    print(f"正在检查文件夹: {dir_path}")
    all_files = [os.path.join(dp, f) for dp, dn, filenames in os.walk(dir_path) for f in filenames if f.endswith('.bmp')]
    
    problems = 0
    for img_path in all_files:
        try:
            img = Image.open(img_path)
            size_ok = img.size == (224, 224)
            channel_ok = img.mode == 'RGB'
            if not (size_ok and channel_ok):
                problems += 1
                print(f"❌ 不符合要求: {img_path} -> 尺寸: {img.size}, 模式: {img.mode}")
        except Exception as e:
            problems += 1
            print(f"❌ 打开失败: {img_path}, 错误: {e}")
    
    if problems == 0:
        print(f"✅ 文件夹 {dir_path} 全部图片符合 224x224 RGB 要求！")
    else:
        print(f"⚠️ 文件夹 {dir_path} 有 {problems} 张图片不符合要求。")

# 批量检查
check_images(train_dir)
check_images(test_dir)
