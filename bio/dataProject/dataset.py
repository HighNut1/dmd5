import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# ================= 路径配置 =================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR) # 根据你的实际目录结构可能需要调整

# 训练集路径 (经过数据扩增的目录)
TRAIN_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "FVC2004enhance", "train")
# 测试集路径 (仅仅经过中心裁剪的目录，保持原汁原味)
TEST_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "FVC2004core", "test")
# ============================================


def _extract_finger_id(image_path):
    return os.path.basename(image_path).split('_')[0]


def build_global_id_to_label(*data_dirs):
    """
    基于多个 split 共同构建稳定的 finger_id -> label 映射。
    这样 train / test 会共享同一套身份编号，避免上层把 label 当 user_id
    时出现前后不一致。
    """
    all_ids = set()
    for data_dir in data_dirs:
        image_paths = glob.glob(os.path.join(data_dir, "*.bmp"))
        all_ids.update(_extract_finger_id(path) for path in image_paths)

    sorted_ids = sorted(all_ids)
    return {finger_id: idx for idx, finger_id in enumerate(sorted_ids)}

class FingerprintDataset(Dataset):
    def __init__(self, data_dir, transform=None, id_to_label=None, return_finger_id=False):
        """
        初始化指纹数据集
        :param data_dir: 图片所在的目录
        :param transform: 数据预处理/增强管道
        """
        self.data_dir = data_dir
        self.transform = transform
        self.return_finger_id = return_finger_id
        
        # 获取目录下所有的 bmp 文件
        self.image_paths = glob.glob(os.path.join(data_dir, "*.bmp"))
        
        # --- 提取类别标签并建立索引映射 ---
        # 深度学习要求标签是 0 开始的连续整数。
        # 我们的文件名格式是 "001_1_aug1.bmp"，提取开头的 "001"
        if id_to_label is None:
            all_ids = sorted(list(set([_extract_finger_id(p) for p in self.image_paths])))
            self.id_to_label = {finger_id: idx for idx, finger_id in enumerate(all_ids)}
        else:
            self.id_to_label = dict(id_to_label)
        self.num_classes = len(self.id_to_label)

    def __len__(self):
        """返回数据集的总样本数"""
        return len(self.image_paths)

    def __getitem__(self, idx):
        """
        核心方法：每次 DataLoader 调用时，返回一个 (tensor_image, label) 组合
        """
        img_path = self.image_paths[idx]
        
        # 1. 读取图像与【通道复制】
        # 使用 Pillow 读取。由于骨干网络（如 VGG-19）要求 3 通道输入，
        # .convert('RGB') 会自动将单通道的灰度图复制 3 份，变成伪 RGB 图像！
        image = Image.open(img_path).convert('RGB')
        
        # 2. 提取并转换标签
        # 从文件名解析出 ID (如 '001')，再映射为连续的整数标签 (如 0)
        filename = os.path.basename(img_path)
        finger_id = filename.split('_')[0]
        label = self.id_to_label[finger_id]
        
        # 3. 执行张量化与归一化
        if self.transform:
            image = self.transform(image)

        if self.return_finger_id:
            return image, label, finger_id
        return image, label

# ================= 预处理与 DataLoader 封装 =================
def get_dataloaders(batch_size=32, return_finger_id=False):
    """
    配置并返回 train 和 test 的 DataLoader
    """
    # 论文提到唯一的预处理是减去均值 。
    # 因为我们打算使用 ImageNet 预训练的 VGG-19 或 ResNet 作为骨干网络 ，
    # 必须使用 ImageNet 的标准均值和标准差来进行归一化，否则预训练权重会失效。
    data_transforms = transforms.Compose([
        transforms.ToTensor(), # 会将 [0, 255] 的 PIL 图像转换为 [0.0, 1.0] 的 FloatTensor，并转换维度为 (C, H, W)
        # ImageNet 标准归一化 (减去均值，除以标准差) 
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225]) 
    ])
    
    # 实例化 Dataset
    global_id_to_label = build_global_id_to_label(TRAIN_DIR, TEST_DIR)
    num_classes = len(global_id_to_label)

    train_dataset = FingerprintDataset(
        data_dir=TRAIN_DIR,
        transform=data_transforms,
        id_to_label=global_id_to_label,
        return_finger_id=return_finger_id,
    )
    test_dataset = FingerprintDataset(
        data_dir=TEST_DIR,
        transform=data_transforms,
        id_to_label=global_id_to_label,
        return_finger_id=return_finger_id,
    )
    
    # 封装为 DataLoader
    # 训练集需要打乱 (shuffle=True)，测试集不需要
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    return train_loader, test_loader, num_classes

# ================= 测试代码 =================
if __name__ == "__main__":
    print("🚀 正在初始化 DataLoader...")
    train_loader, test_loader, num_classes = get_dataloaders(batch_size=16)
    
    print(f"✅ 数据集加载成功！")
    print(f" - 训练集包含指纹类别数: {num_classes} 类")
    print(f" - 训练集批次数量 (Batches): {len(train_loader)}")
    print(f" - 测试集批次数量 (Batches): {len(test_loader)}\n")
    
    # 抽取一个 Batch 来验证形状
    for images, labels in train_loader:
        print(f"📦 抽取首个 Batch 进行检查:")
        print(f" - Image Tensor 形状: {images.shape}") 
        print(f" - Label Tensor 形状: {labels.shape}")
        print(f" - Label 示例: {labels[:5]}")
        break
