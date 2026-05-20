import torch
import torch.nn as nn
import torchvision.models as models

# =====================================================================
# 模块一：动态哈希激活层 (The Continuation Method Bottleneck)
# =====================================================================
class TanhHashLayer(nn.Module):
    """
    带动态缩放因子 Beta 的 Tanh 哈希层。
    核心思想：
    - 训练初期 (Beta=1)：标准的平滑 Tanh，允许梯度顺畅反向传播，网络可以学习图像特征。
    - 训练后期 (Beta->50+)：曲线极度陡峭，逼近 Sign 阶跃函数，强行完成硬二值化映射。
    """
    def __init__(self, in_features, hash_bit):
        super(TanhHashLayer, self).__init__()
        # 将骨干网络输出的特征维度 (如 512) 映射到目标哈希长度 (如 1024)
        self.fc = nn.Linear(in_features, hash_bit)

    def forward(self, x, beta=1.0):
        # 乘以 beta 参数后再通过 tanh
        return torch.tanh(beta * self.fc(x))


# =====================================================================
# 模块二：单模态指纹深度哈希主网络 (Fingerprint Hashing Network)
# =====================================================================
class FingerprintHashNet(nn.Module):
    def __init__(self, num_classes=70, hash_bit=1024, pretrained=True):
        """
        :param num_classes: 训练集包含的手指总数 (分类头的输出维度)
        :param hash_bit: 期望的哈希码长度
        :param pretrained: 是否加载 ImageNet 预训练权重
        """
        super(FingerprintHashNet, self).__init__()
        
        # 1. 骨干网络 (Backbone)：加载 ResNet-34
        print("⏳ 正在加载 ResNet-34 骨干网络...")
        resnet = models.resnet34(weights='DEFAULT' if pretrained else None)
        
        # 截断手术：保留除去最后一层 (fc) 之外的所有特征提取模块
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        in_features = resnet.fc.in_features  # ResNet-34 的底层输出维度为 512
        
        # 2. 哈希层 (Hashing Layer)：核心压缩引擎
        self.hash_layer = TanhHashLayer(in_features, hash_bit)
        
        # 3. 辅助分类头 (Classification Head)：仅在训练时用于计算语义聚类损失
        self.classifier = nn.Linear(hash_bit, num_classes)

    def forward(self, x, beta=1.0):
        # A. 提取视觉特征 [Batch, 3, 224, 224] -> [Batch, 512, 1, 1]
        features = self.backbone(x)
        
        # B. 展平张量 [Batch, 512, 1, 1] -> [Batch, 512]
        features = features.view(features.size(0), -1)
        
        # C. 生成连续态哈希码 [Batch, 512] -> [Batch, 1024]
        hash_code = self.hash_layer(features, beta)
        
        # D. 生成类别预测 Logits [Batch, 1024] -> [Batch, 70]
        logits = self.classifier(hash_code)
        
        # 返回哈希码供 E2/E3 损失使用，返回 Logits 供 E1 损失使用
        return hash_code, logits


# =====================================================================
# 模块三：三维联合多任务损失函数 (Joint Loss Function)
# =====================================================================
class HashLoss(nn.Module):
    def __init__(self, alpha_2=0.01, alpha_3=0.01):
        """
        :param alpha_2: E2(二值化逼近) 的权重系数
        :param alpha_3: E3(最大信息熵) 的权重系数
        """
        super(HashLoss, self).__init__()
        self.criterion_cls = nn.CrossEntropyLoss()
        self.alpha_2 = alpha_2
        self.alpha_3 = alpha_3

    def forward(self, hash_code, logits, labels):
        # 🎯 E1 - 语义分类损失 (Cross Entropy)
        # 强迫网络认得清这是哪根手指，确保属于同一手指的哈希码高度相似
        loss_e1 = self.criterion_cls(logits, labels)
        
        # 🧲 E2 - 二值逼近损失 (Quantization / Binarization Loss)
        # 公式推导：mean( (|H| - 1)^2 )
        # 把每个浮点数的绝对值向 1 拉扯，惩罚介于 (-1, 1) 之间的模糊值
        loss_e2 = torch.mean((torch.abs(hash_code) - 1.0) ** 2)
        
        # ⚖️ E3 - 比特平衡/最大熵损失 (Bit Balance Loss)
        # 公式推导：对每个比特位在 Batch 内求均值，并让该均值的平方逼近 0
        # 确保对于每一个哈希比特位，-1 和 1 的出现概率各占 50%，防止哈希码坍缩
        batch_mean = torch.mean(hash_code, dim=0) # [1024]
        loss_e3 = torch.mean(batch_mean ** 2)
        
        # 汇总总损失 (用于梯度反向传播)
        total_loss = loss_e1 + self.alpha_2 * loss_e2 + self.alpha_3 * loss_e3
        
        return total_loss, loss_e1, loss_e2, loss_e3


# =====================================================================
# 本地验证发车测试 (Sanity Check)
# =====================================================================
if __name__ == "__main__":
    print("🚀 开始进行网络架构的点火测试...")
    
    # 模拟超参数
    BATCH_SIZE = 16
    NUM_CLASSES = 70
    HASH_BIT = 1024
    
    # 1. 实例化网络与损失函数
    model = FingerprintHashNet(num_classes=NUM_CLASSES, hash_bit=HASH_BIT, pretrained=False)
    criterion = HashLoss(alpha_2=0.01, alpha_3=0.01)
    
    # 2. 伪造 DataLoader 吐出的数据
    # 模拟 16 张 224x224 的 3 通道图片
    dummy_images = torch.randn(BATCH_SIZE, 3, 224, 224)
    # 模拟这 16 张图片的真实身份标签 (0~69)
    dummy_labels = torch.randint(0, NUM_CLASSES, (BATCH_SIZE,))
    
    print(f"\n📦 成功注入伪造数据: Tensor 形状为 {dummy_images.shape}")
    
    # 3. 执行前向传播 (假定当前训练刚开始，beta=1.0)
    hash_code, logits = model(dummy_images, beta=1.0)
    
    print("\n🧠 网络前向传播顺利完成！检查输出尺寸：")
    print(f"   👉 哈希层输出 (Hash Code): {hash_code.shape}  [期望: {BATCH_SIZE}, {HASH_BIT}]")
    print(f"   👉 分类头输出 (Logits):    {logits.shape}   [期望: {BATCH_SIZE}, {NUM_CLASSES}]")
    
    # 4. 执行损失计算测试
    total_loss, e1, e2, e3 = criterion(hash_code, logits, dummy_labels)
    
    print("\n⚖️ 损失函数火力全开，计算结果如下：")
    print(f"   🎯 E1 (分类损失): {e1.item():.4f}")
    print(f"   🧲 E2 (二值逼近): {e2.item():.4f}")
    print(f"   ⚖️ E3 (比特平衡): {e3.item():.4f}")
    print(f"   🔥 加权总损失:   {total_loss.item():.4f}")
    
    # 5. 测试梯度回传是否畅通
    total_loss.backward()
    print("\n✅ 反向传播 .backward() 执行成功！没有出现梯度断裂。网络结构 100% 可用！")
