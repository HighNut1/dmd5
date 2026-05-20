from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torchvision.models as models


TensorLikeTau = Optional[Union[torch.Tensor, float]]


# =====================================================================
# 模块一：支持混沌阈值的哈希层
# =====================================================================
class ChaoticTanhHashLayer(nn.Module):
    """
    支持 chaotic threshold 的 Tanh 哈希层。

    原始形式：
        h = tanh(beta * fc(x))

    现在扩展为：
        z = fc(x)
        h = tanh(beta * (z - tau))

    其中 tau 可以是：
    - None                -> 退化为原始版本
    - [D]                 -> 对整个 batch 广播
    - [1, D]              -> 对整个 batch 广播
    - [B, D]              -> 每个样本各自一组 tau
    """

    def __init__(self, in_features: int, hash_bit: int):
        super().__init__()
        self.fc = nn.Linear(in_features, hash_bit)
        self.hash_bit = hash_bit

    def _prepare_tau(
        self,
        z_prebinary: torch.Tensor,
        chaotic_tau: TensorLikeTau = None,
    ) -> Optional[torch.Tensor]:
        """
        将 chaotic_tau 规范化为与 z_prebinary 可广播的张量。

        z_prebinary: [B, D]
        chaotic_tau:
            None / scalar / [D] / [1, D] / [B, D]
        """
        if chaotic_tau is None:
            return None

        if not isinstance(chaotic_tau, torch.Tensor):
            chaotic_tau = torch.tensor(
                chaotic_tau,
                dtype=z_prebinary.dtype,
                device=z_prebinary.device,
            )
        else:
            chaotic_tau = chaotic_tau.to(
                device=z_prebinary.device,
                dtype=z_prebinary.dtype,
            )

        if chaotic_tau.ndim == 0:
            # 标量 -> [1, 1]
            chaotic_tau = chaotic_tau.view(1, 1)

        elif chaotic_tau.ndim == 1:
            # [D]
            if chaotic_tau.shape[0] != self.hash_bit:
                raise ValueError(
                    f"chaotic_tau 1-D length mismatch: "
                    f"expected {self.hash_bit}, got {chaotic_tau.shape[0]}"
                )
            chaotic_tau = chaotic_tau.unsqueeze(0)  # [1, D]

        elif chaotic_tau.ndim == 2:
            # [1, D] or [B, D]
            if chaotic_tau.shape[1] != self.hash_bit:
                raise ValueError(
                    f"chaotic_tau 2-D width mismatch: "
                    f"expected {self.hash_bit}, got {chaotic_tau.shape[1]}"
                )
            if chaotic_tau.shape[0] not in (1, z_prebinary.shape[0]):
                raise ValueError(
                    f"chaotic_tau batch mismatch: expected first dim 1 or "
                    f"{z_prebinary.shape[0]}, got {chaotic_tau.shape[0]}"
                )
        else:
            raise ValueError(
                f"chaotic_tau must be 0-D / 1-D / 2-D, got shape {tuple(chaotic_tau.shape)}"
            )

        return chaotic_tau

    def forward(
        self,
        x: torch.Tensor,
        beta: float = 1.0,
        chaotic_tau: TensorLikeTau = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        返回：
            z_prebinary : [B, D]  线性层输出，未做 tanh
            hash_code   : [B, D]  tanh(beta * (z - tau)) 后的软二值码
        """
        z_prebinary = self.fc(x)  # [B, D]
        tau = self._prepare_tau(z_prebinary, chaotic_tau)

        if tau is None:
            hash_code = torch.tanh(beta * z_prebinary)
        else:
            hash_code = torch.tanh(beta * (z_prebinary - tau))

        return z_prebinary, hash_code


# =====================================================================
# 模块二：单模态指纹深度哈希主网络（混沌增强版）
# =====================================================================
class FingerprintHashNet(nn.Module):
    """
    兼容你当前项目风格的指纹单模态深度哈希网络。

    与原版相比的核心变化：
    1. 哈希层拆成：
       - z_prebinary（实值）
       - hash_code（tanh 后软二值）
    2. 支持传入 chaotic_tau
    3. 为了兼容旧训练脚本，默认仍返回 (hash_code, logits)
       若 return_prebinary=True，则返回 (z_prebinary, hash_code, logits)
    """

    def __init__(
        self,
        num_classes: int = 70,
        hash_bit: int = 1024,
        pretrained: bool = True,
    ):
        super().__init__()

        print("⏳ 正在加载 ResNet-34 骨干网络...")
        resnet = models.resnet34(weights="DEFAULT" if pretrained else None)

        # 去掉最后的 fc，仅保留特征提取主干
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        in_features = resnet.fc.in_features  # ResNet-34 -> 512

        # 哈希层
        self.hash_layer = ChaoticTanhHashLayer(in_features, hash_bit)

        # 分类头（训练用）
        self.classifier = nn.Linear(hash_bit, num_classes)

        self.hash_bit = hash_bit
        self.num_classes = num_classes

    def forward(
        self,
        x: torch.Tensor,
        beta: float = 1.0,
        chaotic_tau: TensorLikeTau = None,
        return_prebinary: bool = False,
    ):
        """
        输入：
            x            : [B, 3, 224, 224]
            beta         : continuation scaling
            chaotic_tau  : None / [D] / [1, D] / [B, D]
            return_prebinary:
                False -> 返回 (hash_code, logits)，兼容旧脚本
                True  -> 返回 (z_prebinary, hash_code, logits)

        输出：
            hash_code    : [B, D]
            logits       : [B, C]
            z_prebinary  : [B, D]  (可选)
        """
        # A. backbone features: [B, 512, 1, 1]
        features = self.backbone(x)

        # B. flatten: [B, 512]
        features = features.view(features.size(0), -1)

        # C. hash layer
        z_prebinary, hash_code = self.hash_layer(
            features,
            beta=beta,
            chaotic_tau=chaotic_tau,
        )

        # D. classifier
        logits = self.classifier(hash_code)

        if return_prebinary:
            return z_prebinary, hash_code, logits
        return hash_code, logits


# =====================================================================
# 模块三：原项目风格三项联合损失函数
# =====================================================================
class HashLoss(nn.Module):
    """
    保持与你当前项目一致的三项损失：
    - E1: 分类损失
    - E2: 二值逼近损失
    - E3: 比特平衡损失
    """

    def __init__(self, alpha_2: float = 0.01, alpha_3: float = 0.01):
        super().__init__()
        self.criterion_cls = nn.CrossEntropyLoss()
        self.alpha_2 = alpha_2
        self.alpha_3 = alpha_3

    def forward(
        self,
        hash_code: torch.Tensor,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # E1 - 语义分类损失
        loss_e1 = self.criterion_cls(logits, labels)

        # E2 - 二值逼近损失：鼓励输出靠近 -1 / +1
        loss_e2 = torch.mean((torch.abs(hash_code) - 1.0) ** 2)

        # E3 - 比特平衡损失：鼓励 batch 内每个位均值接近 0
        batch_mean = torch.mean(hash_code, dim=0)
        loss_e3 = torch.mean(batch_mean ** 2)

        total_loss = loss_e1 + self.alpha_2 * loss_e2 + self.alpha_3 * loss_e3
        return total_loss, loss_e1, loss_e2, loss_e3


# =====================================================================
# 本地 Sanity Check
# =====================================================================
if __name__ == "__main__":
    print("🚀 开始进行 chaotic_model.py 点火测试...")

    BATCH_SIZE = 4
    NUM_CLASSES = 70
    HASH_BIT = 1024

    model = FingerprintHashNet(
        num_classes=NUM_CLASSES,
        hash_bit=HASH_BIT,
        pretrained=False,
    )
    criterion = HashLoss(alpha_2=0.01, alpha_3=0.01)

    dummy_images = torch.randn(BATCH_SIZE, 3, 224, 224)
    dummy_labels = torch.randint(0, NUM_CLASSES, (BATCH_SIZE,))

    # 1) 无混沌阈值，兼容原版返回
    hash_code, logits = model(dummy_images, beta=1.0)
    print("\n[Case 1] 无 chaotic_tau")
    print(f"hash_code shape: {tuple(hash_code.shape)}")
    print(f"logits shape   : {tuple(logits.shape)}")

    total_loss, e1, e2, e3 = criterion(hash_code, logits, dummy_labels)
    print(
        f"loss -> total={total_loss.item():.4f}, "
        f"e1={e1.item():.4f}, e2={e2.item():.4f}, e3={e3.item():.4f}"
    )
    total_loss.backward()
    print("✅ 无 chaotic_tau backward 正常")

    # 2) 全局 tau: [D]
    model.zero_grad(set_to_none=True)
    tau_global = torch.linspace(-0.025, 0.025, HASH_BIT)

    z_prebinary, hash_code2, logits2 = model(
        dummy_images,
        beta=1.0,
        chaotic_tau=tau_global,
        return_prebinary=True,
    )
    print("\n[Case 2] global chaotic_tau [D]")
    print(f"z_prebinary shape: {tuple(z_prebinary.shape)}")
    print(f"hash_code shape  : {tuple(hash_code2.shape)}")
    print(f"logits shape     : {tuple(logits2.shape)}")

    total_loss2, e1_2, e2_2, e3_2 = criterion(hash_code2, logits2, dummy_labels)
    print(
        f"loss -> total={total_loss2.item():.4f}, "
        f"e1={e1_2.item():.4f}, e2={e2_2.item():.4f}, e3={e3_2.item():.4f}"
    )
    total_loss2.backward()
    print("✅ global chaotic_tau backward 正常")

    # 3) 每样本 tau: [B, D]
    model.zero_grad(set_to_none=True)
    tau_per_sample = torch.randn(BATCH_SIZE, HASH_BIT) * 0.01
    z_prebinary3, hash_code3, logits3 = model(
        dummy_images,
        beta=1.0,
        chaotic_tau=tau_per_sample,
        return_prebinary=True,
    )
    print("\n[Case 3] per-sample chaotic_tau [B, D]")
    print(f"z_prebinary shape: {tuple(z_prebinary3.shape)}")
    print(f"hash_code shape  : {tuple(hash_code3.shape)}")
    print(f"logits shape     : {tuple(logits3.shape)}")

    total_loss3, e1_3, e2_3, e3_3 = criterion(hash_code3, logits3, dummy_labels)
    print(
        f"loss -> total={total_loss3.item():.4f}, "
        f"e1={e1_3.item():.4f}, e2={e2_3.item():.4f}, e3={e3_3.item():.4f}"
    )
    total_loss3.backward()
    print("✅ per-sample chaotic_tau backward 正常")

    print("\n🎉 chaotic_model.py 点火测试完成。")