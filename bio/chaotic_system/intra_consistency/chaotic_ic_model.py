from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torchvision.models as models


TensorLikeTau = Optional[Union[torch.Tensor, float]]


# =====================================================================
# 1. 支持混沌阈值的哈希层
# =====================================================================
class ChaoticTanhHashLayer(nn.Module):
    """
    哈希层：
        z = fc(x)
        h = tanh(beta * (z - tau))

    tau 支持：
    - None
    - scalar
    - [D]
    - [1, D]
    - [B, D]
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
            chaotic_tau = chaotic_tau.view(1, 1)

        elif chaotic_tau.ndim == 1:
            if chaotic_tau.shape[0] != self.hash_bit:
                raise ValueError(
                    f"chaotic_tau 1-D length mismatch: "
                    f"expected {self.hash_bit}, got {chaotic_tau.shape[0]}"
                )
            chaotic_tau = chaotic_tau.unsqueeze(0)

        elif chaotic_tau.ndim == 2:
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
        z_prebinary = self.fc(x)
        tau = self._prepare_tau(z_prebinary, chaotic_tau)

        if tau is None:
            hash_code = torch.tanh(beta * z_prebinary)
        else:
            hash_code = torch.tanh(beta * (z_prebinary - tau))

        return z_prebinary, hash_code


# =====================================================================
# 2. 指纹单模态深度哈希主网络（混沌 + intra consistency 版）
# =====================================================================
class FingerprintHashNet(nn.Module):
    """
    与 base 版保持一致，方便直接替换：
    - backbone: ResNet-34
    - hash: chaotic tanh hash layer
    - classifier: 训练用分类头

    默认返回：
        (hash_code, logits)

    若 return_prebinary=True：
        (z_prebinary, hash_code, logits)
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

        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        in_features = resnet.fc.in_features  # 512

        self.hash_layer = ChaoticTanhHashLayer(in_features, hash_bit)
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
        features = self.backbone(x)
        features = features.view(features.size(0), -1)

        z_prebinary, hash_code = self.hash_layer(
            features,
            beta=beta,
            chaotic_tau=chaotic_tau,
        )

        logits = self.classifier(hash_code)

        if return_prebinary:
            return z_prebinary, hash_code, logits
        return hash_code, logits


# =====================================================================
# 3. 原三项损失
# =====================================================================
class HashLoss(nn.Module):
    """
    原始三项损失：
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
        loss_e1 = self.criterion_cls(logits, labels)

        # 逼近 ±1
        loss_e2 = torch.mean((torch.abs(hash_code) - 1.0) ** 2)

        # batch 内每个位均值接近 0
        batch_mean = torch.mean(hash_code, dim=0)
        loss_e3 = torch.mean(batch_mean ** 2)

        total_loss = loss_e1 + self.alpha_2 * loss_e2 + self.alpha_3 * loss_e3
        return total_loss, loss_e1, loss_e2, loss_e3


# =====================================================================
# 4. 类内一致性损失
# =====================================================================
def intra_consistency_loss(
    hash_code: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    按 batch 内类别中心做聚合：

        对每个类别 c:
            center_c = mean(hash_code[label == c])
            loss_c = mean(||h_i - center_c||^2)

    最终：
        L_intra = mean_c(loss_c)

    说明：
    - 只统计 batch 内样本数 >= 2 的类别
    - 若当前 batch 中没有可计算类别，则返回 0
    """
    if hash_code.ndim != 2:
        raise ValueError(f"hash_code must be 2-D, got shape {tuple(hash_code.shape)}")
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {tuple(labels.shape)}")
    if hash_code.shape[0] != labels.shape[0]:
        raise ValueError(
            f"batch mismatch: hash_code batch={hash_code.shape[0]}, labels batch={labels.shape[0]}"
        )

    unique_labels = labels.unique()
    loss_list = []

    for lbl in unique_labels:
        mask = labels == lbl
        feats = hash_code[mask]  # [Nc, D]

        if feats.size(0) < 2:
            continue

        center = feats.mean(dim=0, keepdim=True)  # [1, D]
        loss_c = ((feats - center) ** 2).mean()
        loss_list.append(loss_c)

    if len(loss_list) == 0:
        return hash_code.new_tensor(0.0)

    return torch.stack(loss_list).mean()


# =====================================================================
# 5. 混合损失：原三项 + 类内一致性
# =====================================================================
class ChaoticICLoss(nn.Module):
    """
    总损失：
        L = E1 + alpha_2 * E2 + alpha_3 * E3 + alpha_4 * L_intra
    """

    def __init__(
        self,
        alpha_2: float = 0.01,
        alpha_3: float = 0.01,
        alpha_4: float = 0.005,
    ):
        super().__init__()
        self.base_loss = HashLoss(alpha_2=alpha_2, alpha_3=alpha_3)
        self.alpha_4 = alpha_4

    def forward(
        self,
        hash_code: torch.Tensor,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        base_total, e1, e2, e3 = self.base_loss(hash_code, logits, labels)
        l_intra = intra_consistency_loss(hash_code, labels)
        total = base_total + self.alpha_4 * l_intra
        return total, e1, e2, e3, l_intra


# =====================================================================
# 6. 自检
# =====================================================================
if __name__ == "__main__":
    print("🚀 开始进行 chaotic_ic_model.py 点火测试...")

    BATCH_SIZE = 8
    NUM_CLASSES = 70
    HASH_BIT = 1024

    model = FingerprintHashNet(
        num_classes=NUM_CLASSES,
        hash_bit=HASH_BIT,
        pretrained=False,
    )
    criterion = ChaoticICLoss(alpha_2=0.01, alpha_3=0.01, alpha_4=0.005)

    dummy_images = torch.randn(BATCH_SIZE, 3, 224, 224)

    # 构造 batch 内有重复类别，方便测试 intra loss
    dummy_labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)

    # 1) 无 chaotic tau
    hash_code, logits = model(dummy_images, beta=1.0)
    print("\n[Case 1] 无 chaotic_tau")
    print(f"hash_code shape: {tuple(hash_code.shape)}")
    print(f"logits shape   : {tuple(logits.shape)}")

    total, e1, e2, e3, l_intra = criterion(hash_code, logits, dummy_labels)
    print(
        f"loss -> total={total.item():.4f}, "
        f"e1={e1.item():.4f}, e2={e2.item():.4f}, "
        f"e3={e3.item():.4f}, intra={l_intra.item():.4f}"
    )
    total.backward()
    print("✅ 无 chaotic_tau backward 正常")

    # 2) global tau
    model.zero_grad(set_to_none=True)
    tau_global = torch.linspace(-0.015, 0.015, HASH_BIT)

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

    total2, e1_2, e2_2, e3_2, intra_2 = criterion(hash_code2, logits2, dummy_labels)
    print(
        f"loss -> total={total2.item():.4f}, "
        f"e1={e1_2.item():.4f}, e2={e2_2.item():.4f}, "
        f"e3={e3_2.item():.4f}, intra={intra_2.item():.4f}"
    )
    total2.backward()
    print("✅ global chaotic_tau backward 正常")

    print("\n🎉 chaotic_ic_model.py 点火测试完成。")