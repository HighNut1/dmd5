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
# 2. 指纹单模态深度哈希主网络（混沌 + zero-margin 版）
# =====================================================================
class FingerprintHashNet(nn.Module):
    """
    与 base / intra_consistency 版保持一致，方便直接替换：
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
# 4. Zero-Margin 损失
# =====================================================================
def zero_margin_loss(
    z_prebinary: torch.Tensor,
    chaotic_tau: Optional[torch.Tensor] = None,
    margin: float = 0.10,
) -> torch.Tensor:
    """
    约束每一维预二值化特征远离判决边界。

    对于带混沌阈值的情况，判决边界是 tau：
        |z_prebinary - tau| >= margin

    对于未使用 tau 的情况，默认边界为 0：
        |z_prebinary| >= margin

    若某维离边界太近，则惩罚：
        relu(margin - distance)^2
    """
    if z_prebinary.ndim != 2:
        raise ValueError(
            f"z_prebinary must be 2-D, got shape {tuple(z_prebinary.shape)}"
        )

    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}")

    if chaotic_tau is None:
        distance = torch.abs(z_prebinary)
    else:
        chaotic_tau = chaotic_tau.to(
            device=z_prebinary.device,
            dtype=z_prebinary.dtype,
        )

        if chaotic_tau.ndim == 0:
            chaotic_tau = chaotic_tau.view(1, 1)
        elif chaotic_tau.ndim == 1:
            chaotic_tau = chaotic_tau.unsqueeze(0)
        elif chaotic_tau.ndim != 2:
            raise ValueError(
                f"chaotic_tau must be 0-D / 1-D / 2-D, got shape {tuple(chaotic_tau.shape)}"
            )

        if chaotic_tau.shape[-1] != z_prebinary.shape[-1]:
            raise ValueError(
                f"tau width mismatch: tau last dim={chaotic_tau.shape[-1]}, "
                f"z_prebinary last dim={z_prebinary.shape[-1]}"
            )

        if chaotic_tau.shape[0] not in (1, z_prebinary.shape[0]):
            raise ValueError(
                f"tau batch mismatch: tau first dim={chaotic_tau.shape[0]}, "
                f"expected 1 or {z_prebinary.shape[0]}"
            )

        distance = torch.abs(z_prebinary - chaotic_tau)

    penalty = torch.relu(margin - distance)
    return torch.mean(penalty ** 2)


# =====================================================================
# 5. 混合损失：原三项 + zero-margin
# =====================================================================
class ChaoticZMLoss(nn.Module):
    """
    总损失：
        L = E1 + alpha_2 * E2 + alpha_3 * E3 + alpha_zm * L_zm
    """

    def __init__(
        self,
        alpha_2: float = 0.01,
        alpha_3: float = 0.01,
        alpha_zm: float = 0.005,
        zero_margin: float = 0.10,
    ):
        super().__init__()
        self.base_loss = HashLoss(alpha_2=alpha_2, alpha_3=alpha_3)
        self.alpha_zm = alpha_zm
        self.zero_margin = zero_margin

    def forward(
        self,
        z_prebinary: torch.Tensor,
        hash_code: torch.Tensor,
        logits: torch.Tensor,
        labels: torch.Tensor,
        chaotic_tau: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        base_total, e1, e2, e3 = self.base_loss(hash_code, logits, labels)
        l_zm = zero_margin_loss(
            z_prebinary=z_prebinary,
            chaotic_tau=chaotic_tau,
            margin=self.zero_margin,
        )
        total = base_total + self.alpha_zm * l_zm
        return total, e1, e2, e3, l_zm


# =====================================================================
# 6. 自检
# =====================================================================
if __name__ == "__main__":
    print("🚀 开始进行 chaotic_zm_model.py 点火测试...")

    BATCH_SIZE = 8
    NUM_CLASSES = 70
    HASH_BIT = 1024

    model = FingerprintHashNet(
        num_classes=NUM_CLASSES,
        hash_bit=HASH_BIT,
        pretrained=False,
    )
    criterion = ChaoticZMLoss(
        alpha_2=0.01,
        alpha_3=0.01,
        alpha_zm=0.005,
        zero_margin=0.10,
    )

    dummy_images = torch.randn(BATCH_SIZE, 3, 224, 224)
    dummy_labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)

    # 1) 无 chaotic tau
    z_prebinary, hash_code, logits = model(
        dummy_images,
        beta=1.0,
        return_prebinary=True,
    )
    print("\n[Case 1] 无 chaotic_tau")
    print(f"z_prebinary shape: {tuple(z_prebinary.shape)}")
    print(f"hash_code shape  : {tuple(hash_code.shape)}")
    print(f"logits shape     : {tuple(logits.shape)}")

    total, e1, e2, e3, l_zm = criterion(
        z_prebinary=z_prebinary,
        hash_code=hash_code,
        logits=logits,
        labels=dummy_labels,
        chaotic_tau=None,
    )
    print(
        f"loss -> total={total.item():.4f}, "
        f"e1={e1.item():.4f}, e2={e2.item():.4f}, "
        f"e3={e3.item():.4f}, zm={l_zm.item():.4f}"
    )
    total.backward()
    print("✅ 无 chaotic_tau backward 正常")

    # 2) global tau
    model.zero_grad(set_to_none=True)
    tau_global = torch.linspace(-0.015, 0.015, HASH_BIT)

    z_prebinary2, hash_code2, logits2 = model(
        dummy_images,
        beta=1.0,
        chaotic_tau=tau_global,
        return_prebinary=True,
    )
    print("\n[Case 2] global chaotic_tau [D]")
    print(f"z_prebinary shape: {tuple(z_prebinary2.shape)}")
    print(f"hash_code shape  : {tuple(hash_code2.shape)}")
    print(f"logits shape     : {tuple(logits2.shape)}")

    total2, e1_2, e2_2, e3_2, l_zm_2 = criterion(
        z_prebinary=z_prebinary2,
        hash_code=hash_code2,
        logits=logits2,
        labels=dummy_labels,
        chaotic_tau=tau_global,
    )
    print(
        f"loss -> total={total2.item():.4f}, "
        f"e1={e1_2.item():.4f}, e2={e2_2.item():.4f}, "
        f"e3={e3_2.item():.4f}, zm={l_zm_2.item():.4f}"
    )
    total2.backward()
    print("✅ global chaotic_tau backward 正常")

    # 3) per-sample tau
    model.zero_grad(set_to_none=True)
    tau_batch = torch.randn(BATCH_SIZE, HASH_BIT) * 0.01

    z_prebinary3, hash_code3, logits3 = model(
        dummy_images,
        beta=1.0,
        chaotic_tau=tau_batch,
        return_prebinary=True,
    )
    print("\n[Case 3] per-sample chaotic_tau [B, D]")
    print(f"z_prebinary shape: {tuple(z_prebinary3.shape)}")
    print(f"hash_code shape  : {tuple(hash_code3.shape)}")
    print(f"logits shape     : {tuple(logits3.shape)}")

    total3, e1_3, e2_3, e3_3, l_zm_3 = criterion(
        z_prebinary=z_prebinary3,
        hash_code=hash_code3,
        logits=logits3,
        labels=dummy_labels,
        chaotic_tau=tau_batch,
    )
    print(
        f"loss -> total={total3.item():.4f}, "
        f"e1={e1_3.item():.4f}, e2={e2_3.item():.4f}, "
        f"e3={e3_3.item():.4f}, zm={l_zm_3.item():.4f}"
    )
    total3.backward()
    print("✅ per-sample chaotic_tau backward 正常")

    print("\n🎉 chaotic_zm_model.py 点火测试完成。")