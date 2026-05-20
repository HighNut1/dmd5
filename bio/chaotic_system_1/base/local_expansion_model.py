from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torchvision.models as models


class ControlledBinaryHead(nn.Module):
    """
    仅在最后的二值化头上做受控局部扩张。

    z = fc(features)
    h = tanh(beta * z)
    """

    def __init__(self, in_features: int, hash_bit: int):
        super().__init__()
        self.fc = nn.Linear(in_features, hash_bit)

    def forward_from_features(
        self,
        features: torch.Tensor,
        beta: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_prebinary = self.fc(features)
        hash_code = torch.tanh(beta * z_prebinary)
        return z_prebinary, hash_code

    def forward(
        self,
        features: torch.Tensor,
        beta: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.forward_from_features(features=features, beta=beta)


class LocalExpansionHashNet(nn.Module):
    """
    主干仍然是稳定的 ResNet，局部扩张只作用在 hash head。
    """

    def __init__(
        self,
        num_classes: int = 70,
        hash_bit: int = 1024,
        pretrained: bool = True,
    ):
        super().__init__()

        resnet = models.resnet34(weights="DEFAULT" if pretrained else None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        in_features = resnet.fc.in_features

        self.hash_head = ControlledBinaryHead(in_features=in_features, hash_bit=hash_bit)
        self.classifier = nn.Linear(hash_bit, num_classes)

        self.hash_bit = hash_bit
        self.num_classes = num_classes

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return features.view(features.size(0), -1)

    def forward_from_features(
        self,
        features: torch.Tensor,
        beta: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_prebinary, hash_code = self.hash_head(features, beta=beta)
        logits = self.classifier(hash_code)
        return z_prebinary, hash_code, logits

    def forward(
        self,
        x: torch.Tensor,
        beta: float = 1.0,
        return_features: bool = False,
    ):
        features = self.extract_features(x)
        z_prebinary, hash_code, logits = self.forward_from_features(features, beta=beta)

        if return_features:
            return features, z_prebinary, hash_code, logits
        return z_prebinary, hash_code, logits


class ControlledExpansionLoss(nn.Module):
    """
    目标分成四块：
    1. 分类损失：保持语义可分
    2. 二值逼近损失：让 soft hash 远离 0
    3. 比特平衡损失：避免全 1 / 全 0
    4. 局部扩张正则：
       - 正样本方向：尽量稳定
       - 负样本方向：允许适度扩张

    这里不直接优化经典 Lyapunov 指数，而是用 batch 内有限步方向扰动，
    近似地衡量 hash head 在局部的方向放大率。
    """

    def __init__(
        self,
        alpha_quant: float = 0.01,
        alpha_balance: float = 0.01,
        alpha_pos: float = 0.02,
        alpha_neg: float = 0.02,
        local_eps: float = 0.05,
        gamma_pos: float = 0.0,
        gamma_neg: float = 0.10,
        critical_tau: float = 0.25,
        pair_selection: str = "hardest_soft_hamming",
    ):
        super().__init__()
        self.criterion_cls = nn.CrossEntropyLoss()

        self.alpha_quant = alpha_quant
        self.alpha_balance = alpha_balance
        self.alpha_pos = alpha_pos
        self.alpha_neg = alpha_neg

        self.local_eps = float(local_eps)
        self.gamma_pos = float(gamma_pos)
        self.gamma_neg = float(gamma_neg)
        self.critical_tau = float(critical_tau)
        self.pair_selection = str(pair_selection)
        self.tiny = 1e-6

    def _pairwise_soft_hamming(self, hash_code: torch.Tensor) -> torch.Tensor:
        bit_dim = float(hash_code.shape[1])
        similarity = torch.matmul(hash_code, hash_code.t()) / bit_dim
        return torch.clamp(0.5 * (1.0 - similarity), min=0.0, max=1.0)

    def _pair_soft_hamming(
        self,
        anchor_code: torch.Tensor,
        partner_code: torch.Tensor,
    ) -> torch.Tensor:
        bit_dim = float(anchor_code.shape[1])
        similarity = torch.sum(anchor_code * partner_code, dim=1) / bit_dim
        return torch.clamp(0.5 * (1.0 - similarity), min=0.0, max=1.0)

    def _choose_partner(
        self,
        candidate_indices: torch.Tensor,
        candidate_distances: torch.Tensor,
        hardest: bool,
    ) -> Tuple[int, float]:
        if self.pair_selection == "first":
            chosen_idx = int(candidate_indices[0].item())
            chosen_distance = float(candidate_distances[0].item())
            return chosen_idx, chosen_distance

        if hardest:
            chosen_pos = int(torch.argmax(candidate_distances).item())
        else:
            chosen_pos = int(torch.argmin(candidate_distances).item())

        chosen_idx = int(candidate_indices[chosen_pos].item())
        chosen_distance = float(candidate_distances[chosen_pos].item())
        return chosen_idx, chosen_distance

    def _build_pair_indices(
        self,
        labels: torch.Tensor,
        pairwise_soft_hamming: torch.Tensor,
    ):
        batch_size = labels.shape[0]

        pos_anchor = []
        pos_partner = []
        pos_soft_hd = []
        neg_anchor = []
        neg_partner = []
        neg_soft_hd = []

        for i in range(batch_size):
            same_mask = labels == labels[i]
            diff_mask = labels != labels[i]

            same_indices = torch.where(same_mask)[0]
            same_indices = same_indices[same_indices != i]
            diff_indices = torch.where(diff_mask)[0]

            if same_indices.numel() > 0:
                same_distances = pairwise_soft_hamming[i, same_indices]
                pos_j, pos_dist = self._choose_partner(
                    candidate_indices=same_indices,
                    candidate_distances=same_distances,
                    hardest=True,
                )
                pos_anchor.append(i)
                pos_partner.append(pos_j)
                pos_soft_hd.append(pos_dist)

            if diff_indices.numel() > 0:
                diff_distances = pairwise_soft_hamming[i, diff_indices]
                neg_j, neg_dist = self._choose_partner(
                    candidate_indices=diff_indices,
                    candidate_distances=diff_distances,
                    hardest=False,
                )
                neg_anchor.append(i)
                neg_partner.append(neg_j)
                neg_soft_hd.append(neg_dist)

        device = labels.device
        return (
            torch.tensor(pos_anchor, dtype=torch.long, device=device),
            torch.tensor(pos_partner, dtype=torch.long, device=device),
            torch.tensor(pos_soft_hd, dtype=torch.float32, device=device),
            torch.tensor(neg_anchor, dtype=torch.long, device=device),
            torch.tensor(neg_partner, dtype=torch.long, device=device),
            torch.tensor(neg_soft_hd, dtype=torch.float32, device=device),
        )

    def _critical_mask(self, z_prebinary: torch.Tensor) -> torch.Tensor:
        return torch.exp(-torch.abs(z_prebinary) / (self.critical_tau + self.tiny))

    def _directional_expansion_score(
        self,
        model: LocalExpansionHashNet,
        anchor_features: torch.Tensor,
        anchor_z: torch.Tensor,
        direction: torch.Tensor,
        beta: float,
    ) -> torch.Tensor:
        direction_norm = direction.norm(p=2, dim=1, keepdim=True)
        direction_unit = direction / (direction_norm + self.tiny)

        perturbed_features = anchor_features + self.local_eps * direction_unit
        perturbed_z, _ = model.hash_head.forward_from_features(
            perturbed_features,
            beta=beta,
        )

        weighted_delta = self._critical_mask(anchor_z) * (perturbed_z - anchor_z)
        delta_norm = weighted_delta.norm(p=2, dim=1)

        return torch.log((delta_norm + self.tiny) / (self.local_eps + self.tiny))

    def forward(
        self,
        model: LocalExpansionHashNet,
        features: torch.Tensor,
        z_prebinary: torch.Tensor,
        hash_code: torch.Tensor,
        logits: torch.Tensor,
        labels: torch.Tensor,
        beta: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_id = self.criterion_cls(logits, labels)

        loss_quant = torch.mean((torch.abs(hash_code) - 1.0) ** 2)
        batch_mean = torch.mean(hash_code, dim=0)
        loss_balance = torch.mean(batch_mean ** 2)

        pairwise_soft_hamming = self._pairwise_soft_hamming(hash_code.detach())

        pos_anchor, pos_partner, _, neg_anchor, neg_partner, _ = self._build_pair_indices(
            labels=labels,
            pairwise_soft_hamming=pairwise_soft_hamming,
        )

        if pos_anchor.numel() > 0:
            pos_direction = features[pos_partner] - features[pos_anchor]
            pos_score = self._directional_expansion_score(
                model=model,
                anchor_features=features[pos_anchor],
                anchor_z=z_prebinary[pos_anchor],
                direction=pos_direction,
                beta=beta,
            )
            loss_pos = torch.relu(pos_score - self.gamma_pos).mean()
            pos_soft_hd = self._pair_soft_hamming(hash_code[pos_anchor], hash_code[pos_partner])
            pos_score_mean = float(pos_score.detach().mean().item())
            pos_soft_hd_mean = float(pos_soft_hd.detach().mean().item())
        else:
            loss_pos = features.new_tensor(0.0)
            pos_score_mean = 0.0
            pos_soft_hd_mean = 0.0

        if neg_anchor.numel() > 0:
            neg_direction = features[neg_partner] - features[neg_anchor]
            neg_score = self._directional_expansion_score(
                model=model,
                anchor_features=features[neg_anchor],
                anchor_z=z_prebinary[neg_anchor],
                direction=neg_direction,
                beta=beta,
            )
            loss_neg = torch.relu(self.gamma_neg - neg_score).mean()
            neg_soft_hd = self._pair_soft_hamming(hash_code[neg_anchor], hash_code[neg_partner])
            neg_score_mean = float(neg_score.detach().mean().item())
            neg_soft_hd_mean = float(neg_soft_hd.detach().mean().item())
        else:
            loss_neg = features.new_tensor(0.0)
            neg_score_mean = 0.0
            neg_soft_hd_mean = 0.0

        total_loss = (
            loss_id
            + self.alpha_quant * loss_quant
            + self.alpha_balance * loss_balance
            + self.alpha_pos * loss_pos
            + self.alpha_neg * loss_neg
        )

        stats = {
            "total": float(total_loss.detach().item()),
            "loss_id": float(loss_id.detach().item()),
            "loss_quant": float(loss_quant.detach().item()),
            "loss_balance": float(loss_balance.detach().item()),
            "loss_pos": float(loss_pos.detach().item()),
            "loss_neg": float(loss_neg.detach().item()),
            "positive_pairs": int(pos_anchor.numel()),
            "negative_pairs": int(neg_anchor.numel()),
            "pos_score_mean": pos_score_mean,
            "neg_score_mean": neg_score_mean,
            "pos_soft_hd_mean": pos_soft_hd_mean,
            "neg_soft_hd_mean": neg_soft_hd_mean,
        }
        return total_loss, stats


if __name__ == "__main__":
    print("🚀 local_expansion_model.py 点火测试开始...")

    torch.manual_seed(0)

    model = LocalExpansionHashNet(
        num_classes=6,
        hash_bit=64,
        pretrained=False,
    )
    criterion = ControlledExpansionLoss(
        alpha_quant=0.01,
        alpha_balance=0.01,
        alpha_pos=0.02,
        alpha_neg=0.02,
        local_eps=0.05,
        gamma_pos=-1.0,
        gamma_neg=0.1,
        critical_tau=0.25,
        pair_selection="hardest_soft_hamming",
    )

    images = torch.randn(6, 3, 224, 224)
    labels = torch.tensor([0, 0, 1, 1, 2, 3], dtype=torch.long)

    features, z_prebinary, hash_code, logits = model(
        images,
        beta=2.0,
        return_features=True,
    )

    total_loss, stats = criterion(
        model=model,
        features=features,
        z_prebinary=z_prebinary,
        hash_code=hash_code,
        logits=logits,
        labels=labels,
        beta=2.0,
    )
    total_loss.backward()

    print(f"features shape    : {tuple(features.shape)}")
    print(f"z_prebinary shape : {tuple(z_prebinary.shape)}")
    print(f"hash_code shape   : {tuple(hash_code.shape)}")
    print(f"logits shape      : {tuple(logits.shape)}")
    print(f"loss stats        : {stats}")
    print("✅ local_expansion_model.py 点火测试通过。")
