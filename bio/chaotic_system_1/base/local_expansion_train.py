import os
os.environ["OMP_NUM_THREADS"] = "1"

import sys
import time
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Sampler


CURRENT_DIR = Path(__file__).resolve().parent
sys.path.append(str(CURRENT_DIR))

from config import (
    EXPERIMENT_NAME,
    DATASET_DIR,
    CHECKPOINT_DIR,
    SEED,
    HASH_BIT,
    PRETRAINED,
    EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    BETA_START,
    BETA_END,
    ALPHA_QUANT,
    ALPHA_BALANCE,
    ALPHA_POS,
    ALPHA_NEG,
    LOCAL_EPS,
    GAMMA_POS,
    GAMMA_NEG,
    CRITICAL_TAU,
    PAIR_SELECTION,
    USE_BALANCED_BATCH_SAMPLER,
    IDENTITIES_PER_BATCH,
    INSTANCES_PER_IDENTITY,
    NUM_WORKERS,
    PRINT_PAIR_STATS,
)

sys.path.append(str(DATASET_DIR))
from dataset import get_dataloaders

from local_expansion_model import LocalExpansionHashNet, ControlledExpansionLoss


class BalancedIdentityBatchSampler(Sampler[list[int]]):
    """
    每个 batch = P 个身份 * K 个样本。
    这样每个 anchor 基本都能在 batch 内找到正样本，
    让 hard positive / hard negative 选择真正生效。
    """

    def __init__(
        self,
        dataset,
        identities_per_batch: int,
        instances_per_identity: int,
        seed: int = 42,
    ):
        self.dataset = dataset
        self.identities_per_batch = int(identities_per_batch)
        self.instances_per_identity = int(instances_per_identity)
        self.seed = int(seed)
        self.epoch = 0

        self.batch_size = self.identities_per_batch * self.instances_per_identity
        if self.batch_size <= 0:
            raise ValueError("balanced sampler batch_size must be positive")

        self.label_to_indices = defaultdict(list)
        for idx, image_path in enumerate(dataset.image_paths):
            finger_id = Path(image_path).name.split("_")[0]
            label = int(dataset.id_to_label[finger_id])
            self.label_to_indices[label].append(idx)

        self.labels = sorted(self.label_to_indices.keys())
        if len(self.labels) < self.identities_per_batch:
            raise ValueError(
                f"Not enough identities for balanced sampler: "
                f"need {self.identities_per_batch}, got {len(self.labels)}"
            )

        self.num_batches = max(1, len(dataset) // self.batch_size)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)

        for _ in range(self.num_batches):
            selected_labels = rng.sample(self.labels, k=self.identities_per_batch)
            batch = []

            for label in selected_labels:
                indices = self.label_to_indices[label]
                if len(indices) >= self.instances_per_identity:
                    chosen = rng.sample(indices, k=self.instances_per_identity)
                else:
                    chosen = [rng.choice(indices) for _ in range(self.instances_per_identity)]
                batch.extend(chosen)

            rng.shuffle(batch)
            yield batch

    def __len__(self):
        return self.num_batches


def build_train_loader():
    base_train_loader, test_loader, num_classes = get_dataloaders(batch_size=BATCH_SIZE)

    if not USE_BALANCED_BATCH_SAMPLER:
        return base_train_loader, test_loader, num_classes

    expected_batch_size = IDENTITIES_PER_BATCH * INSTANCES_PER_IDENTITY
    if expected_batch_size != BATCH_SIZE:
        raise ValueError(
            f"BATCH_SIZE={BATCH_SIZE} but balanced sampler uses "
            f"{IDENTITIES_PER_BATCH} * {INSTANCES_PER_IDENTITY} = {expected_batch_size}"
        )

    batch_sampler = BalancedIdentityBatchSampler(
        dataset=base_train_loader.dataset,
        identities_per_batch=IDENTITIES_PER_BATCH,
        instances_per_identity=INSTANCES_PER_IDENTITY,
        seed=SEED,
    )
    balanced_train_loader = DataLoader(
        base_train_loader.dataset,
        batch_sampler=batch_sampler,
        num_workers=NUM_WORKERS,
    )
    return balanced_train_loader, test_loader, num_classes


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_linear_beta(epoch: int, total_epochs: int, beta_start: float, beta_end: float) -> float:
    if total_epochs <= 1:
        return float(beta_end)
    ratio = (epoch - 1) / (total_epochs - 1)
    return float(beta_start + (beta_end - beta_start) * ratio)


def train_model():
    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔥 当前使用设备: {device}")
    print(f"🧪 实验名: {EXPERIMENT_NAME}")
    print(f"📌 hash bit      = {HASH_BIT}")
    print(f"📌 beta schedule = {BETA_START} -> {BETA_END}")
    print(f"📌 local eps     = {LOCAL_EPS}")
    print(f"📌 gamma pos/neg = {GAMMA_POS} / {GAMMA_NEG}")
    print(f"📌 critical tau  = {CRITICAL_TAU}")
    print(f"📌 pair select   = {PAIR_SELECTION}")
    print(f"📌 balanced batch= {USE_BALANCED_BATCH_SAMPLER}")
    if USE_BALANCED_BATCH_SAMPLER:
        print(f"📌 P x K         = {IDENTITIES_PER_BATCH} x {INSTANCES_PER_IDENTITY}")

    print("\n📦 正在加载 DataLoader...")
    train_loader, test_loader, num_classes = build_train_loader()
    print(f"✅ num_classes = {num_classes}")
    print(f"✅ train batches = {len(train_loader)}")
    print(f"✅ test batches  = {len(test_loader)}")

    print("\n🧠 正在初始化 LocalExpansionHashNet...")
    model = LocalExpansionHashNet(
        num_classes=num_classes,
        hash_bit=HASH_BIT,
        pretrained=PRETRAINED,
    ).to(device)

    criterion = ControlledExpansionLoss(
        alpha_quant=ALPHA_QUANT,
        alpha_balance=ALPHA_BALANCE,
        alpha_pos=ALPHA_POS,
        alpha_neg=ALPHA_NEG,
        local_eps=LOCAL_EPS,
        gamma_pos=GAMMA_POS,
        gamma_neg=GAMMA_NEG,
        critical_tau=CRITICAL_TAU,
        pair_selection=PAIR_SELECTION,
    )
    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_loss = float("inf")
    best_path = CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_best.pth"

    print("\n🚀================ 开始训练 local expansion 实验 ================🚀")
    for epoch in range(1, EPOCHS + 1):
        epoch_start_time = time.time()
        current_beta = get_linear_beta(epoch, EPOCHS, BETA_START, BETA_END)

        model.train()
        running = {
            "total": 0.0,
            "loss_id": 0.0,
            "loss_quant": 0.0,
            "loss_balance": 0.0,
            "loss_pos": 0.0,
            "loss_neg": 0.0,
            "pos_score_mean": 0.0,
            "neg_score_mean": 0.0,
            "pos_soft_hd_mean": 0.0,
            "neg_soft_hd_mean": 0.0,
            "positive_pairs": 0.0,
            "negative_pairs": 0.0,
        }

        batch_sampler = getattr(train_loader, "batch_sampler", None)
        if hasattr(batch_sampler, "set_epoch"):
            batch_sampler.set_epoch(epoch)

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            features, z_prebinary, hash_code, logits = model(
                images,
                beta=current_beta,
                return_features=True,
            )

            total_loss, stats = criterion(
                model=model,
                features=features,
                z_prebinary=z_prebinary,
                hash_code=hash_code,
                logits=logits,
                labels=labels,
                beta=current_beta,
            )

            total_loss.backward()
            optimizer.step()

            for key in running:
                running[key] += stats[key]

        num_batches = len(train_loader)
        avg = {key: value / num_batches for key, value in running.items()}
        epoch_duration = time.time() - epoch_start_time

        print(f"Epoch [{epoch:02d}/{EPOCHS}] | Time: {epoch_duration:.1f}s | Beta: {current_beta:.2f}")
        print(
            f"  total={avg['total']:.4f} | id={avg['loss_id']:.4f} | "
            f"quant={avg['loss_quant']:.4f} | balance={avg['loss_balance']:.4f}"
        )
        print(
            f"  pos={avg['loss_pos']:.4f} | neg={avg['loss_neg']:.4f} | "
            f"pos_score={avg['pos_score_mean']:.4f} | neg_score={avg['neg_score_mean']:.4f}"
        )
        print(
            f"  pos_soft_hd={avg['pos_soft_hd_mean']:.4f} | "
            f"neg_soft_hd={avg['neg_soft_hd_mean']:.4f}"
        )
        if PRINT_PAIR_STATS:
            print(
                f"  positive_pairs={avg['positive_pairs']:.2f} | "
                f"negative_pairs={avg['negative_pairs']:.2f}"
            )
        print("-" * 60)

        if avg["total"] < best_loss:
            best_loss = avg["total"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_loss": best_loss,
                    "beta": current_beta,
                },
                best_path,
            )
            print(f"🌟 发现更优模型，已保存到: {best_path}")

    print("\n🎉 local expansion 实验训练结束。")


if __name__ == "__main__":
    train_model()
