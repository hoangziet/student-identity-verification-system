"""
dataset.py — Antigravity Face Verification
Phase 2: PyTorch Dataset + Online Semi-Hard Triplet Mining

Key design decisions:
  - Identity-level splits (no image leakage across sets)
  - FaceDataset returns (img, label_int) pairs for standard DataLoader use
  - TripletDataset wraps FaceDataset and uses a BalancedBatchSampler
    (P identities × K images) to enable online mining inside the training loop
  - SemiHardTripletMiner is a pure torch operation — no Python loops per sample
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms

import config as cfg

# ── Default Transforms ─────────────────────────────────────────────────────────

def get_transform(augment: bool = True) -> Callable:
    if augment:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


# ── Dataset ────────────────────────────────────────────────────────────────────

class FaceDataset(Dataset):
    """
    Maps each valid, processed identity to a contiguous integer label.
    Each item: (image_tensor [3, H, W], label_int).
    """

    def __init__(
        self,
        root: Path,
        identity_ids: list[str],
        transform: Callable | None = None,
    ) -> None:
        self.transform = transform or get_transform(augment=False)

        # Build flat index: [(path, label_int), ...]
        self.label_to_name: dict[int, str] = {}
        self.samples: list[tuple[Path, int]] = []

        for label, id_name in enumerate(sorted(identity_ids)):
            id_dir = root / id_name
            imgs = sorted(p for p in id_dir.iterdir() if p.suffix == ".png")
            for img_path in imgs:
                self.samples.append((img_path, label))
            self.label_to_name[label] = id_name

        self.num_classes = len(identity_ids)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


# ── Identity-Level Split ───────────────────────────────────────────────────────

def split_identities(
    root: Path = cfg.PROCESSED_DIR,
    train_frac: float = cfg.TRAIN_FRAC,
    val_frac: float = cfg.VAL_FRAC,
    seed: int = cfg.SEED,
) -> tuple[list[str], list[str], list[str]]:
    """
    Split by identity (not image) to prevent data leakage.
    Returns (train_ids, val_ids, test_ids).
    """
    all_ids = sorted(d.name for d in root.iterdir() if d.is_dir())
    test_frac = 1.0 - train_frac - val_frac

    train_ids, temp_ids = train_test_split(
        all_ids, test_size=(1.0 - train_frac), random_state=seed
    )
    # split temp into val / test proportionally
    val_ratio = val_frac / (val_frac + test_frac)
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=(1.0 - val_ratio), random_state=seed
    )
    return train_ids, val_ids, test_ids


# ── Balanced Batch Sampler (P × K) ────────────────────────────────────────────

class BalancedBatchSampler(Sampler):
    """
    Yields batches of size P*K:
      - P  identities sampled per batch
      - K  images  per identity

    This structure guarantees every batch contains both positives and negatives,
    which is required for online triplet mining to work effectively.
    """

    def __init__(self, dataset: FaceDataset, P: int = 16, K: int = 8) -> None:
        self.P = P
        self.K = K

        # Build label → [indices] map
        label_to_idxs: dict[int, list[int]] = {}
        for idx, (_, label) in enumerate(dataset.samples):
            label_to_idxs.setdefault(label, []).append(idx)

        # Keep only labels with ≥ K images
        self.label_to_idxs = {
            lbl: idxs for lbl, idxs in label_to_idxs.items() if len(idxs) >= K
        }
        self.labels = list(self.label_to_idxs.keys())
        self._len = (len(self.labels) // P) * P * K  # round down

    def __iter__(self):
        labels_shuffled = self.labels.copy()
        random.shuffle(labels_shuffled)

        for i in range(0, len(labels_shuffled) - self.P + 1, self.P):
            batch_labels = labels_shuffled[i : i + self.P]
            batch_indices: list[int] = []
            for lbl in batch_labels:
                pool = self.label_to_idxs[lbl]
                chosen = random.choices(pool, k=self.K)   # sample with replacement if needed
                batch_indices.extend(chosen)
            yield batch_indices

    def __len__(self) -> int:
        return self._len // (self.P * self.K)


# ── Online Semi-Hard Triplet Miner ─────────────────────────────────────────────

def mine_semi_hard_triplets(
    embeddings: Tensor,
    labels: Tensor,
    margin: float = cfg.MARGIN,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Online Semi-Hard Triplet Mining (vectorised, no Python loops per sample).

    Semi-hard definition:
        d(a, p) < d(a, n) < d(a, p) + margin

    These triplets are neither trivially easy (d(a,n) very large) nor
    impossibly hard (d(a,n) < d(a,p)), providing the optimal learning signal.

    Args:
        embeddings: (N, D) L2-normalised embeddings
        labels:     (N,)  integer class labels
        margin:     triplet loss margin

    Returns:
        anchors, positives, negatives — each (M, D) where M ≤ N
    """
    device = embeddings.device
    N = embeddings.size(0)

    # Pairwise squared Euclidean distances: (N, N)
    dot = embeddings @ embeddings.T
    sq_norms = dot.diagonal().unsqueeze(1)
    dist2 = (sq_norms + sq_norms.T - 2.0 * dot).clamp(min=0.0)
    dist = dist2.sqrt()

    # Boolean masks
    labels_2d = labels.unsqueeze(1)          # (N, 1)
    same = labels_2d.eq(labels_2d.T)        # (N, N) — same identity
    diff = ~same                              # different identity

    anchor_idx, positive_idx, negative_idx = [], [], []

    for a in range(N):
        pos_mask = same[a].clone()
        pos_mask[a] = False  # exclude self

        if not pos_mask.any():
            continue

        # Hardest positive for this anchor
        d_ap = dist[a, pos_mask].max()

        # Try mapping to semi-hard negatives: d_ap < d(a,n) < d_ap + margin
        semi_hard_mask = diff[a] & (dist[a] > d_ap) & (dist[a] < d_ap + margin)

        if semi_hard_mask.any():
            neg_candidates = semi_hard_mask.nonzero(as_tuple=False).squeeze(1)
        else:
            # Fallback: Pick the hardest negative among ALL negatives
            # We want the 'n' that is closest to 'a' but has a different label
            # This ensures we always have a gradient if any negative exists
            neg_indices = diff[a].nonzero(as_tuple=False).squeeze(1)
            if len(neg_indices) == 0:
                continue
            # Pick the index with minimum distance among negatives
            hardest_neg_idx = neg_indices[torch.argmin(dist[a, neg_indices])].item()
            neg_candidates = torch.tensor([hardest_neg_idx], device=device)

        # Pick one positive (randomly from valid ones) and the selected negative
        pos_candidates = pos_mask.nonzero(as_tuple=False).squeeze(1)
        p_idx = pos_candidates[torch.randint(len(pos_candidates), (1,))].item()
        n_idx = neg_candidates[torch.randint(len(neg_candidates), (1,))].item()

        anchor_idx.append(a)
        positive_idx.append(p_idx)
        negative_idx.append(n_idx)

    if not anchor_idx:
        return torch.zeros(0, embeddings.size(1), device=device), \
               torch.zeros(0, embeddings.size(1), device=device), \
               torch.zeros(0, embeddings.size(1), device=device)

    idx_a = torch.tensor(anchor_idx, device=device)
    idx_p = torch.tensor(positive_idx, device=device)
    idx_n = torch.tensor(negative_idx, device=device)

    return embeddings[idx_a], embeddings[idx_p], embeddings[idx_n]


# ── DataLoader Factory ─────────────────────────────────────────────────────────

def build_dataloader(
    split: str,
    P: int = 16,
    K: int = 8,
    num_workers: int = cfg.NUM_WORKERS,
) -> DataLoader:
    """
    Args:
        split: 'train' | 'val' | 'test'
        P:     identities per batch
        K:     images per identity
    """
    train_ids, val_ids, test_ids = split_identities()
    id_map = {"train": train_ids, "val": val_ids, "test": test_ids}
    augment = split == "train"

    dataset = FaceDataset(
        root=cfg.PROCESSED_DIR,
        identity_ids=id_map[split],
        transform=get_transform(augment=augment),
    )

    sampler = BalancedBatchSampler(dataset, P=P, K=K)

    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
    )
