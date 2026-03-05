"""
evaluate.py — Antigravity Face Verification
Phase 4: Verification accuracy evaluation using Euclidean distance threshold.

Metrics:
  - Verification Accuracy @ optimal threshold
  - TAR @ FAR=0.001 (True Accept Rate at 0.1% False Accept Rate)
  - AUC of the ROC curve

Usage:
    python evaluate.py                          # eval on test set
    python evaluate.py --split val              # eval on val set
    python evaluate.py --threshold 0.9          # fixed threshold
    python evaluate.py --n-pairs 50000          # more pairs
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

import config as cfg
from dataset import FaceDataset, get_transform, split_identities
from model import EmbeddingNet


# ── Embedding Extraction ───────────────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(
    model: EmbeddingNet,
    dataset: FaceDataset,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        embeddings : (N, EMBED_DIM) float32
        labels     : (N,)           int64
    """
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
    )
    model.eval()
    all_embs, all_labels = [], []

    for imgs, labels in tqdm(loader, desc="Extracting embeddings", file=sys.stdout):
        imgs = imgs.to(device, non_blocking=True)
        embs = model(imgs).cpu().numpy()
        all_embs.append(embs)
        all_labels.append(labels.numpy())

    return np.concatenate(all_embs), np.concatenate(all_labels)


# ── Pair Generation ────────────────────────────────────────────────────────────

def generate_pairs(
    labels: np.ndarray,
    n_pairs: int,
    seed: int = cfg.SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Randomly sample n_pairs/2 genuine (same-identity) and n_pairs/2
    impostor (different-identity) pairs.

    Returns:
        idx1, idx2 : pair indices into embeddings
        is_genuine : bool array (1=genuine, 0=impostor)
    """
    rng = np.random.default_rng(seed)
    unique_labels = np.unique(labels)

    label_to_idxs: dict[int, np.ndarray] = {
        lbl: np.where(labels == lbl)[0] for lbl in unique_labels
    }

    half = n_pairs // 2
    idx1_list, idx2_list, genuine_list = [], [], []

    # Genuine pairs
    generated = 0
    while generated < half:
        lbl = rng.choice(unique_labels)
        idxs = label_to_idxs[lbl]
        if len(idxs) < 2:
            continue
        i, j = rng.choice(idxs, size=2, replace=False)
        idx1_list.append(i)
        idx2_list.append(j)
        genuine_list.append(1)
        generated += 1

    # Impostor pairs
    generated = 0
    while generated < half:
        lbl_a, lbl_b = rng.choice(unique_labels, size=2, replace=False)
        i = rng.choice(label_to_idxs[lbl_a])
        j = rng.choice(label_to_idxs[lbl_b])
        idx1_list.append(i)
        idx2_list.append(j)
        genuine_list.append(0)
        generated += 1

    idx1      = np.array(idx1_list)
    idx2      = np.array(idx2_list)
    is_genuine = np.array(genuine_list, dtype=bool)

    # Shuffle
    perm = rng.permutation(len(idx1))
    return idx1[perm], idx2[perm], is_genuine[perm]


# ── Metrics ────────────────────────────────────────────────────────────────────

def compute_metrics(
    distances: np.ndarray,
    is_genuine: np.ndarray,
    threshold: float | None = None,
) -> dict[str, float]:
    """
    Args:
        distances  : Euclidean distances per pair
        is_genuine : ground-truth labels (True = same person)
        threshold  : if None, find the optimal threshold on this set

    Returns dict with: threshold, accuracy, TAR@FAR0.001, AUC
    """
    # ROC uses similarity → flip sign of distance
    similarity = -distances
    fpr, tpr, thresholds_roc = roc_curve(is_genuine.astype(int), similarity)
    auc = roc_auc_score(is_genuine.astype(int), similarity)

    # TAR @ FAR = 0.001
    target_far = 0.001
    idx = np.searchsorted(fpr, target_far)
    tar_at_far = float(tpr[min(idx, len(tpr) - 1)])

    # Optimal distance threshold (maximise accuracy)
    best_acc  = 0.0
    best_thr  = threshold if threshold is not None else 0.0

    if threshold is None:
        # Sweep candidate thresholds
        candidates = np.percentile(distances, np.linspace(1, 99, 200))
        for thr in candidates:
            preds = distances < thr
            acc   = (preds == is_genuine).mean()
            if acc > best_acc:
                best_acc = acc
                best_thr = thr
    else:
        preds    = distances < threshold
        best_acc = (preds == is_genuine).mean()
        best_thr = threshold

    return {
        "threshold": float(best_thr),
        "accuracy":  float(best_acc),
        "TAR@FAR0.001": float(tar_at_far),
        "AUC": float(auc),
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main(
    split: str = "test",
    n_pairs: int = cfg.N_EVAL_PAIRS,
    threshold: float | None = None,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[evaluate] Device: {device} | Split: {split} | Pairs: {n_pairs:,}")

    # ── Load model ─────────────────────────────────────────────────────────────
    best_ckpt = cfg.CHECKPOINT_DIR / "best.pt"
    if not best_ckpt.exists():
        raise FileNotFoundError(
            f"No checkpoint found at {best_ckpt}. Run train.py first."
        )

    model = EmbeddingNet(pretrained=False).to(device)
    ckpt  = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"[evaluate] Loaded checkpoint (epoch {ckpt['epoch']}, val_loss={ckpt['val_loss']:.4f})")

    # ── Dataset ────────────────────────────────────────────────────────────────
    train_ids, val_ids, test_ids = split_identities()
    id_map  = {"train": train_ids, "val": val_ids, "test": test_ids}
    ids     = id_map[split]
    dataset = FaceDataset(
        root=cfg.PROCESSED_DIR,
        identity_ids=ids,
        transform=get_transform(augment=False),
    )
    print(f"[evaluate] {len(ids)} identities | {len(dataset)} images")

    # ── Extract embeddings ─────────────────────────────────────────────────────
    embeddings, labels = extract_embeddings(model, dataset, device)

    # ── Pairs & distances ──────────────────────────────────────────────────────
    idx1, idx2, is_genuine = generate_pairs(labels, n_pairs=n_pairs)
    emb1 = embeddings[idx1]
    emb2 = embeddings[idx2]
    distances = np.linalg.norm(emb1 - emb2, axis=1)

    # ── Metrics ────────────────────────────────────────────────────────────────
    metrics = compute_metrics(distances, is_genuine, threshold=threshold)

    print("\n" + "─" * 50)
    print(f"  Split             : {split}")
    print(f"  Pairs evaluated   : {n_pairs:,}")
    print(f"  Optimal threshold : {metrics['threshold']:.4f}")
    print(f"  Verification Acc  : {metrics['accuracy']*100:.2f}%")
    print(f"  TAR @ FAR=0.001   : {metrics['TAR@FAR0.001']*100:.2f}%")
    print(f"  AUC               : {metrics['AUC']:.4f}")
    print("─" * 50)

    # ── Save Results ───────────────────────────────────────────────────────────
    res_path = cfg.CHECKPOINT_DIR / "eval_results.npz"
    # Re-calculate ROC for saving (to get full curves)
    similarity = -distances
    fpr, tpr, thresholds_roc = roc_curve(is_genuine.astype(int), similarity)
    
    np.savez(
        res_path,
        distances=distances,
        is_genuine=is_genuine,
        fpr=fpr,
        tpr=tpr,
        thresholds_roc=thresholds_roc,
        metrics=metrics
    )
    print(f"[evaluate] Saved results to {res_path}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Antigravity — Evaluate face verification")
    parser.add_argument("--split",     default="test",             help="'train' | 'val' | 'test'")
    parser.add_argument("--n-pairs",   type=int, default=cfg.N_EVAL_PAIRS)
    parser.add_argument("--threshold", type=float, default=None,  help="Fixed distance threshold (optional)")
    args = parser.parse_args()
    main(split=args.split, n_pairs=args.n_pairs, threshold=args.threshold)
