"""
train.py — Antigravity Face Verification
Phase 4: Training loop with online semi-hard triplet mining.

Usage:
    python train.py                         # full training
    python train.py --epochs 2 --max-ids 20 # smoke test
    python train.py --resume                # resume from best checkpoint
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

import config as cfg
from dataset import build_dataloader, mine_semi_hard_triplets, split_identities, FaceDataset, BalancedBatchSampler, get_transform
from model import EmbeddingNet
from torch.utils.data import DataLoader


def build_limited_dataloader(split: str, max_ids: int | None, P: int, K: int) -> DataLoader:
    """For smoke tests: limit number of identities used."""
    train_ids, val_ids, test_ids = split_identities()
    id_map = {"train": train_ids, "val": val_ids, "test": test_ids}
    ids = id_map[split]
    if max_ids:
        ids = ids[:max_ids]
    augment = split == "train"
    dataset = FaceDataset(
        root=cfg.PROCESSED_DIR,
        identity_ids=ids,
        transform=get_transform(augment=augment),
    )
    sampler = BalancedBatchSampler(dataset, P=P, K=K)
    return DataLoader(dataset, batch_sampler=sampler, num_workers=cfg.NUM_WORKERS, pin_memory=True)


# ── Loss ───────────────────────────────────────────────────────────────────────

class TripletLoss(nn.Module):
    """Triplet Margin Loss with online semi-hard mining."""

    def __init__(self, margin: float = cfg.MARGIN) -> None:
        super().__init__()
        self.margin = margin
        self.loss_fn = nn.TripletMarginLoss(margin=margin, p=2, reduction="mean")

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        a, p, n = mine_semi_hard_triplets(embeddings, labels, self.margin)
        if a.size(0) == 0:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)
        return self.loss_fn(a, p, n)


# ── Training & Validation Loops ────────────────────────────────────────────────

def run_epoch(
    model: EmbeddingNet,
    loader: DataLoader,
    criterion: TripletLoss,
    optimizer: AdamW | None,
    device: torch.device,
    desc: str,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    n_batches = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    pbar = tqdm(loader, desc=desc, leave=False, file=sys.stdout)

    with ctx:
        for imgs, labels in pbar:
            imgs   = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            embeddings = model(imgs)
            loss = criterion(embeddings, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            total_loss += loss.item()
            n_batches  += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate_validation_set(
    model: EmbeddingNet,
    val_ids: list[str],
    device: torch.device,
    margin: float = cfg.MARGIN,
    n_pairs: int = 1000,
) -> dict[str, float]:
    """Compute verification accuracy, precision, recall, f1-score on a fixed set of pairs."""
    model.eval()
    
    # ── 1. Extract Embeddings (Simple sequential loader) ──
    ds = FaceDataset(cfg.PROCESSED_DIR, val_ids, transform=get_transform(augment=False))
    loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, num_workers=cfg.NUM_WORKERS, pin_memory=True)
    
    all_embs, all_labels = [], []
    for imgs, labels in tqdm(loader, desc="EVAL", leave=False, file=sys.stdout):
        imgs = imgs.to(device, non_blocking=True)
        embs = model(imgs).cpu().numpy()
        all_embs.append(embs)
        all_labels.append(labels.numpy())
    
    embeddings = np.concatenate(all_embs)
    labels = np.concatenate(all_labels)

    # ── 2. Generate Pairs (Reproducible on validation set) ──
    # Note: We use a local seed for pair generation to keep the same set of pairs across epochs
    rng = np.random.default_rng(42)
    unique_labels = np.unique(labels)
    label_to_idxs = {lbl: np.where(labels == lbl)[0] for lbl in unique_labels}
    
    idx1, idx2, is_genuine = [], [], []
    half = n_pairs // 2

    # Genuine
    for _ in range(half):
        lbl = rng.choice(unique_labels)
        idxs = label_to_idxs[lbl]
        if len(idxs) < 2: continue
        i, j = rng.choice(idxs, size=2, replace=False)
        idx1.append(i); idx2.append(j); is_genuine.append(1)
        
    # Impostor
    for _ in range(half):
        la, lb = rng.choice(unique_labels, size=2, replace=False)
        idx1.append(rng.choice(label_to_idxs[la]))
        idx2.append(rng.choice(label_to_idxs[lb]))
        is_genuine.append(0)

    is_genuine = np.array(is_genuine)
    emb1, emb2 = embeddings[idx1], embeddings[idx2]
    dists = np.linalg.norm(emb1 - emb2, axis=1)

    # ── 3. Find Best Threshold and Compute Metrics ──
    # We sweep a few thresholds to find the best one for this epoch
    thresholds = np.linspace(0, 2.0, 100)
    best_acc = 0.0
    best_thr = 0.0
    for thr in thresholds:
        acc = ((dists < thr) == is_genuine).mean()
        if acc > best_acc:
            best_acc = acc
            best_thr = thr
            
    preds = dists < best_thr
    prec, rec, f1, _ = precision_recall_fscore_support(is_genuine, preds, average='binary', zero_division=0)

    return {
        "accuracy": float(best_acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "threshold": float(best_thr)
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main(
    epochs: int = cfg.EPOCHS,
    max_ids: int | None = None,
    resume: bool = False,
    P: int = 16,
    K: int = 8,
) -> None:
    # Ensure stdout handles UTF-8 (best effort for Windows)
    if sys.stdout.encoding != 'utf-8':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Device: {device}")

    cfg.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt = cfg.CHECKPOINT_DIR / "best_model.pt"

    # ── Dataloaders ────────────────────────────────────────────────────────────
    train_ids, val_ids, test_ids = split_identities()
    if max_ids:
        train_ids = train_ids[:max_ids]
        val_ids   = val_ids[:max_ids]

    train_loader = (
        build_limited_dataloader("train", max_ids, P, K) 
        if max_ids else build_dataloader("train", P, K)
    )
    val_loader = (
        build_limited_dataloader("val", max_ids, P, K)
        if max_ids else build_dataloader("val", P, K)
    )

    # ── Model ──────────────────────────────────────────────────────────────────
    model = EmbeddingNet(pretrained=True).to(device)

    start_epoch = 0
    best_val    = float("inf")
    history = {
        "train_loss": [], "val_loss": [], "lr": [],
        "val_accuracy": [], "val_precision": [], "val_recall": [], "val_f1": []
    }
    
    best_ckpt   = cfg.CHECKPOINT_DIR / "best.pt"
    last_ckpt   = cfg.CHECKPOINT_DIR / "last.pt"
    
    if resume:
        # Try last.pt first, then best.pt
        ckpt_path = last_ckpt if last_ckpt.exists() else (best_ckpt if best_ckpt.exists() else None)
        if ckpt_path:
            print(f"[train] Resuming from {ckpt_path}...")
            ckpt = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(ckpt["model"])
            
            # Re-initialize optimizer/scheduler before loading their state
            optimizer = AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
            
            if "optimizer" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer"])
            if "scheduler" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler"])
                
            start_epoch = ckpt.get("epoch", 0) + 1
            best_val = ckpt.get("val_loss", best_val)
            
            # Load history if exists
            hist_path = cfg.CHECKPOINT_DIR / "history.json"
            if hist_path.exists():
                with open(hist_path, 'r', encoding='utf-8') as f:
                    loaded_history = json.load(f)
                    for k, v in loaded_history.items():
                        if k in history:
                            history[k] = v
            print(f"[train] Resumed from epoch {start_epoch}, best_val={best_val:.4f}")
        else:
            print("[train] No checkpoint found. Starting from scratch.")
            optimizer = AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
            scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    else:
        optimizer = AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
        scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    criterion = TripletLoss(margin=cfg.MARGIN).to(device)

    print(f"[train] Epochs: {epochs} | Batches/epoch: {len(train_loader)}")
    print("─" * 60)

    for epoch in range(start_epoch, start_epoch + epochs):
        t0 = time.time()

        train_loss = run_epoch(
            model, train_loader, criterion, optimizer, device,
            desc=f"Ep {epoch+1:03d}/{start_epoch+epochs:03d} TRAIN",
        )
        val_loss = run_epoch(
            model, val_loader, criterion, None, device,
            desc=f"Ep {epoch+1:03d}/{start_epoch+epochs:03d} VAL  ",
        )
        # Calculate additional metrics
        metrics = evaluate_validation_set(model, val_ids, device)

        scheduler.step()
        elapsed = time.time() - t0

        # Update history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(scheduler.get_last_lr()[0])
        history["val_accuracy"].append(metrics["accuracy"])
        history["val_precision"].append(metrics["precision"])
        history["val_recall"].append(metrics["recall"])
        history["val_f1"].append(metrics["f1"])

        with open(cfg.CHECKPOINT_DIR / "history.json", 'w', encoding='utf-8') as f:
            json.dump(history, f, indent=2)

        is_best = val_loss < best_val
        marker  = " *" if is_best else ""
        print(
            f"Epoch {epoch+1:03d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"acc={metrics['accuracy']*100:.2f}% | f1={metrics['f1']:.3f} | "
            f"lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s{marker}"
        )

        # Save checkpoint dictionary
        ckpt_dict = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "val_loss": val_loss,
            "metrics": metrics
        }

        # 1. Save last.pt (always overwrite)
        torch.save(ckpt_dict, last_ckpt)

        # 2. Save per-epoch (epoch_XXX.pt)
        epoch_path = cfg.CHECKPOINT_DIR / f"epoch_{epoch+1:03d}.pt"
        torch.save(ckpt_dict, epoch_path)

        # 3. Save best.pt if improved
        if is_best:
            best_val = val_loss
            torch.save(ckpt_dict, best_ckpt)

    print("─" * 60)
    print(f"[train] Done. Best val_loss={best_val:.4f}  →  {best_ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Antigravity — Train face embedding model")
    parser.add_argument("--epochs",   type=int,  default=cfg.EPOCHS,  help="Number of epochs")
    parser.add_argument("--max-ids",  type=int,  default=None,         help="Limit identities (smoke test)")
    parser.add_argument("--resume",   action="store_true",              help="Resume from best checkpoint")
    parser.add_argument("--P",        type=int,  default=16,           help="Identities per batch")
    parser.add_argument("--K",        type=int,  default=8,            help="Images per identity per batch")
    args = parser.parse_args()
    main(epochs=args.epochs, max_ids=args.max_ids, resume=args.resume, P=args.P, K=args.K)
