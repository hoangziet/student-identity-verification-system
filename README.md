# Antigravity Face Verification Pipeline

Lightweight, modular, fully reproducible face verification system trained on the **VN-Celeb dataset** using **ResNet-18 + Triplet Loss** metric learning.

---

## Project Structure

```
face-verification/
├── VN-celeb/              # Raw dataset (identity subfolders)
├── data/
│   ├── processed/         # MTCNN-aligned 112×112 face crops (auto-created)
│   └── preprocess_checkpoint.json
├── checkpoints/
│   └── best_model.pt      # Saved after training
├── config.py              # ← All hyperparameters live here
├── preprocess.py          # Phase 1: MTCNN alignment + quality filtering
├── dataset.py             # Phase 2: Dataset, splits, triplet mining
├── model.py               # Phase 3: ResNet-18 + 512-d L2 embedding head
├── train.py               # Phase 4: Training loop
├── evaluate.py            # Phase 4: Verification accuracy evaluation
└── pyproject.toml         # Pinned dependencies (uv)
```

---

## 1. Environment Setup

```bash
# Install uv (fast Python package manager)
pip install uv

# Create virtual environment and install all dependencies
uv venv .venv
uv pip install -e .

# Activate environment
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate
```

> All library versions are pinned in `pyproject.toml` for full reproducibility.

---

## 2. Run the Pipeline

### Phase 1 — Preprocess (MTCNN face detection + alignment)

```bash
# Full run (resumable — safe to interrupt and restart)
python preprocess.py

# Quick smoke test — processes only first 5 identities
python preprocess.py --dry-run

# Reset checkpoint and re-process everything
python preprocess.py --reset
```

Output: `./data/processed/<id>/` containing 112×112 PNG face crops.

---

### Phase 2–3 — Verify dataset & model (optional sanity checks)

```bash
# Check identity-level split has no leakage
python -c "
from dataset import split_identities
tr, va, te = split_identities()
assert not set(tr) & set(va) & set(te), 'LEAKAGE!'
print(f'Train: {len(tr)} | Val: {len(va)} | Test: {len(te)}')
"

# Verify model forward pass and L2 norm
python model.py
```

---

### Phase 4 — Train

```bash
# Full training (30 epochs, all identities)
python train.py

# Smoke test (2 epochs, 20 identities)
python train.py --epochs 2 --max-ids 20

# Resume from best checkpoint
python train.py --resume

# Custom batch structure (P identities × K images)
python train.py --P 32 --K 4
```

---

### Phase 4 — Evaluate

```bash
# Standard evaluation on test split
python evaluate.py

# Evaluate on validation split
python evaluate.py --split val

# Use a fixed distance threshold
python evaluate.py --threshold 0.9

# Use more pairs for tighter estimates
python evaluate.py --n-pairs 50000
```

**Output example:**
```
──────────────────────────────────────────────────
  Split             : test
  Pairs evaluated   : 10,000
  Optimal threshold : 0.8734
  Verification Acc  : 94.21%
  TAR @ FAR=0.001   : 88.56%
  AUC               : 0.9812
──────────────────────────────────────────────────
```

---

## 3. Key Configuration

Edit `config.py` to tune any parameter:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `IMG_SIZE` | 112 | Face crop resolution |
| `BLUR_THRESHOLD` | 80.0 | Min Laplacian variance (sharpness) |
| `MIN_IMAGES_PER_ID` | 5 | Identities with fewer crops are dropped |
| `EMBED_DIM` | 512 | Embedding dimensionality |
| `MARGIN` | 0.3 | Triplet loss margin |
| `EPOCHS` | 30 | Training epochs |
| `LR` | 1e-3 | AdamW learning rate |
| `TRAIN_FRAC` | 0.70 | Identity-level train split |
| `SEED` | 42 | Global random seed |

---

## 4. Reproducibility Notes

- **All deps pinned** in `pyproject.toml` — install with `uv pip install -e .`
- **Seed fixed** (`SEED=42`) for splits and pair generation
- **Checkpointing** in preprocessing — interrupt-safe, resumes from last processed identity
- **Best model** saved to `checkpoints/best_model.pt` on every val loss improvement
- **Identity-level splits** guarantee zero data leakage between train/val/test

---

## 5. Architecture Summary

```
Input: 3 × 112 × 112
  → ResNet-18 backbone (pretrained ImageNet, fc stripped)
  → Feature vector: 512-d
  → Linear(512, 512) → BatchNorm1d → ReLU
  → Linear(512, 512)
  → L2 Normalize
Output: 512-d unit-norm embedding
```

Loss: `TripletMarginLoss(margin=0.3)` with **online semi-hard negative mining** inside each `P×K` balanced batch.
