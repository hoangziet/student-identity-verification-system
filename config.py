"""
config.py — Antigravity Face Verification
Single source-of-truth for all hyperparameters, paths, and constants.
"""
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).parent
RAW_DIR      = ROOT / "VN-celeb"
PROCESSED_DIR= ROOT / "data" / "processed"
CHECKPOINT_DIR = ROOT / "checkpoints"
PREPROCESS_CKPT = ROOT / "data" / "preprocess_checkpoint.json"

# ── Preprocessing ────────────────────────────────────────────────────────────
IMG_SIZE          = 112          # face crop size (px)
MIN_FACE_PROB     = 0.90         # MTCNN confidence threshold
BLUR_THRESHOLD    = 80.0         # Laplacian variance; below → blurry
BRIGHTNESS_MIN    = 30.0         # mean pixel value lower bound
BRIGHTNESS_MAX    = 230.0        # mean pixel value upper bound
MIN_IMAGES_PER_ID = 5            # drop identities with fewer valid faces
PREPROCESS_BATCH  = 32          # images per MTCNN batch (GPU memory trade-off)

# ── Dataset / Splits ─────────────────────────────────────────────────────────
SEED       = 42
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
# TEST_FRAC  = 1 - TRAIN_FRAC - VAL_FRAC  (implicit 0.15)

# ── Model ────────────────────────────────────────────────────────────────────
BACKBONE   = "resnet50"  # Options: "resnet18", "resnet34", "resnet50", etc.
EMBED_DIM  = 512         # embedding dimensionality

# ── Training ─────────────────────────────────────────────────────────────────
BATCH_SIZE     = 128
NUM_WORKERS    = 4
EPOCHS         = 500
LR             = 1e-3
WEIGHT_DECAY   = 1e-4
MARGIN         = 0.5    # TripletMarginLoss margin
LR_T_MAX       = 50     # CosineAnnealingLR cycle length

# ── Evaluation ────────────────────────────────────────────────────────────────
EVAL_THRESHOLD = 0.9    # default Euclidean distance threshold for verification
N_EVAL_PAIRS   = 10_000 # number of random pairs to evaluate
