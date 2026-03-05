"""
preprocess.py — Antigravity Face Verification
Phase 1: GPU-accelerated face detection, alignment, and quality filtering.

Features:
  - MTCNN face detection + alignment → 112×112 crops
  - Quality filters: blur (Laplacian variance), brightness bounds
  - Resumable: skips already-processed identities via checkpoint.json
  - Outlier removal: drops identities with too few valid faces

Usage:
    python preprocess.py                  # full run
    python preprocess.py --dry-run        # test on first 5 identities
    python preprocess.py --reset          # wipe checkpoint, start fresh
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image
from tqdm import tqdm

import config as cfg


# ── Quality Filters ────────────────────────────────────────────────────────────

def laplacian_variance(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_quality_ok(img: np.ndarray) -> tuple[bool, str]:
    blur = laplacian_variance(img)
    if blur < cfg.BLUR_THRESHOLD:
        return False, f"blur={blur:.1f}"
    brightness = float(img.mean())
    if brightness < cfg.BRIGHTNESS_MIN:
        return False, f"dark={brightness:.1f}"
    if brightness > cfg.BRIGHTNESS_MAX:
        return False, f"bright={brightness:.1f}"
    return True, ""


# ── Checkpoint ─────────────────────────────────────────────────────────────────

def load_checkpoint() -> set[str]:
    if cfg.PREPROCESS_CKPT.exists():
        data = json.loads(cfg.PREPROCESS_CKPT.read_text())
        return set(data.get("done", []))
    return set()


def save_checkpoint(done: set[str]) -> None:
    cfg.PREPROCESS_CKPT.parent.mkdir(parents=True, exist_ok=True)
    cfg.PREPROCESS_CKPT.write_text(json.dumps({"done": sorted(done)}, indent=2))


# ── Core Processing ────────────────────────────────────────────────────────────

def process_identity(
    identity_dir: Path,
    out_dir: Path,
    mtcnn: MTCNN,
) -> dict[str, int]:
    img_paths = sorted(
        p for p in identity_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if not img_paths:
        return {"total": 0, "detected": 0, "passed": 0, "failed": 0}

    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"total": len(img_paths), "detected": 0, "passed": 0, "failed": 0}

    for i in range(0, len(img_paths), cfg.PREPROCESS_BATCH):
        batch_paths = img_paths[i: i + cfg.PREPROCESS_BATCH]

        # Load PIL images, skip corrupted files
        pil_imgs, valid_paths = [], []
        for p in batch_paths:
            try:
                pil_imgs.append(Image.open(p).convert("RGB"))
                valid_paths.append(p)
            except Exception:
                stats["failed"] += 1

        if not pil_imgs:
            continue

        # MTCNN detection — returns list[Tensor | None]
        try:
            faces = mtcnn(pil_imgs)
        except Exception as e:
            stats["failed"] += len(pil_imgs)
            tqdm.write(f"  [WARN] MTCNN error in {identity_dir.name}: {e}")
            continue

        # MTCNN returns a Tensor (not list) when batch size=1 and face found
        # Normalise to list always
        if isinstance(faces, torch.Tensor):
            faces = [faces]

        for face_tensor, src_path in zip(faces, valid_paths):
            if face_tensor is None:
                stats["failed"] += 1
                continue

            stats["detected"] += 1

            # CHW float32 [-1,1] → HWC uint8 [0,255]
            arr = face_tensor.permute(1, 2, 0).cpu().numpy()
            arr = ((arr + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)

            ok, reason = is_quality_ok(arr)
            if not ok:
                stats["failed"] += 1
                continue

            out_path = out_dir / (src_path.stem + ".png")
            Image.fromarray(arr).save(out_path)
            stats["passed"] += 1

    return stats


# ── Outlier Removal ────────────────────────────────────────────────────────────

def remove_sparse_identities(processed_root: Path) -> list[str]:
    removed = []
    for id_dir in processed_root.iterdir():
        if not id_dir.is_dir():
            continue
        n = sum(1 for f in id_dir.iterdir() if f.suffix == ".png")
        if n < cfg.MIN_IMAGES_PER_ID:
            shutil.rmtree(id_dir)
            removed.append(id_dir.name)
            tqdm.write(f"  [INFO] Removed sparse identity {id_dir.name} ({n} imgs)")
    return removed


# ── Main ───────────────────────────────────────────────────────────────────────

def main(dry_run: bool = False, reset: bool = False) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tqdm.write(f"[preprocess] Device: {device.upper()}")

    if reset and cfg.PREPROCESS_CKPT.exists():
        cfg.PREPROCESS_CKPT.unlink()
        tqdm.write("[preprocess] Checkpoint reset.")

    mtcnn = MTCNN(
        image_size=cfg.IMG_SIZE,
        min_face_size=20,
        thresholds=[0.6, 0.7, 0.9],
        keep_all=False,
        post_process=True,   # output in [-1, 1], we convert back to uint8
        device=device,
    )

    # Numerical sort: 1, 2, 3, ... 10, 11, ... 1020
    identity_dirs = sorted(
        (d for d in cfg.RAW_DIR.iterdir() if d.is_dir()),
        key=lambda p: int(p.name) if p.name.isdigit() else p.name
    )

    if dry_run:
        identity_dirs = identity_dirs[:5]
        tqdm.write("[preprocess] Dry-run: processing first 5 identities only.")

    done = load_checkpoint()
    remaining = [d for d in identity_dirs if d.name not in done]

    tqdm.write(
        f"[preprocess] {len(identity_dirs)} total identities | "
        f"{len(done)} done | {len(remaining)} remaining"
    )

    total = {"total": 0, "detected": 0, "passed": 0, "failed": 0}

    with tqdm(remaining, desc="Preprocessing", unit="id", ncols=90) as pbar:
        for id_dir in pbar:
            out_dir = cfg.PROCESSED_DIR / id_dir.name
            stats = process_identity(id_dir, out_dir, mtcnn)

            for k in total:
                total[k] += stats[k]

            done.add(id_dir.name)
            save_checkpoint(done)

            pbar.set_postfix(
                passed=total["passed"],
                failed=total["failed"],
                det=total["detected"],
            )

    # Outlier removal (skip in dry-run to keep results visible)
    if not dry_run:
        removed = remove_sparse_identities(cfg.PROCESSED_DIR)
        tqdm.write(f"[preprocess] Removed {len(removed)} sparse identities.")

    tqdm.write(
        f"\n{'─'*50}\n"
        f"  Total images  : {total['total']}\n"
        f"  Faces detected: {total['detected']}\n"
        f"  Quality passed: {total['passed']}\n"
        f"  Rejected/failed: {total['failed']}\n"
        f"  Output dir    : {cfg.PROCESSED_DIR}\n"
        f"{'─'*50}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1: MTCNN face preprocessing")
    parser.add_argument("--dry-run", action="store_true", help="Process only first 5 identities")
    parser.add_argument("--reset", action="store_true", help="Wipe checkpoint and restart")
    args = parser.parse_args()
    main(dry_run=args.dry_run, reset=args.reset)
