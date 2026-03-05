"""
inference.py — Antigravity Face Verification
Utility for model inference, embedding extraction, and face similarity computation.
"""

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from pathlib import Path
import os

import config as cfg
from model import EmbeddingNet

class FaceInference:
    def __init__(self, checkpoint_path: str | Path, device: str = None):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        print(f"[inference] Loading model to {self.device}...")
        self.model = EmbeddingNet(pretrained=False).to(self.device)
        
        print(os.path.exists(checkpoint_path))

        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        # Handle dictionary checkpoint (from train.py) or raw state_dict
        state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        self.model.load_state_dict(state_dict)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def get_embedding(self, image_path: str | Path | Image.Image) -> torch.Tensor:
        """
        Process an image and return its unit-norm embedding.
        """
        if isinstance(image_path, (str, Path)):
            img = Image.open(image_path).convert("RGB")
        else:
            img = image_path
            
        img_tensor = self.transform(img).to(self.device)
        embedding = self.model.embed(img_tensor)
        return embedding

    def compare(self, img1_path: str | Path, img2_path: str | Path):
        """
        Compare two images and return the Euclidean distance and similarity score.
        """
        emb1 = self.get_embedding(img1_path)
        emb2 = self.get_embedding(img2_path)
        
        # Euclidean distance
        dist = torch.cdist(emb1, emb2).item()
        
        # Cosine similarity (same as dot product for unit vectors)
        sim = F.cosine_similarity(emb1, emb2).item()
        
        is_same = dist < cfg.EVAL_THRESHOLD
        
        return {
            "distance": dist,
            "similarity": sim,
            "is_same": is_same,
            "threshold": cfg.EVAL_THRESHOLD
        }

if __name__ == "__main__":
    # Quick test
    import sys
    ckpt = Path(__file__).parent / "checkpoints_resnet18_triplet" / "best.pt"
    if not Path(ckpt).exists():
        print(f"Error: {ckpt} not found.")
        sys.exit(1)
        
    engine = FaceInference(ckpt)
    
    # # Try demo images if they exist
    # anchor = Path("./demo/anchor.png")
    # pos = Path("./demo/positive.png")
    # neg = Path("./demo/negative.png")
    
    anchor = Path(r"D:\Coding\face-verification\demo\viet-thesinhvien.png")
    pos = Path(r"D:\Coding\face-verification\demo\viet-260305.png")

    print(pos.exists())
    print(anchor.exists())

    if anchor.exists() and pos.exists():
        res = engine.compare(anchor, pos)
        print(res)
        print(f"Anchor vs Positive: Dist={res['distance']:.4f}, Match={res['is_same']}")
        
