"""
model.py — Antigravity Face Verification
Phase 3: ResNet-18 backbone + 512-d L2-normalised embedding head

Architecture:
    ResNet-18 (pretrained ImageNet, fc stripped)
    → AdaptiveAvgPool2d(1,1) → Flatten
    → Linear(512, 512) → BatchNorm1d(512) → ReLU
    → Linear(512, EMBED_DIM)
    → L2Normalize()
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import ResNet18_Weights

import config as cfg


# ── L2 Normalisation ───────────────────────────────────────────────────────────

class L2Normalize(nn.Module):
    """Normalises each row to unit L2 norm. Safe (eps-guarded)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, p=2, dim=1)


# ── Embedding Head ─────────────────────────────────────────────────────────────

class EmbeddingHead(nn.Sequential):
    """
    Two-layer projection head with BN and ReLU.
    Input: 512-d ResNet feature vector
    Output: EMBED_DIM-d unit-norm vector
    """

    def __init__(self, in_features: int = 512, embed_dim: int = cfg.EMBED_DIM) -> None:
        super().__init__(
            nn.Linear(in_features, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, embed_dim, bias=False),
            L2Normalize(),
        )


# ── Main Model ─────────────────────────────────────────────────────────────────

class EmbeddingNet(nn.Module):
    """
    Flexible ResNet backbone with a custom embedding head.

    Usage:
        model = EmbeddingNet(backbone_name="resnet50")
        embeddings = model(imgs)          # (B, EMBED_DIM), L2 normalised
    """

    def __init__(
        self,
        backbone_name: str = cfg.BACKBONE,
        embed_dim: int = cfg.EMBED_DIM,
        pretrained: bool = True,
        freeze_bn: bool = False,
    ) -> None:
        super().__init__()

        # Dynamically load the backbone from torchvision.models
        if not hasattr(models, backbone_name):
            raise ValueError(f"Unsupported backbone: {backbone_name}")
            
        get_model_fn = getattr(models, backbone_name)
        
        # Determine weights
        weights = None
        if pretrained:
            # Try to get the latest weights for the given model name
            weight_enum_name = "".join([s.capitalize() for s in backbone_name.split("_")]) + "_Weights"
            if hasattr(models, weight_enum_name):
                weights = getattr(models, weight_enum_name).DEFAULT

        backbone = get_model_fn(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()             # strip classification head

        self.backbone = backbone
        self.head = EmbeddingHead(in_features, embed_dim)

        if freeze_bn:
            self._freeze_bn()

    def _freeze_bn(self) -> None:
        """Freeze all BatchNorm layers in the backbone (useful for small batches)."""
        for m in self.backbone.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)     # (B, 512)
        return self.head(features)      # (B, EMBED_DIM), unit-norm

    @torch.no_grad()
    def embed(self, imgs: torch.Tensor) -> torch.Tensor:
        """
        Convenience inference method — handles single image or batch.
        Always returns unit-norm embeddings, no grad.
        """
        self.eval()
        if imgs.ndim == 3:
            imgs = imgs.unsqueeze(0)
        return self(imgs)


# ── Parameter Counts ───────────────────────────────────────────────────────────

def count_parameters(model: nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


if __name__ == "__main__":
    model = EmbeddingNet()
    counts = count_parameters(model)
    print(f"Parameters — total: {counts['total']:,}  |  trainable: {counts['trainable']:,}")

    dummy = torch.randn(4, 3, 112, 112)
    out = model(dummy)
    print(f"Output shape : {out.shape}")
    print(f"L2 norms     : {out.norm(dim=1)}")  # should all be ≈ 1.0
    assert out.shape == (4, cfg.EMBED_DIM)
    assert (out.norm(dim=1) - 1.0).abs().max() < 1e-5, "L2 norm check failed!"
    print("✓ All assertions passed.")
