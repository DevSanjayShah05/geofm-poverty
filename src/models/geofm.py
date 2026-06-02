"""
src/models/geofm.py

GeoFM backbone: Vision Transformer with multi-spectral (10-channel) patch embedding.
Extends timm's ViT-B/16 to accept Sentinel-2 + VIIRS input.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import timm
from timm.models.vision_transformer import VisionTransformer


class MultiSpectralPatchEmbed(nn.Module):
    """
    Patch embedding for multi-spectral satellite imagery.

    Replaces the standard 3-channel RGB patch embedding with a
    learned projection from `in_chans` spectral bands to `embed_dim`.

    Initialization strategy: if `rgb_weight` is provided (e.g. from an
    ImageNet or SatMAE checkpoint), we initialize the in_chans > 3 channels
    by averaging the RGB weights across the extra channels (mean-channel
    duplication). This is the standard transfer strategy for multi-spectral ViTs.
    """

    def __init__(
        self,
        img_size: int = 256,
        patch_size: int = 16,
        in_chans: int = 10,
        embed_dim: int = 768,
        rgb_weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.num_patches = (img_size // patch_size) ** 2

        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

        if rgb_weight is not None:
            self._init_from_rgb(rgb_weight)
        else:
            self._init_random()

    def _init_random(self):
        nn.init.kaiming_normal_(self.proj.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.proj.bias)

    def _init_from_rgb(self, rgb_weight: torch.Tensor):
        """Initialize 10-channel projection from 3-channel RGB weights."""
        assert rgb_weight.shape[1] == 3, "rgb_weight must be (embed_dim, 3, pH, pW)"
        # Mean-channel duplication: average RGB across new channels
        with torch.no_grad():
            new_weight = rgb_weight.mean(dim=1, keepdim=True).repeat(1, self.in_chans, 1, 1)
            # Add small noise to break symmetry between extra channels
            new_weight += 0.02 * torch.randn_like(new_weight)
            self.proj.weight.copy_(new_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) where C = in_chans (10 for Sentinel-2 + VIIRS)
        Returns:
            patches: (B, num_patches, embed_dim)
        """
        B, C, H, W = x.shape
        assert C == self.in_chans, f"Expected {self.in_chans} channels, got {C}"
        x = self.proj(x)          # (B, embed_dim, H/P, W/P)
        x = x.flatten(2)          # (B, embed_dim, num_patches)
        x = x.transpose(1, 2)     # (B, num_patches, embed_dim)
        return x


class GeoFM(nn.Module):
    """
    GeoFM: Geospatial Foundation Model backbone.

    A ViT-B/16 extended for multi-spectral satellite input. Designed for two
    downstream tasks:
      1. Pre-training (MAE + temporal contrastive) — see GeoFMPretrainer
      2. Fine-tuning for poverty prediction — see GeoFMPovertyHead

    Args:
        img_size: Input tile size in pixels (256 for Sentinel-2 tiles)
        patch_size: Patch size (16 → 16×16 patches → 256 tokens per tile)
        in_chans: Number of input spectral bands (10 for S2 + VIIRS)
        embed_dim: Transformer embedding dimension
        depth: Number of transformer blocks
        num_heads: Number of attention heads
        pretrained: Load pretrained weights ("satmae" | "dinov2" | None)
    """

    def __init__(
        self,
        img_size: int = 256,
        patch_size: int = 16,
        in_chans: int = 10,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        pretrained: Optional[str] = None,
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_patches = (img_size // patch_size) ** 2

        # Build ViT at exactly the requested embed_dim so blocks always match.
        base_vit: VisionTransformer = timm.create_model(
            "vit_base_patch16_224",
            pretrained=False,
            img_size=img_size,
            num_classes=0,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
        )

        # Extract RGB patch embedding weights for mean-channel init
        rgb_weight = base_vit.patch_embed.proj.weight.data.clone() if pretrained else None

        # Swap patch embedding with multi-spectral version
        self.patch_embed = MultiSpectralPatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            rgb_weight=rgb_weight,
        )

        # Reuse all other ViT components (correctly sized for embed_dim/depth)
        self.cls_token = base_vit.cls_token
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.pos_drop = base_vit.pos_drop
        self.blocks = base_vit.blocks
        self.norm = base_vit.norm

        self._init_pos_embed()

        if pretrained == "satmae":
            self._load_satmae_weights()

    def _init_pos_embed(self):
        """Sinusoidal 2D positional embedding initialization."""
        pos_embed = self._get_2d_sincos_pos_embed(
            self.embed_dim, int(self.num_patches ** 0.5)
        )
        self.pos_embed.data.copy_(
            torch.from_numpy(pos_embed).float().unsqueeze(0)
        )

    @staticmethod
    def _get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> "np.ndarray":
        import numpy as np

        grid_h = np.arange(grid_size, dtype=np.float32)
        grid_w = np.arange(grid_size, dtype=np.float32)
        grid = np.meshgrid(grid_w, grid_h)
        grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])

        emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
        emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
        pos_embed = np.concatenate([emb_h, emb_w], axis=1)  # (HW, embed_dim)

        cls_token_embed = np.zeros([1, embed_dim])
        return np.concatenate([cls_token_embed, pos_embed], axis=0)

    def _load_satmae_weights(self):
        """Load SatMAE pretrained weights, skipping patch_embed (different channels)."""
        try:
            import huggingface_hub
            weights_path = huggingface_hub.hf_hub_download(
                "torchgeo/satmae", "satmae_pretrain_vit_base.pth"
            )
            state_dict = torch.load(weights_path, map_location="cpu")
            state_dict = state_dict.get("model", state_dict)
            # Skip patch_embed weights (channel mismatch)
            state_dict = {
                k: v for k, v in state_dict.items()
                if not k.startswith("patch_embed")
            }
            missing, unexpected = self.load_state_dict(state_dict, strict=False)
            print(f"Loaded SatMAE weights. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
        except Exception as e:
            print(f"Warning: Could not load SatMAE weights: {e}. Using random init.")

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract patch-level features.

        Returns:
            features: (B, num_patches + 1, embed_dim)  [includes CLS token]
        """
        B = x.shape[0]
        x = self.patch_embed(x)                          # (B, N, D)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)            # (B, N+1, D)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for block in self.blocks:
            x = block(x)

        return self.norm(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns CLS token embedding. Shape: (B, embed_dim)."""
        return self.forward_features(x)[:, 0]

    @property
    def feature_dim(self) -> int:
        return self.embed_dim


def _get_1d_sincos_pos_embed_from_grid(embed_dim: int, pos) -> "np.ndarray":
    import numpy as np
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000 ** omega)
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    return np.concatenate([emb_sin, emb_cos], axis=1)
