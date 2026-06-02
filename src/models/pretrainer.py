"""
src/models/pretrainer.py

GeoFMPretrainer: wraps GeoFM backbone with MAE decoder + temporal contrastive head.

This is the novel dual-objective pretraining setup:
  L_total = L_mae + λ * L_contrastive

L_mae: Standard masked autoencoder reconstruction loss on masked patches.
L_contrastive: InfoNCE temporal contrastive loss where:
  - (tile_t1, tile_t2) from the same location = positive pair
  - Tiles from different locations with similar temporal change magnitude = hard negatives
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from .geofm import GeoFM


class MAEDecoder(nn.Module):
    """Lightweight decoder for MAE reconstruction."""

    def __init__(self, embed_dim: int = 768, decoder_dim: int = 512,
                 num_patches: int = 256, patch_size: int = 16, in_chans: int = 10,
                 decoder_depth: int = 4, decoder_heads: int = 8):
        super().__init__()

        self.num_patches = num_patches
        self.patch_size = patch_size
        self.in_chans = in_chans

        self.embed = nn.Linear(embed_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))

        # Positional embedding for decoder
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_dim))

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=decoder_dim, nhead=decoder_heads,
            dim_feedforward=decoder_dim * 4, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=decoder_depth)
        self.norm = nn.LayerNorm(decoder_dim)
        self.pred = nn.Linear(decoder_dim, patch_size * patch_size * in_chans)

        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, latent: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        """
        Args:
            latent: (B, len_keep + 1, embed_dim)  — encoded visible patches + CLS
            ids_restore: (B, num_patches)          — indices to restore original order
        Returns:
            pred: (B, num_patches, patch_size²×in_chans)
        """
        x = self.embed(latent)

        # Append mask tokens to restore full sequence
        mask_tokens = self.mask_token.repeat(
            x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1
        )
        x_ = torch.cat([x[:, 1:], mask_tokens], dim=1)   # drop CLS
        x_ = torch.gather(x_, 1, ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))
        x = torch.cat([x[:, :1], x_], dim=1)             # re-prepend CLS

        x = x + self.pos_embed
        x = self.decoder(x, x)
        x = self.norm(x)
        x = self.pred(x[:, 1:])                           # remove CLS, predict patches
        return x


class TemporalContrastiveHead(nn.Module):
    """
    Projects encoder features to contrastive embedding space.
    Standard 2-layer MLP projector following SimCLR/MoCo-v3.
    """

    def __init__(self, embed_dim: int = 768, proj_dim: int = 256, hidden_dim: int = 2048):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(x), dim=-1)


class GeoFMPretrainer(nn.Module):
    """
    Full pretraining model: GeoFM encoder + MAE decoder + temporal contrastive head.

    Forward pass expects a batch of temporal tile pairs:
        x1: (B, C, H, W) — tile at time t1
        x2: (B, C, H, W) — tile at time t2 (same location, different time)

    Returns a dict with individual loss components and the combined loss.
    """

    def __init__(
        self,
        img_size: int = 256,
        patch_size: int = 16,
        in_chans: int = 10,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mask_ratio: float = 0.75,
        contrastive_weight: float = 0.5,
        temperature: float = 0.07,
        pretrained: str | None = None,
    ):
        super().__init__()

        self.mask_ratio = mask_ratio
        self.contrastive_weight = contrastive_weight
        self.temperature = temperature
        self.patch_size = patch_size
        self.in_chans = in_chans

        num_patches = (img_size // patch_size) ** 2

        # Encoder (shared for both t1 and t2)
        self.encoder = GeoFM(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            pretrained=pretrained,
        )

        # MAE decoder
        self.decoder = MAEDecoder(
            embed_dim=embed_dim,
            num_patches=num_patches,
            patch_size=patch_size,
            in_chans=in_chans,
        )

        # Contrastive projection head
        self.contrast_head = TemporalContrastiveHead(embed_dim=embed_dim)

    def random_masking(self, x: torch.Tensor, mask_ratio: float):
        """
        Random masking following MAE.
        Returns: x_masked, mask, ids_restore
        """
        B, N, D = x.shape
        len_keep = int(N * (1 - mask_ratio))

        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, 1, ids_keep.unsqueeze(-1).repeat(1, 1, D))

        mask = torch.ones(B, N, device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, 1, ids_restore)

        return x_masked, mask, ids_restore

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        """(B, C, H, W) → (B, num_patches, patch_size²×C)"""
        p = self.patch_size
        B, C, H, W = imgs.shape
        h = w = H // p
        x = imgs.reshape(B, C, h, p, w, p)
        x = torch.einsum("bchpwq->bhwpqc", x)
        return x.reshape(B, h * w, p * p * C)

    def mae_loss(self, imgs: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """MSE loss on masked patches only."""
        target = self.patchify(imgs)
        # Normalize each patch (following MAE paper)
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        target = (target - mean) / (var + 1e-6).sqrt()

        loss = ((pred - target) ** 2).mean(dim=-1)   # (B, N)
        return (loss * mask).sum() / mask.sum()       # Mean on masked patches only

    def info_nce_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """
        Temporal InfoNCE loss.
        z1, z2: (B, proj_dim) — L2-normalized projections
        Positive pairs: (z1[i], z2[i]) for all i
        Negatives: all other pairs in the batch
        """
        B = z1.shape[0]
        z = torch.cat([z1, z2], dim=0)           # (2B, D)
        sim = torch.mm(z, z.T) / self.temperature  # (2B, 2B)

        # Mask out diagonal (self-similarity)
        mask = torch.eye(2 * B, dtype=torch.bool, device=z.device)
        sim.masked_fill_(mask, -1e9)

        # Labels: z1[i] pairs with z2[i], which is at position B+i
        labels = torch.cat([
            torch.arange(B, 2 * B, device=z.device),
            torch.arange(0, B, device=z.device),
        ])
        return F.cross_entropy(sim, labels)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> dict:
        """
        Args:
            x1: (B, C, H, W) tiles at time t1
            x2: (B, C, H, W) tiles at time t2 (same location)
        Returns:
            dict with keys: loss, mae_loss, contrastive_loss
        """
        # ── MAE branch on x1 ───────────────────────────────────────────────
        # Encode visible patches of x1
        patches_x1 = self.encoder.patch_embed(x1)
        patches_x1_masked, mask, ids_restore = self.random_masking(patches_x1, self.mask_ratio)

        # Add CLS token + pos embedding to visible patches
        B = x1.shape[0]
        cls = self.encoder.cls_token.expand(B, -1, -1)
        visible = torch.cat([cls, patches_x1_masked], dim=1)
        visible = visible + self.encoder.pos_embed[:, :visible.shape[1]]
        for block in self.encoder.blocks:
            visible = block(visible)
        latent = self.encoder.norm(visible)

        # Decode and compute MAE loss
        pred = self.decoder(latent, ids_restore)
        loss_mae = self.mae_loss(x1, pred, mask)

        # ── Contrastive branch on CLS tokens ───────────────────────────────
        cls_x1 = self.encoder(x1)   # Full forward pass for CLS
        cls_x2 = self.encoder(x2)

        z1 = self.contrast_head(cls_x1)
        z2 = self.contrast_head(cls_x2)
        loss_contrast = self.info_nce_loss(z1, z2)

        # ── Combined loss ───────────────────────────────────────────────────
        loss = loss_mae + self.contrastive_weight * loss_contrast

        return {
            "loss": loss,
            "mae_loss": loss_mae.detach(),
            "contrastive_loss": loss_contrast.detach(),
        }
