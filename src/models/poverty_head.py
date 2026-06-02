"""
src/models/poverty_head.py

GeoFMPovertyHead: Fine-tuning wrapper for poverty prediction.
Attaches a regression head to the frozen/unfrozen GeoFM encoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from .geofm import GeoFM


class PovertyHead(nn.Module):
    """
    Regression head for poverty prediction.
    Input: CLS token embedding (embed_dim,)
    Output: scalar poverty score (0–100 poverty headcount %)
    """

    def __init__(self, embed_dim: int = 768, head_type: str = "mlp"):
        super().__init__()
        if head_type == "linear":
            self.head = nn.Linear(embed_dim, 1)
        elif head_type == "mlp":
            self.head = nn.Sequential(
                nn.Linear(embed_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
        else:
            raise ValueError(f"Unknown head type: {head_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x).squeeze(-1)


class GeoFMPovertyPredictor(nn.Module):
    """
    Full fine-tuning model: GeoFM encoder + poverty regression head.

    Usage:
        model = GeoFMPovertyPredictor.from_pretrained("checkpoints/pretrain/geofm_epoch200.pt")
        pred = model(tiles)  # (B,) poverty scores
    """

    def __init__(
        self,
        encoder: GeoFM,
        head_type: str = "mlp",
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.head = PovertyHead(embed_dim=encoder.embed_dim, head_type=head_type)

        if freeze_backbone:
            self.freeze_encoder()

    def freeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = False
        print("Encoder frozen.")

    def unfreeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = True
        print("Encoder unfrozen.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 10, 256, 256) satellite tiles
        Returns:
            (B,) poverty score predictions
        """
        features = self.encoder(x)   # CLS token: (B, embed_dim)
        return self.head(features)

    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str,
        head_type: str = "mlp",
        freeze_backbone: bool = False,
        **encoder_kwargs,
    ) -> "GeoFMPovertyPredictor":
        """Load from a GeoFMPretrainer checkpoint."""
        encoder = GeoFM(**encoder_kwargs)
        ckpt = torch.load(checkpoint_path, map_location="cpu")

        # Handle checkpoints saved from GeoFMPretrainer
        state_dict = ckpt.get("model", ckpt)
        encoder_state = {
            k.replace("encoder.", ""): v
            for k, v in state_dict.items()
            if k.startswith("encoder.")
        }
        missing, _ = encoder.load_state_dict(encoder_state, strict=False)
        if missing:
            print(f"Missing keys when loading encoder: {missing[:5]}...")

        return cls(encoder=encoder, head_type=head_type, freeze_backbone=freeze_backbone)
