"""
tests/test_models.py

Smoke tests verifying tensor shapes and forward passes for all model components.
Run: pytest tests/ -v
"""

import pytest
import torch
from src.models import GeoFM, GeoFMPretrainer, GeoFMPovertyPredictor
from src.models.geofm import MultiSpectralPatchEmbed


BATCH = 2
CHANS = 10
IMG   = 256
PATCH = 16
N_PATCHES = (IMG // PATCH) ** 2  # 256


class TestMultiSpectralPatchEmbed:
    def test_output_shape(self):
        embed = MultiSpectralPatchEmbed(img_size=IMG, patch_size=PATCH, in_chans=CHANS, embed_dim=768)
        x = torch.randn(BATCH, CHANS, IMG, IMG)
        out = embed(x)
        assert out.shape == (BATCH, N_PATCHES, 768), f"Expected ({BATCH}, {N_PATCHES}, 768), got {out.shape}"

    def test_rgb_init(self):
        rgb_weight = torch.randn(768, 3, PATCH, PATCH)
        embed = MultiSpectralPatchEmbed(in_chans=CHANS, embed_dim=768, rgb_weight=rgb_weight)
        assert embed.proj.weight.shape == (768, CHANS, PATCH, PATCH)

    def test_wrong_channels_raises(self):
        embed = MultiSpectralPatchEmbed(in_chans=CHANS, embed_dim=768)
        x = torch.randn(BATCH, 3, IMG, IMG)  # Wrong: 3 channels
        with pytest.raises(AssertionError):
            embed(x)


class TestGeoFM:
    @pytest.fixture
    def model(self):
        return GeoFM(img_size=IMG, patch_size=PATCH, in_chans=CHANS, embed_dim=768,
                     depth=2, num_heads=8)  # Small depth for fast tests

    def test_cls_output_shape(self, model):
        x = torch.randn(BATCH, CHANS, IMG, IMG)
        out = model(x)
        assert out.shape == (BATCH, 768), f"Expected ({BATCH}, 768), got {out.shape}"

    def test_forward_features_shape(self, model):
        x = torch.randn(BATCH, CHANS, IMG, IMG)
        out = model.forward_features(x)
        assert out.shape == (BATCH, N_PATCHES + 1, 768)

    def test_feature_dim_property(self, model):
        assert model.feature_dim == 768


class TestGeoFMPretrainer:
    @pytest.fixture
    def model(self):
        return GeoFMPretrainer(
            img_size=IMG, patch_size=PATCH, in_chans=CHANS,
            embed_dim=192, depth=2, num_heads=3,  # Tiny for fast tests
            mask_ratio=0.75, contrastive_weight=0.5,
        )

    def test_forward_returns_loss_dict(self, model):
        x1 = torch.randn(BATCH, CHANS, IMG, IMG)
        x2 = torch.randn(BATCH, CHANS, IMG, IMG)
        out = model(x1, x2)
        assert "loss" in out
        assert "mae_loss" in out
        assert "contrastive_loss" in out

    def test_loss_is_scalar(self, model):
        x1 = torch.randn(BATCH, CHANS, IMG, IMG)
        x2 = torch.randn(BATCH, CHANS, IMG, IMG)
        out = model(x1, x2)
        assert out["loss"].ndim == 0

    def test_loss_is_finite(self, model):
        x1 = torch.randn(BATCH, CHANS, IMG, IMG)
        x2 = torch.randn(BATCH, CHANS, IMG, IMG)
        out = model(x1, x2)
        assert torch.isfinite(out["loss"])

    def test_backward(self, model):
        x1 = torch.randn(BATCH, CHANS, IMG, IMG)
        x2 = torch.randn(BATCH, CHANS, IMG, IMG)
        out = model(x1, x2)
        out["loss"].backward()
        # Check gradients flow to patch embedding
        grad = model.encoder.patch_embed.proj.weight.grad
        assert grad is not None
        assert torch.any(grad != 0)

    def test_patchify_shape(self, model):
        x = torch.randn(BATCH, CHANS, IMG, IMG)
        patches = model.patchify(x)
        assert patches.shape == (BATCH, N_PATCHES, PATCH * PATCH * CHANS)

    def test_mae_loss_finite(self, model):
        pred = torch.randn(BATCH, N_PATCHES, PATCH * PATCH * CHANS)
        mask = torch.ones(BATCH, N_PATCHES)
        imgs = torch.randn(BATCH, CHANS, IMG, IMG)
        loss = model.mae_loss(imgs, pred, mask)
        assert torch.isfinite(loss)


class TestGeoFMPovertyPredictor:
    @pytest.fixture
    def encoder(self):
        return GeoFM(img_size=IMG, patch_size=PATCH, in_chans=CHANS,
                     embed_dim=192, depth=2, num_heads=3)

    def test_linear_head(self, encoder):
        model = GeoFMPovertyPredictor(encoder=encoder, head_type="linear")
        x = torch.randn(BATCH, CHANS, IMG, IMG)
        out = model(x)
        assert out.shape == (BATCH,), f"Expected ({BATCH},), got {out.shape}"

    def test_mlp_head(self, encoder):
        model = GeoFMPovertyPredictor(encoder=encoder, head_type="mlp")
        x = torch.randn(BATCH, CHANS, IMG, IMG)
        out = model(x)
        assert out.shape == (BATCH,)

    def test_freeze_encoder(self, encoder):
        model = GeoFMPovertyPredictor(encoder=encoder, freeze_backbone=True)
        for p in model.encoder.parameters():
            assert not p.requires_grad

    def test_unfreeze_encoder(self, encoder):
        model = GeoFMPovertyPredictor(encoder=encoder, freeze_backbone=True)
        model.unfreeze_encoder()
        for p in model.encoder.parameters():
            assert p.requires_grad
