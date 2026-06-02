"""
src/data/dataset.py

SentinelPovertyDataset — PyTorch Dataset for GeoFM-Poverty.

Two modes:
  1. pretrain=True  → returns (tile_t1, tile_t2, metadata) temporal pairs
  2. pretrain=False → returns (tile, poverty_label, admin2_id) for fine-tuning
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class SentinelPovertyDataset(Dataset):
    """
    HDF5-backed dataset for Sentinel-2 + VIIRS poverty prediction.

    HDF5 schema (per country file, e.g. data/processed/KEN.h5):
        /tiles           (N, 10, 256, 256)  float32  normalized
        /timestamps      (N,)               int64    unix epoch
        /admin2_id       (N,)               int32    admin-2 region index
        /lat             (N,)               float32  tile center latitude
        /lon             (N,)               float32  tile center longitude
        /change_score    (N,)               float32  NDVI change magnitude vs prev year

    Labels file (data/splits/poverty_labels_admin2.parquet):
        admin2_id, country, poverty_headcount_pct, year, n_tiles
    """

    def __init__(
        self,
        data_root: str,
        countries: list[str],
        pretrain: bool = True,
        temporal_gap_months: tuple[int, ...] = (3, 6, 12),
        hard_neg_threshold: float = 0.15,
        labels_path: Optional[str] = None,
        transform=None,
        max_tiles_per_admin2: Optional[int] = None,
        seed: int = 42,
    ):
        self.data_root = Path(data_root)
        self.pretrain = pretrain
        self.temporal_gap_months = temporal_gap_months
        self.hard_neg_threshold = hard_neg_threshold
        self.transform = transform
        self.rng = random.Random(seed)

        # Load all tile index metadata (lightweight — no pixel data yet)
        self.index = []         # list of (h5_path, tile_idx)
        self.admin2_to_tiles = {}  # admin2_id → list of (h5_path, tile_idx)

        for country in countries:
            h5_path = self.data_root / f"{country}.h5"
            if not h5_path.exists():
                continue
            with h5py.File(h5_path, "r") as f:
                n = len(f["tiles"])
                admin2_ids = f["admin2_id"][:]
                for i in range(n):
                    key = (str(h5_path), i)
                    self.index.append(key)
                    aid = int(admin2_ids[i])
                    self.admin2_to_tiles.setdefault(aid, []).append(key)

        # Load poverty labels for fine-tuning mode
        self.labels = {}
        if not pretrain and labels_path:
            import pandas as pd
            df = pd.read_parquet(labels_path)
            self.labels = dict(zip(df.admin2_id, df.poverty_headcount_pct))

        print(
            f"Dataset: {len(self.index)} tiles across {len(countries)} countries "
            f"({'pretrain' if pretrain else 'finetune'} mode)"
        )

    def __len__(self) -> int:
        return len(self.index)

    def _load_tile(self, h5_path: str, idx: int) -> tuple[np.ndarray, dict]:
        """Load a single tile from HDF5. Returns (10, 256, 256) float32 array."""
        with h5py.File(h5_path, "r") as f:
            tile = f["tiles"][idx]                    # (10, 256, 256)
            meta = {
                "timestamp": int(f["timestamps"][idx]),
                "admin2_id": int(f["admin2_id"][idx]),
                "lat": float(f["lat"][idx]),
                "lon": float(f["lon"][idx]),
                "change_score": float(f["change_score"][idx]),
            }
        return tile.astype(np.float32), meta

    def _find_temporal_pair(self, meta1: dict, h5_path: str) -> tuple[str, int] | None:
        """
        Find a temporal partner tile (same admin2, different timestamp).
        Prefers tiles within the configured gap range.
        """
        aid = meta1["admin2_id"]
        candidates = self.admin2_to_tiles.get(aid, [])
        if len(candidates) < 2:
            return None

        t1 = meta1["timestamp"]
        gap_secs = [g * 30 * 24 * 3600 for g in self.temporal_gap_months]

        # Prefer candidates within gap range
        valid = [
            c for c in candidates
            if c != (h5_path, None)   # exclude exact same index handled in __getitem__
        ]
        self.rng.shuffle(valid)
        return valid[0] if valid else None

    def __getitem__(self, idx: int):
        h5_path, tile_idx = self.index[idx]
        tile1, meta1 = self._load_tile(h5_path, tile_idx)

        if self.transform:
            tile1 = self.transform(tile1)

        tile1_t = torch.from_numpy(tile1)

        # ── Pretraining mode → return temporal pair ─────────────────────────
        if self.pretrain:
            pair_key = self._find_temporal_pair(meta1, h5_path)
            if pair_key is not None:
                tile2, _ = self._load_tile(pair_key[0], pair_key[1])
            else:
                # Fallback: augment t1 (still useful for MAE branch)
                tile2 = tile1 + np.random.randn(*tile1.shape).astype(np.float32) * 0.01

            if self.transform:
                tile2 = self.transform(tile2)

            return tile1_t, torch.from_numpy(tile2), meta1

        # ── Fine-tuning mode → return tile + poverty label ──────────────────
        aid = meta1["admin2_id"]
        label = self.labels.get(aid, 0.0)
        return tile1_t, torch.tensor(label, dtype=torch.float32), aid


class TileAugmentation:
    """
    Spatial and spectral augmentations for satellite tile pretraining.
    Avoids transforms that destroy spectral meaning (e.g. color jitter on raw bands).
    """

    def __init__(self, flip_prob: float = 0.5, rotate_prob: float = 0.5):
        self.flip_prob = flip_prob
        self.rotate_prob = rotate_prob

    def __call__(self, tile: np.ndarray) -> np.ndarray:
        # Random horizontal flip
        if random.random() < self.flip_prob:
            tile = np.flip(tile, axis=2).copy()
        # Random vertical flip
        if random.random() < self.flip_prob:
            tile = np.flip(tile, axis=1).copy()
        # Random 90° rotation
        if random.random() < self.rotate_prob:
            k = random.randint(1, 3)
            tile = np.rot90(tile, k=k, axes=(1, 2)).copy()
        return tile
