"""
scripts/pretrain.py

GeoFM-Poverty pretraining entry point.
Supports single-GPU and multi-GPU (torchrun) training.

Usage:
    # Debug run (CPU, 10 steps)
    python scripts/pretrain.py --debug

    # Single GPU
    python scripts/pretrain.py

    # Multi-GPU (4 GPUs)
    torchrun --nproc_per_node=4 scripts/pretrain.py

    # Override config value
    python scripts/pretrain.py training.batch_size=64 loss.contrastive_weight=1.0
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
import wandb

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import GeoFMPretrainer
from src.data.dataset import SentinelPovertyDataset, TileAugmentation
from src.training.scheduler import build_cosine_schedule
from src.training.utils import save_checkpoint, load_checkpoint, AverageMeter
from omegaconf import OmegaConf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pretrain.yaml")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    if args.debug:
        cfg.experiment.debug = True

    # ── Distributed setup ───────────────────────────────────────────────────
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_main = local_rank == 0

    if world_size > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(cfg.experiment.seed + local_rank)

    # ── wandb ───────────────────────────────────────────────────────────────
    if is_main and not cfg.experiment.debug:
        wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.experiment.name,
            config=OmegaConf.to_container(cfg, resolve=True),
            tags=cfg.wandb.tags,
        )

    # ── Data ────────────────────────────────────────────────────────────────
    with open(cfg.data.countries_train) as f:
        countries = [l.strip() for l in f if l.strip()]

    augmentation = TileAugmentation(flip_prob=0.5, rotate_prob=0.5)
    dataset = SentinelPovertyDataset(
        data_root=cfg.data.root,
        countries=countries,
        pretrain=True,
        temporal_gap_months=tuple(cfg.data.temporal_gap_months),
        hard_neg_threshold=cfg.data.hard_negative_change_threshold,
        transform=augmentation,
        seed=cfg.experiment.seed,
    )

    sampler = DistributedSampler(dataset, shuffle=True) if world_size > 1 else None
    loader = DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=cfg.data.num_workers if not cfg.experiment.debug else 0,
        pin_memory=True,
        drop_last=True,
    )

    # ── Model ────────────────────────────────────────────────────────────────
    model = GeoFMPretrainer(
        img_size=cfg.data.tile_size,
        in_chans=cfg.data.num_channels,
        mask_ratio=cfg.model.mask_ratio,
        contrastive_weight=cfg.loss.contrastive_weight,
        temperature=cfg.loss.temperature,
        pretrained=cfg.model.pretrained_weights,
    ).to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])

    raw_model = model.module if world_size > 1 else model

    # ── Optimizer & scheduler ────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.optimizer.lr,
        weight_decay=cfg.optimizer.weight_decay,
        betas=tuple(cfg.optimizer.betas),
    )

    total_steps = cfg.training.epochs * len(loader)
    warmup_steps = cfg.optimizer.warmup_epochs * len(loader)
    scheduler = build_cosine_schedule(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr=cfg.optimizer.min_lr,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.training.mixed_precision != "no"))
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "no": torch.float32}[
        cfg.training.mixed_precision
    ]

    output_dir = Path(cfg.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Training loop ────────────────────────────────────────────────────────
    if is_main:
        print(f"\nStarting pretraining: {cfg.experiment.name}")
        print(f"  Dataset: {len(dataset):,} tiles | Batch: {cfg.training.batch_size} | Epochs: {cfg.training.epochs}")
        print(f"  Model: {sum(p.numel() for p in model.parameters()):,} params\n")

    for epoch in range(cfg.training.epochs):
        if sampler:
            sampler.set_epoch(epoch)

        meters = {k: AverageMeter() for k in ["loss", "mae_loss", "contrastive_loss"]}
        t0 = time.time()

        for step, (x1, x2, _meta) in enumerate(loader):
            if cfg.experiment.debug and step >= 10:
                break

            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                losses = model(x1, x2)

            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.gradient_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            for k, v in losses.items():
                meters[k].update(v.item(), x1.size(0))

        if is_main:
            elapsed = time.time() - t0
            log = {f"train/{k}": m.avg for k, m in meters.items()}
            log["train/epoch"] = epoch
            log["train/lr"] = scheduler.get_last_lr()[0]
            log["train/epoch_time_s"] = elapsed

            print(
                f"Epoch {epoch:03d} | loss={meters['loss'].avg:.4f} "
                f"mae={meters['mae_loss'].avg:.4f} "
                f"contrast={meters['contrastive_loss'].avg:.4f} "
                f"| {elapsed:.0f}s"
            )

            if not cfg.experiment.debug:
                wandb.log(log, step=epoch)

            if (epoch + 1) % cfg.training.checkpoint_every == 0:
                save_checkpoint(
                    raw_model, optimizer, scheduler, epoch,
                    path=output_dir / f"geofm_epoch{epoch+1:04d}.pt"
                )

    if is_main:
        save_checkpoint(
            raw_model, optimizer, scheduler, cfg.training.epochs - 1,
            path=output_dir / "geofm_final.pt"
        )
        print("\nPretraining complete!")
        if not cfg.experiment.debug:
            wandb.finish()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
