"""src/training/utils.py — Training helpers."""

from __future__ import annotations
import math
import torch
from pathlib import Path
from torch.optim.lr_scheduler import LambdaLR


def build_cosine_schedule(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr: float = 1e-6,
) -> LambdaLR:
    """Linear warmup + cosine annealing schedule."""
    base_lr = optimizer.param_groups[0]["lr"]

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return max(min_lr / base_lr, cosine)

    return LambdaLR(optimizer, lr_lambda)


class AverageMeter:
    """Tracks running average of a scalar metric."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.sum += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(1, self.count)


def save_checkpoint(model, optimizer, scheduler, epoch: int, path: str | Path):
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
    }, path)
    print(f"  Saved checkpoint → {path}")


def load_checkpoint(model, optimizer, scheduler, path: str | Path) -> int:
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    print(f"  Loaded checkpoint ← {path} (epoch {ckpt['epoch']})")
    return ckpt["epoch"]
