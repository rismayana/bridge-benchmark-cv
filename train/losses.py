"""
losses.py
=========
Loss multi-label untuk dacl10k: BCE + Dice (sigmoid per kelas).

Satu piksel boleh punya beberapa kelas sekaligus (mis. rust + spalling +
exposed rebars), dan piksel tanpa label adalah contoh negatif untuk semua
kelas, bukan diabaikan. Dipakai semua model PyTorch untuk fair benchmark.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Dice per kelas atas seluruh batch. Hanya kelas yang muncul di batch
    yang dirata-rata; kelas yang tidak muncul sudah ditangani BCE."""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = logits.sigmoid()
        dims  = (0, 2, 3)
        inter = (probs * targets).sum(dims)
        card  = probs.sum(dims) + targets.sum(dims)
        dice  = 1.0 - (2.0 * inter + self.smooth) / (card + self.smooth)
        present = (targets.sum(dims) > 0).float()
        return (dice * present).sum() / present.sum().clamp(min=1)


class FocalLoss(nn.Module):
    """Focal loss biner per kelas (opsional, pengganti BCE)."""

    def __init__(self, gamma: float = 2.0,
                 pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pos_weight", pos_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="none")
        p  = logits.sigmoid()
        pt = p * targets + (1 - p) * (1 - targets)
        return ((1 - pt) ** self.gamma * bce).mean()


class SegmentationLoss(nn.Module):
    """
    loss = alpha * BCE + (1 - alpha) * Dice

    Args:
        alpha       : bobot BCE (default 0.5)
        pos_weight  : tensor (C,), bobot piksel positif per kelas
        use_focal   : ganti BCE dengan focal loss
        focal_gamma : gamma focal loss
    """

    def __init__(
        self,
        alpha       : float = 0.5,
        pos_weight  : Optional[torch.Tensor] = None,
        use_focal   : bool = False,
        focal_gamma : float = 2.0,
    ):
        super().__init__()
        self.alpha = alpha
        pw = pos_weight.view(-1, 1, 1) if pos_weight is not None else None
        self.bce_loss  = (FocalLoss(focal_gamma, pw) if use_focal
                          else nn.BCEWithLogitsLoss(pos_weight=pw))
        self.dice_loss = DiceLoss()

    def forward(
        self,
        logits : torch.Tensor,   # (B, C, H, W)
        targets: torch.Tensor,   # (B, C, H, W) bernilai 0/1
    ) -> dict:
        # float32 penuh: jumlah piksel per kelas melampaui batas float16 (AMP)
        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits, targets = logits.float(), targets.float()
            bce   = self.bce_loss(logits, targets)
            dice  = self.dice_loss(logits, targets)
            total = self.alpha * bce + (1 - self.alpha) * dice
        return {
            "loss"      : total,
            "loss_bce"  : bce.detach(),
            "loss_dice" : dice.detach(),
        }
