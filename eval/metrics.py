"""
metrics.py
==========
Metrik segmentasi multi-label, dipakai SEMUA model (PyTorch & YOLO)
untuk validasi, test, dan robustness.

Semua piksel ikut dihitung, termasuk yang tidak berlabel.
"""

import torch

THRESHOLD = 0.5   # ambang probabilitas, sama untuk semua model PyTorch


class MultilabelMetric:
    """
    update(preds, targets): keduanya (B, C, H, W) biner (bool / 0-1).

    compute() -> dict:
        iou, f1, precision, recall : tensor (C,)
        miou, mf1                  : float (rata-rata kelas)
        false_alarm                : proporsi piksel tanpa label apa pun
                                     yang diprediksi sebagai suatu kelas
    """

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        n = self.num_classes
        self.tp = torch.zeros(n, dtype=torch.long)
        self.fp = torch.zeros(n, dtype=torch.long)
        self.fn = torch.zeros(n, dtype=torch.long)
        self.clean = 0          # piksel tanpa label
        self.clean_flagged = 0  # ... yang tetap diprediksi positif

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        if preds.shape != targets.shape:
            raise ValueError(f"Shape beda: {tuple(preds.shape)} vs {tuple(targets.shape)}")
        p, t = preds.bool(), targets.bool()
        dims = (0, 2, 3)
        self.tp += (p & t).sum(dims).cpu()
        self.fp += (p & ~t).sum(dims).cpu()
        self.fn += (~p & t).sum(dims).cpu()
        clean = ~t.any(1)
        self.clean         += clean.sum().item()
        self.clean_flagged += (p.any(1) & clean).sum().item()

    def compute(self) -> dict:
        tp, fp, fn = self.tp.double(), self.fp.double(), self.fn.double()
        iou = (tp / (tp + fp + fn).clamp(min=1)).float()
        f1  = (2 * tp / (2 * tp + fp + fn).clamp(min=1)).float()
        return {
            "iou"         : iou,
            "f1"          : f1,
            "precision"   : (tp / (tp + fp).clamp(min=1)).float(),
            "recall"      : (tp / (tp + fn).clamp(min=1)).float(),
            "miou"        : iou.mean().item(),
            "mf1"         : f1.mean().item(),
            "false_alarm" : self.clean_flagged / max(self.clean, 1),
        }
