"""
yolo_semantic.py
================
Ubah prediksi instance YOLO-seg menjadi mask multi-label (B,C,H,W), supaya
dievaluasi dengan eval/metrics.py yang sama dengan model PyTorch.

- Batch dari dacl10k_loader dinormalisasi ImageNet; YOLO butuh RGB 0-1,
  jadi dinormalisasi balik dulu.
- Mask kelas c = gabungan semua instance kelas c. Instance dari kelas
  berbeda boleh tumpang tindih.
"""

import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def denormalize_batch(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std  = torch.tensor(IMAGENET_STD,  device=images.device).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0, 1)


def merge_instances(masks, classes, num_classes) -> torch.Tensor:
    """masks (N,H,W), classes (N,) -> (C,H,W) bool."""
    out = torch.zeros((num_classes, *masks.shape[-2:]), dtype=torch.bool,
                      device=masks.device)
    for m, c in zip(masks, classes.long().tolist()):
        out[c] |= m > 0.5
    return out


@torch.no_grad()
def predict_multilabel(yolo, images, num_classes, conf=0.25) -> torch.Tensor:
    """yolo: ultralytics.YOLO; images: batch ternormalisasi ImageNet (B,3,H,W).
    Return (B,C,H,W) bool."""
    size = tuple(images.shape[-2:])
    results = yolo.predict(denormalize_batch(images), imgsz=list(size),
                           conf=conf, retina_masks=True, verbose=False,
                           device=images.device)
    out = torch.zeros((len(images), num_classes, *size), dtype=torch.bool,
                      device=images.device)
    for i, r in enumerate(results):
        if r.masks is not None:
            out[i] = merge_instances(r.masks.data, r.boxes.cls, num_classes)
    return out
