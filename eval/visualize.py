"""visualize.py — pewarnaan mask multi-label."""

import numpy as np


def multilabel_to_rgb(mask, palette, background=(50, 50, 50)) -> np.ndarray:
    """mask (C,H,W) biner -> RGB (H,W,3). Kelas dengan area terkecil digambar
    terakhir supaya retak/tulangan tidak tertutup kelas yang luas. Hanya untuk
    tampilan; metrik dihitung dari mask multi-label lengkap."""
    mask = np.asarray(mask).astype(bool)
    rgb  = np.empty((*mask.shape[1:], 3), dtype=np.uint8)
    rgb[:] = background
    area = mask.reshape(mask.shape[0], -1).sum(1)
    for c in np.argsort(-area, kind="stable"):
        if area[c]:
            rgb[mask[c]] = palette[c]
    return rgb
