"""
leakage_effect.py
=================
Dampak foto bertetangga train-test pada skor DACL10k internal.

Memakai hasil `check_overlap.py --mode dacl` (daftar foto test yang punya
tetangga di train) dan jumlah piksel per gambar dari uji eksternal
(`outputs/external/counts_<run>_dacl10k.csv.gz`). Tidak butuh GPU.

Untuk tiap model (rata-rata seed): mIoU 19 kelas pada
  - semua foto test,
  - foto test tanpa tetangga di train ("bersih"),
  - foto test dengan tetangga,
lalu selisih (dengan tetangga - bersih) dengan selang bootstrap, dan apakah
urutan model tetap sama pada subset bersih.

    python eval/leakage_effect.py [--setting default] [--seeds 42 123 456]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from external_stats import CRACK_ALL, MODELS, load_counts


def miou(c):
    """c (seed, gambar, kelas, 4) -> mIoU per seed, kelas tanpa piksel diabaikan."""
    s = c.sum(1).astype(float)
    tp, fp, fn = s[..., 0], s[..., 1] + s[..., 2], s[..., 3]
    den = tp + fp + fn
    present = (tp + fn) > 0
    iou = np.where(den > 0, tp / np.maximum(den, 1), np.nan)
    iou[~present] = np.nan
    return np.nanmean(iou, axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", default="outputs/overlap_dacl/kueri_matches.csv")
    ap.add_argument("--folder", default="outputs/external")
    ap.add_argument("--setting", default="default", choices=["default", "tuned"],
                    help="default = ambang 0,5/0,25 seperti tabel DACL10k utama")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    ap.add_argument("--min-inliers", type=int, default=10)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    m = pd.read_csv(a.matches)
    m = m[m.query_split == "test"]
    neigh = set(m.loc[m.best_inliers >= a.min_inliers, "query"])
    cube, classes = load_counts(Path(a.folder), "dacl10k", a.setting, a.seeds)
    # 19 kelas resmi saja: kelas bantu "crack (gabungan)" hanya untuk pencocokan S2DS
    keep = [i for i, k in enumerate(classes) if k != CRACK_ALL]

    rng = np.random.default_rng(0)
    rows = []
    for model in MODELS:
        if model not in cube:
            continue
        seeds, c = cube[model]
        c = c[:, :, keep]
        ids = sorted(pd.read_csv(Path(a.folder) / f"counts_{model}_dacl10k.csv.gz",
                                 usecols=["image_id", "setting"])
                     .query("setting == @a.setting").image_id.unique())
        has = np.array([Path(i).stem in neigh for i in ids])
        allm, clean, near = miou(c).mean(), miou(c[:, ~has]).mean(), miou(c[:, has]).mean()
        bi, bn = np.where(~has)[0], np.where(has)[0]
        diffs = []
        for _ in range(a.boot):
            ri, rn = rng.choice(bi, len(bi)), rng.choice(bn, len(bn))
            diffs.append(miou(c[:, rn]).mean() - miou(c[:, ri]).mean())
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({"model": model, "seeds": " ".join(map(str, seeds)),
                     "n_test": len(ids), "n_bertetangga": int(has.sum()),
                     "miou_semua": allm, "miou_bersih": clean, "miou_bertetangga": near,
                     "selisih_bertetangga_minus_bersih": near - clean,
                     "selisih_lo": lo, "selisih_hi": hi,
                     "turun_jika_hanya_bersih": allm - clean})
    R = pd.DataFrame(rows)
    R["rank_semua"] = R.miou_semua.rank(ascending=False).astype(int)
    R["rank_bersih"] = R.miou_bersih.rank(ascending=False).astype(int)
    out = Path(a.matches).parent / f"dampak_miou_{a.setting}.csv"
    R.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(R.round(4).to_string(index=False))
    print(f"\nFoto test bertetangga: {len(neigh)} dari {R.n_test.iloc[0]} "
          f"(ambang {a.min_inliers} inlier)")
    print("Urutan model sama pada subset bersih:",
          bool((R.rank_semua == R.rank_bersih).all()))
    print(f"Tersimpan: {out}")


if __name__ == "__main__":
    main()
