"""
robustness_stats.py
===================
Olah hasil eval/robustness_levels.py menjadi tabel dan grafik.

- mIoU dihitung dari total piksel semua gambar (seperti mIoU biasa), lalu
  dirata-rata antar seed. SD antar seed dilaporkan terpisah.
- Selang 95%: bootstrap gambar (sampel gambar yang SAMA untuk semua model,
  seed, dan kondisi).
- Uji berpasangan antar model per kondisi, p-value dikoreksi Holm per kondisi
  (6 pasangan). klaim_kuat = signifikan DAN arah selisih sama di semua seed.
- Ringkasan per jenis gangguan (tingkat 1-5):
    miou_rata   : rata-rata mIoU kelima tingkat
    retensi     : rata-rata (mIoU tingkat / mIoU bersih); 1 = tidak turun sama sekali
  keduanya diuji berpasangan dengan cara yang sama.

Catatan: model PyTorch dilatih dengan augmentasi noise, YOLO11 tidak. Hasil
gaussian_noise YOLO11 vs model lain tidak adil dan ditandai di tabel.

Usage:
    python eval/robustness_stats.py
    python eval/robustness_stats.py --folder outputs/robustness_levels_quicktest --boot 200
"""

import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["segformer", "unet_effnet", "deeplabv3", "yolov11"]
LABEL = {"segformer": "SegFormer", "unet_effnet": "UNet-EffNet",
         "deeplabv3": "DeepLabV3+", "yolov11": "YOLO11"}
CORRUPTIONS = ["gaussian_blur", "motion_blur", "gaussian_noise", "low_light", "jpeg", "haze"]


def arch_seed(run):
    m = re.fullmatch(r"(.+)_s(\d+)", run)
    return (m.group(1), int(m.group(2))) if m else (run, 42)


def holm(p):
    p, out, prev = np.asarray(p, float), np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        prev = max(prev, min(1.0, (len(p) - rank) * p[i]))
        out[i] = prev
    return out


def load(folder):
    """-> data[cond] = dict(tp, fp, fn, unlabeled, flagged) per run, runs, ids."""
    files = sorted((folder / "partial").glob("*.npz"))
    if not files:
        raise SystemExit(f"Tidak ada hasil di {folder}/partial")
    data, runs, ids = {}, None, None
    for f in files:
        z = np.load(f, allow_pickle=False)
        r, i = z["runs"].tolist(), z["image_ids"].tolist()
        if runs is None:
            runs, ids = r, i
        if i != ids:
            raise SystemExit(f"{f.name}: daftar gambar berbeda")
        missing = [x for x in runs if x not in r]
        if missing:
            raise SystemExit(f"{f.name}: run {missing} belum ada; jalankan ulang "
                             f"robustness_levels.py")
        order = [r.index(x) for x in runs]
        data[f.stem] = {k: z[k][order].astype(np.float64)
                        for k in ("tp", "fp", "fn", "unlabeled", "flagged")}
    if "clean" not in data:
        raise SystemExit("Kondisi 'clean' belum ada")
    return data, runs, ids


def miou_of(tp, fp, fn):
    """(..., K) -> (...) mIoU; kelas tanpa piksel sama sekali diabaikan."""
    den = tp + fp + fn
    iou = np.divide(tp, den, out=np.full(den.shape, np.nan), where=den > 0)
    return np.nanmean(iou, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="outputs/robustness_levels")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    folder = Path(args.folder)
    out = folder / "tables"
    out.mkdir(parents=True, exist_ok=True)

    data, runs, ids = load(folder)
    n_img = len(ids)
    models = [m for m in MODELS if any(arch_seed(r)[0] == m for r in runs)]
    seeds = {m: [r for r in runs if arch_seed(r)[0] == m] for m in models}
    ridx = {r: i for i, r in enumerate(runs)}
    conds = ["clean"] + [f"{c}_{s}" for c in CORRUPTIONS for s in range(1, 6)
                         if f"{c}_{s}" in data]

    # Bobot bootstrap: berapa kali tiap gambar terambil (sama untuk semua)
    rng = np.random.default_rng(args.seed)
    W = rng.multinomial(n_img, np.full(n_img, 1.0 / n_img), size=args.boot).astype(np.float32)

    point, boot = {}, {}       # [cond][run] -> skalar / (B,)
    for cond in conds:
        d = data[cond]
        point[cond], boot[cond] = {}, {}
        for r in runs:
            i = ridx[r]
            point[cond][r] = float(miou_of(d["tp"][i].sum(0), d["fp"][i].sum(0),
                                           d["fn"][i].sum(0)))
            boot[cond][r] = miou_of(W @ d["tp"][i], W @ d["fp"][i], W @ d["fn"][i])

    def model_point(cond, m, f=lambda c, r: point[c][r]):
        return float(np.mean([f(cond, r) for r in seeds[m]]))

    # ── per kondisi ──
    rows, pair_rows = [], []
    for cond in conds:
        corr, lvl = ("clean", 0) if cond == "clean" else (cond.rsplit("_", 1)[0],
                                                           int(cond.rsplit("_", 1)[1]))
        d = data[cond]
        mb = {m: np.mean([boot[cond][r] for r in seeds[m]], 0) for m in models}
        for m in models:
            per_seed = [point[cond][r] for r in seeds[m]]
            clean = [point["clean"][r] for r in seeds[m]]
            fa = [d["flagged"][ridx[r]].sum() / max(d["unlabeled"][ridx[r]].sum(), 1)
                  for r in seeds[m]]
            lo, hi = np.nanpercentile(mb[m], [2.5, 97.5])
            rows.append({"corruption": corr, "level": lvl, "model": LABEL[m],
                         "miou": np.mean(per_seed), "ci_lo": lo, "ci_hi": hi,
                         "seed_sd": np.std(per_seed, ddof=1) if len(per_seed) > 1 else np.nan,
                         "retensi": np.mean(np.array(per_seed) / np.array(clean)),
                         "false_alarm": np.mean(fa), "n_seed": len(per_seed),
                         "catatan": "tanpa augmentasi noise" if (m == "yolov11" and
                                                                  corr == "gaussian_noise") else ""})
        prow = []
        for a, b in combinations(models, 2):
            diff = mb[a] - mb[b]
            dp = model_point(cond, a) - model_point(cond, b)
            p = min(1.0, 2 * min(np.mean(diff <= 0), np.mean(diff >= 0)))
            sd = [point[cond][ra] - point[cond][rb] for ra, rb in zip(seeds[a], seeds[b])]
            lo, hi = np.nanpercentile(diff, [2.5, 97.5])
            prow.append({"corruption": corr, "level": lvl, "model_a": LABEL[a],
                         "model_b": LABEL[b], "selisih": dp, "ci_lo": lo, "ci_hi": hi,
                         "p": p, "arah_konsisten": bool(np.all(np.sign(sd) == np.sign(dp))),
                         "selisih_per_seed": " / ".join(f"{x:+.3f}" for x in sd)})
        for r_, ph in zip(prow, holm([r_["p"] for r_ in prow])):
            r_["p_holm"] = ph
            r_["signifikan"] = ph < 0.05
            r_["klaim_kuat"] = r_["signifikan"] and r_["arah_konsisten"]
        pair_rows += prow

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "robust_levels_summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(pair_rows).to_csv(out / "robust_levels_pairwise.csv", index=False,
                                   float_format="%.4f")

    # ── ringkasan per jenis gangguan (tingkat 1-5) ──
    agg_rows, agg_pairs = [], []
    for corr in CORRUPTIONS:
        cl = [f"{corr}_{s}" for s in range(1, 6) if f"{corr}_{s}" in data]
        if not cl:
            continue
        stat_b = {"miou_rata": lambda r: np.mean([boot[c][r] for c in cl], 0),
                  "retensi": lambda r: np.mean([boot[c][r] for c in cl], 0) / boot["clean"][r]}
        stat_p = {"miou_rata": lambda r: np.mean([point[c][r] for c in cl]),
                  "retensi": lambda r: np.mean([point[c][r] for c in cl]) / point["clean"][r]}
        for stat in stat_b:
            mb = {m: np.mean([stat_b[stat](r) for r in seeds[m]], 0) for m in models}
            for m in models:
                ps = [stat_p[stat](r) for r in seeds[m]]
                lo, hi = np.nanpercentile(mb[m], [2.5, 97.5])
                agg_rows.append({"corruption": corr, "statistik": stat, "model": LABEL[m],
                                 "nilai": np.mean(ps), "ci_lo": lo, "ci_hi": hi,
                                 "seed_sd": np.std(ps, ddof=1) if len(ps) > 1 else np.nan,
                                 "n_tingkat": len(cl)})
            prow = []
            for a, b in combinations(models, 2):
                diff = mb[a] - mb[b]
                sd = [stat_p[stat](ra) - stat_p[stat](rb) for ra, rb in zip(seeds[a], seeds[b])]
                dp = float(np.mean(sd))
                p = min(1.0, 2 * min(np.mean(diff <= 0), np.mean(diff >= 0)))
                lo, hi = np.nanpercentile(diff, [2.5, 97.5])
                prow.append({"corruption": corr, "statistik": stat, "model_a": LABEL[a],
                             "model_b": LABEL[b], "selisih": dp, "ci_lo": lo, "ci_hi": hi,
                             "p": p, "arah_konsisten": bool(np.all(np.sign(sd) == np.sign(dp))),
                             "selisih_per_seed": " / ".join(f"{x:+.3f}" for x in sd)})
            for r_, ph in zip(prow, holm([r_["p"] for r_ in prow])):
                r_["p_holm"] = ph
                r_["signifikan"] = ph < 0.05
                r_["klaim_kuat"] = r_["signifikan"] and r_["arah_konsisten"]
            agg_pairs += prow
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(out / "robust_per_corruption.csv", index=False, float_format="%.4f")
    pd.DataFrame(agg_pairs).to_csv(out / "robust_per_corruption_pairwise.csv", index=False,
                                   float_format="%.4f")

    # ── grafik ──
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=True)
    for ax, corr in zip(axes.flat, CORRUPTIONS):
        for m in models:
            s = summary[(summary.model == LABEL[m]) &
                        ((summary.corruption == corr) | (summary.level == 0))].sort_values("level")
            ax.plot(s.level, s.miou, marker="o", label=LABEL[m])
            ax.fill_between(s.level, s.ci_lo, s.ci_hi, alpha=0.15)
        ax.set_title(corr + (" (YOLO11 tanpa aug. noise)" if corr == "gaussian_noise" else ""),
                     fontsize=10)
        ax.set_xticks(range(6)); ax.set_xlabel("tingkat gangguan (0 = bersih)")
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("mIoU (rata-rata 3 seed)")
    axes.flat[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "robust_levels_curves.png", dpi=150)
    plt.close(fig)

    # ── ringkasan di layar ──
    print(f"Gambar: {n_img} | run: {len(runs)} | kondisi: {len(conds)} | bootstrap: {args.boot}")
    print("\nCek: mIoU bersih per run (harus sama dengan hasil test utama):")
    print("  " + "  ".join(f"{r}={point['clean'][r]:.4f}" for r in runs))
    piv = agg[agg.statistik == "retensi"].pivot(index="corruption", columns="model",
                                                values="nilai")
    print("\nRetensi rata-rata tingkat 1-5 (mIoU terganggu / mIoU bersih):")
    print(piv[[LABEL[m] for m in models]].round(3).to_string())
    kk = pd.DataFrame(agg_pairs)
    kk = kk[(kk.statistik == "retensi") & kk.klaim_kuat]
    print("\nPerbedaan retensi yang boleh diklaim (klaim_kuat):")
    for _, r in kk.iterrows():
        a, b = (r.model_a, r.model_b) if r.selisih > 0 else (r.model_b, r.model_a)
        print(f"  {r.corruption:<15} {a} > {b}  (selisih {abs(r.selisih):.3f}, "
              f"p_holm {r.p_holm:.4f})")
    print(f"\nTabel dan grafik: {out}/")


if __name__ == "__main__":
    main()
