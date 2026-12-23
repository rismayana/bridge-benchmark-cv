"""
robustness_compound.py
======================
Uji gangguan GABUNGAN pada test DACL10k (791 gambar), untuk semua run
(4 model x 3 seed), tanpa pelatihan ulang. Melengkapi robustness_levels.py,
yang menguji gangguan satu per satu.

Gabungan (urutan mengikuti rantai akuisisi: gerak -> pencahayaan -> sensor -> kompresi):
  motion+jpeg       : video drone yang bergerak lalu dikompresi
  dark+noise        : bawah dek jembatan, cahaya kurang sehingga noise sensor naik
  motion+dark+jpeg  : video drone di bawah dek
Tingkat 1, 2, 3: setiap komponen memakai tingkat yang sama dari LEVELS di
robustness_levels.py (mis. tingkat 2 = motion blur 9 px + JPEG kualitas 30).
Pola acak tiap komponen sama dengan uji gangguan tunggal, jadi hasil gabungan
bisa dibandingkan langsung dengan komponennya.

Ambang default (0.5 PyTorch / conf 0.25 YOLO). Catatan: YOLO11 dilatih tanpa
augmentasi noise, jadi dark+noise untuk YOLO11 ditandai.

Hasil:
  outputs/robustness_compound/partial/<kondisi>.npz   (format sama dengan robustness_levels)
  outputs/robustness_compound/tables/                 (dengan --stats)

Usage (Colab, dari folder project):
    python eval/robustness_compound.py --limit 16      # uji cepat
    python eval/robustness_compound.py                 # penuh
    python eval/robustness_compound.py --example       # gambar contoh
    python eval/robustness_compound.py --stats         # tabel + grafik (CPU cukup)
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.robustness_levels import LEVELS, MODELS, SEEDS, corrupt, run_conditions  # noqa: E402

COMPOUNDS = {
    "motion+jpeg": ["motion_blur", "jpeg"],
    "dark+noise": ["low_light", "gaussian_noise"],
    "motion+dark+jpeg": ["motion_blur", "low_light", "jpeg"],
}
COMPOUND_LEVELS = [1, 2, 3]


def conditions():
    """[(nama_kondisi, [(gangguan, tingkat), ...])], termasuk 'clean'."""
    return [("clean", [("clean", 0)])] + [
        (f"{name}_{s}", [(c, s) for c in parts])
        for name, parts in COMPOUNDS.items() for s in COMPOUND_LEVELS]


def apply_steps(img, steps):
    key = img
    for c, s in steps:
        img = corrupt(img, c, s, key_img=key)
    return img


# ───────────────────────── contoh gambar ─────────────────────────

def example_figure(data_root, out_path, index=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from datasets.dacl10k_loader import Dacl10kDataset
    ds = Dacl10kDataset(data_root, "test", transform=lambda image, mask: {"image": image,
                                                                         "mask": mask})
    img = ds[index]["image"]
    fig, ax = plt.subplots(len(COMPOUNDS), 4, figsize=(11, 2.9 * len(COMPOUNDS)))
    for r, (name, parts) in enumerate(COMPOUNDS.items()):
        for k, s in enumerate([0] + COMPOUND_LEVELS):
            ax[r, k].imshow(img if s == 0 else apply_steps(img, [(c, s) for c in parts]))
            ax[r, k].set_xticks([]); ax[r, k].set_yticks([])
            if r == 0:
                ax[r, k].set_title("bersih" if s == 0 else f"tingkat {s}")
        ax[r, 0].set_ylabel(name)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"Contoh tersimpan: {out_path}")


# ───────────────────────── statistik ─────────────────────────

def stats(folder, levels_folder, n_boot, seed):
    import pandas as pd
    from eval.robustness_stats import LABEL, MODELS as ORDER, arch_seed, holm, load, miou_of

    data, runs, ids = load(folder)
    n_img = len(ids)
    models = [m for m in ORDER if any(arch_seed(r)[0] == m for r in runs)]
    seeds = {m: [r for r in runs if arch_seed(r)[0] == m] for m in models}
    ridx = {r: i for i, r in enumerate(runs)}
    conds = ["clean"] + [c for c, _ in conditions()[1:] if c in data]

    rng = np.random.default_rng(seed)
    W = rng.multinomial(n_img, np.full(n_img, 1.0 / n_img), size=n_boot).astype(np.float32)
    point, boot = {}, {}
    for cond in conds:
        d = data[cond]
        point[cond] = {r: float(miou_of(d["tp"][ridx[r]].sum(0), d["fp"][ridx[r]].sum(0),
                                        d["fn"][ridx[r]].sum(0))) for r in runs}
        boot[cond] = {r: miou_of(W @ d["tp"][ridx[r]], W @ d["fp"][ridx[r]],
                                 W @ d["fn"][ridx[r]]) for r in runs}

    # mIoU gangguan tunggal (komponen) dari robustness_levels, untuk pembanding
    single = None
    f = levels_folder / "tables" / "robust_levels_summary.csv"
    if f.exists():
        single = pd.read_csv(f)

    def single_miou(corr, lvl, m):
        if single is None:
            return np.nan
        s = single[(single.corruption == corr) & (single.level == lvl) &
                   (single.model == LABEL[m])]
        return float(s.miou.iloc[0]) if len(s) else np.nan

    rows, pairs = [], []
    for cond in conds:
        name, lvl = ("clean", 0) if cond == "clean" else (cond.rsplit("_", 1)[0],
                                                           int(cond.rsplit("_", 1)[1]))
        d = data[cond]
        mb = {m: np.mean([boot[cond][r] for r in seeds[m]], 0) for m in models}
        for m in models:
            ps = [point[cond][r] for r in seeds[m]]
            cl = [point["clean"][r] for r in seeds[m]]
            fa = [d["flagged"][ridx[r]].sum() / max(d["unlabeled"][ridx[r]].sum(), 1)
                  for r in seeds[m]]
            comp = ([single_miou(c, lvl, m) for c in COMPOUNDS[name]]
                    if name in COMPOUNDS else [])
            worst = np.nanmin(comp) if comp and not np.all(np.isnan(comp)) else np.nan
            lo, hi = np.nanpercentile(mb[m], [2.5, 97.5])
            rows.append({"gabungan": name, "level": lvl, "model": LABEL[m],
                         "miou": np.mean(ps), "ci_lo": lo, "ci_hi": hi,
                         "seed_sd": np.std(ps, ddof=1) if len(ps) > 1 else np.nan,
                         "retensi": np.mean(np.array(ps) / np.array(cl)),
                         "false_alarm": np.mean(fa),
                         "miou_komponen_terburuk": worst,
                         "turun_tambahan": worst - np.mean(ps) if comp else np.nan,
                         "catatan": "tanpa augmentasi noise" if (m == "yolov11" and
                                                                  "noise" in name) else ""})
        prow = []
        for a, b in combinations(models, 2):
            diff = mb[a] - mb[b]
            sd = [point[cond][ra] - point[cond][rb] for ra, rb in zip(seeds[a], seeds[b])]
            dp = float(np.mean(sd))
            p = min(1.0, 2 * min(np.mean(diff <= 0), np.mean(diff >= 0)))
            lo, hi = np.nanpercentile(diff, [2.5, 97.5])
            prow.append({"gabungan": name, "level": lvl, "model_a": LABEL[a],
                         "model_b": LABEL[b], "selisih": dp, "ci_lo": lo, "ci_hi": hi,
                         "p": p, "arah_konsisten": bool(np.all(np.sign(sd) == np.sign(dp))),
                         "selisih_per_seed": " / ".join(f"{x:+.3f}" for x in sd)})
        for r_, ph in zip(prow, holm([r_["p"] for r_ in prow])):
            r_["p_holm"] = ph
            r_["signifikan"] = ph < 0.05
            r_["klaim_kuat"] = r_["signifikan"] and r_["arah_konsisten"]
        pairs += prow

    out = folder / "tables"
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "compound_summary.csv", index=False, float_format="%.4f")
    pw = pd.DataFrame(pairs)
    pw.to_csv(out / "compound_pairwise.csv", index=False, float_format="%.4f")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(COMPOUNDS), figsize=(14, 4.2), sharey=True)
    for ax, name in zip(axes, COMPOUNDS):
        for m in models:
            s = summary[(summary.model == LABEL[m]) &
                        ((summary.gabungan == name) | (summary.level == 0))].sort_values("level")
            ax.plot(s.level, s.miou, marker="o", label=LABEL[m])
            ax.fill_between(s.level, s.ci_lo, s.ci_hi, alpha=0.15)
        ax.set_title(name, fontsize=10)
        ax.set_xticks([0] + COMPOUND_LEVELS)
        ax.set_xlabel("tingkat (0 = bersih)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mIoU (rata-rata 3 seed)")
    axes[0].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "compound_curves.png", dpi=150)
    plt.close(fig)

    print(f"Gambar: {n_img} | run: {len(runs)} | kondisi: {len(conds)} | bootstrap: {n_boot}")
    print("\nCek mIoU bersih per run (harus sama dengan uji multi-tingkat):")
    print("  " + "  ".join(f"{r}={point['clean'][r]:.4f}" for r in runs))
    piv = summary[summary.level > 0].pivot_table(index=["gabungan", "level"], columns="model",
                                                 values="miou")
    print("\nmIoU gangguan gabungan (rata-rata 3 seed):")
    print(piv[[LABEL[m] for m in models]].round(3).to_string())
    if single is not None:
        piv2 = summary[summary.level > 0].pivot_table(index=["gabungan", "level"],
                                                      columns="model", values="turun_tambahan")
        print("\nPenurunan tambahan dibanding komponen terburuk (mIoU komponen - mIoU gabungan):")
        print(piv2[[LABEL[m] for m in models]].round(3).to_string())
    kk = pw[pw.klaim_kuat & (pw.level > 0)]
    print("\nPerbedaan yang boleh diklaim (klaim_kuat):")
    for _, r in kk.iterrows():
        a, b = (r.model_a, r.model_b) if r.selisih > 0 else (r.model_b, r.model_a)
        print(f"  {r.gabungan:<17} tingkat {r.level}: {a} > {b} "
              f"(selisih {abs(r.selisih):.3f}, p_holm {r.p_holm:.4f})")
    print(f"\nTabel dan grafik: {out}/")


# ───────────────────────── main ─────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--data-root", default="data/dacl10k")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="uji cepat: N gambar")
    ap.add_argument("--example", action="store_true", help="hanya buat gambar contoh")
    ap.add_argument("--stats", action="store_true", help="hanya hitung tabel dan grafik")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()

    out = Path(args.outputs) / ("robustness_compound_quicktest" if args.limit
                                else "robustness_compound")
    if args.stats:
        stats(out, Path(args.outputs) / "robustness_levels", args.boot, 42)
        return
    if args.example:
        from datasets.build_yolo_dataset import ensure_cache
        from datasets.dacl10k_loader import ALL_CLASSES
        ensure_cache(args.data_root, ALL_CLASSES)
        example_figure(args.data_root, out / "contoh_gabungan.png")
        return
    run_conditions(args, out, conditions(),
                   {"compounds": COMPOUNDS, "compound_levels": COMPOUND_LEVELS,
                    "levels": LEVELS})


if __name__ == "__main__":
    main()
