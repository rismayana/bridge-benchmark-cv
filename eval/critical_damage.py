"""
critical_damage.py
==================
Seberapa sering kerusakan struktural yang penting TERLEWAT, pada gambar bersih
dan saat gambar terganggu. Memakai hasil yang sudah ada (tanpa GPU):
  outputs/robustness_levels/partial/<kondisi>.npz
  outputs/robustness_compound/partial/<kondisi>.npz

Kelas kritis: crack, alligator crack, exposed rebars, spalling (retak dan
hilangnya penampang beton / tulangan terbuka).

Ukuran (dihitung per run, lalu dirata-rata antar seed):
  recall_piksel   : sum TP / sum (TP + FN) atas semua gambar
  miss_gambar     : dari pasangan (gambar, kelas kritis) yang ADA di label,
                    proporsi yang sama sekali tidak tersentuh prediksi (TP = 0)
                    --coverage c > 0: terlewat bila TP / (TP + FN) < c
                    (versi lebih ketat; hasil disimpan dengan akhiran _cov<c>)
Selang 95%: bootstrap gambar (sampel sama untuk semua model, seed, kondisi).
Uji berpasangan miss_gambar antar model per kondisi, Holm per kondisi,
klaim_kuat = signifikan DAN arah sama di ketiga seed.

Kondisi yang dibaca: bersih, gangguan tunggal tingkat --level (default 3),
dan gangguan gabungan tingkat 1-3. (Tidak semua file dibaca, supaya hemat
kuota bila Drive belum tersimpan lokal.)

Usage:
    python eval/critical_damage.py
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.robustness_stats import LABEL, MODELS, arch_seed, holm  # noqa: E402

CRITICAL = ["crack", "alligator crack", "exposed rebars", "spalling"]
SINGLE = ["gaussian_blur", "motion_blur", "gaussian_noise", "low_light", "jpeg", "haze"]
COMPOUND = ["motion+jpeg", "dark+noise", "motion+dark+jpeg"]


def read(f, runs_ref=None, ids_ref=None):
    z = np.load(f, allow_pickle=False)
    runs, ids, classes = z["runs"].tolist(), z["image_ids"].tolist(), z["classes"].tolist()
    if ids_ref is not None and ids != ids_ref:
        raise SystemExit(f"{f}: daftar gambar berbeda")
    order = [runs.index(r) for r in (runs_ref or runs)]
    k = [classes.index(c) for c in CRITICAL]
    tp = z["tp"][order][:, :, k].astype(np.float64)
    fn = z["fn"][order][:, :, k].astype(np.float64)
    return runs_ref or runs, ids, tp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--coverage", type=float, default=0.0,
                    help="0 = terlewat bila TP = 0; c > 0 = terlewat bila TP/(TP+FN) < c")
    args = ap.parse_args()
    o = Path(args.outputs)
    out = o / "critical_damage"
    out.mkdir(parents=True, exist_ok=True)

    files = [("clean", "bersih", 0, o / "robustness_levels/partial/clean.npz")]
    files += [(f"{c}_{args.level}", c, args.level,
               o / f"robustness_levels/partial/{c}_{args.level}.npz") for c in SINGLE]
    files += [(f"{c}_{lv}", c, lv, o / f"robustness_compound/partial/{c}_{lv}.npz")
              for c in COMPOUND for lv in (1, 2, 3)]

    runs, ids, data = None, None, {}
    for cond, name, lv, f in files:
        if not f.exists():
            print(f"[LEWATI] {f} belum ada")
            continue
        runs, ids, tp, fn = read(f, runs, ids)
        data[cond] = (name, lv, tp, fn)
    models = [m for m in MODELS if any(arch_seed(r)[0] == m for r in runs)]
    seeds = {m: [i for i, r in enumerate(runs) if arch_seed(r)[0] == m] for m in models}

    # (gambar, kelas) yang ada di label; sama untuk semua kondisi (label tidak berubah)
    _, _, tp0, fn0 = data["clean"]
    present = (tp0[0] + fn0[0]) > 0                       # (N, K)
    n_img = present.shape[0]
    rng = np.random.default_rng(args.seed)
    W = rng.multinomial(n_img, np.full(n_img, 1.0 / n_img), size=args.boot).astype(np.float32)

    def missed(tp, fn):
        """(R, N, K) bool: pasangan hadir yang dianggap terlewat."""
        if args.coverage > 0:
            return (tp < args.coverage * (tp + fn)) & present
        return (tp == 0) & present

    def miss_rate(tp, fn, w=None):
        """-> (R,) atau (B, R) proporsi pasangan hadir yang terlewat."""
        miss = missed(tp, fn).sum(-1).astype(np.float32)            # (R, N)
        tot = present.sum(-1).astype(np.float32)                    # (N,)
        if w is None:
            return miss.sum(-1) / tot.sum()
        return (w @ miss.T) / (w @ tot)[:, None]

    rows, pairs, per_class = [], [], []
    for cond, (name, lv, tp, fn) in data.items():
        mr, mb = miss_rate(tp, fn), miss_rate(tp, fn, W)                    # (R,), (B, R)
        rec = tp.sum((1, 2)) / np.maximum((tp + fn).sum((1, 2)), 1)  # (R,)
        for m in models:
            s = seeds[m]
            b = mb[:, s].mean(1)
            lo, hi = np.percentile(b, [2.5, 97.5])
            rows.append({"kondisi": name, "level": lv, "model": LABEL[m],
                         "miss_gambar": mr[s].mean(), "ci_lo": lo, "ci_hi": hi,
                         "miss_seed_sd": mr[s].std(ddof=1),
                         "recall_piksel": rec[s].mean()})
            for j, c in enumerate(CRITICAL):
                t, f_ = tp[s, :, j].sum(1), fn[s, :, j].sum(1)
                pm = missed(tp, fn)[s, :, j].sum(1) / present[:, j].sum()
                per_class.append({"kondisi": name, "level": lv, "model": LABEL[m],
                                  "kelas": c, "n_gambar": int(present[:, j].sum()),
                                  "miss_gambar": pm.mean(),
                                  "recall_piksel": (t / np.maximum(t + f_, 1)).mean()})
        grp = []
        for a, bm in combinations(models, 2):
            d_boot = mb[:, seeds[a]].mean(1) - mb[:, seeds[bm]].mean(1)
            d = mr[seeds[a]].mean() - mr[seeds[bm]].mean()
            ps = mr[seeds[a]] - mr[seeds[bm]]
            p = min(1.0, 2 * min((d_boot <= 0).mean(), (d_boot >= 0).mean()))
            lo, hi = np.percentile(d_boot, [2.5, 97.5])
            grp.append({"kondisi": name, "level": lv, "model_a": LABEL[a],
                        "model_b": LABEL[bm], "selisih_miss": d, "ci_lo": lo, "ci_hi": hi,
                        "p": p, "arah_konsisten": bool(np.all(np.sign(ps) == np.sign(d))),
                        "selisih_per_seed": " / ".join(f"{x:+.3f}" for x in ps)})
        ph = holm([g["p"] for g in grp])
        for g, q in zip(grp, ph):
            g["p_holm"] = q
            g["signifikan"] = q < 0.05
            g["klaim_kuat"] = bool(q < 0.05 and g["arah_konsisten"])
        pairs += grp

    sfx = f"_cov{args.coverage:g}" if args.coverage > 0 else ""
    pd.DataFrame(rows).to_csv(out / f"critical_summary{sfx}.csv", index=False, float_format="%.4f")
    pd.DataFrame(pairs).to_csv(out / f"critical_pairwise{sfx}.csv", index=False, float_format="%.4f")
    pd.DataFrame(per_class).to_csv(out / f"critical_per_class{sfx}.csv", index=False,
                                   float_format="%.4f")
    print(pd.DataFrame(rows).pivot_table(index=["kondisi", "level"], columns="model",
                                         values="miss_gambar", sort=False).round(3))
    print(f"\nPasangan (gambar, kelas kritis) hadir: {int(present.sum())} "
          f"dari {n_img} gambar; per kelas: "
          + ", ".join(f"{c}={int(present[:, j].sum())}" for j, c in enumerate(CRITICAL)))
    print(f"Tersimpan di {out}")


if __name__ == "__main__":
    main()
