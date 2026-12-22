"""
external_stats.py
=================
Olah hasil external_test.py menjadi tabel dan grafik untuk paper.

- Metrik dihitung dari total piksel seluruh dataset, seperti mIoU biasa.
- Selang kepercayaan 95%: bootstrap pada tingkat GAMBAR.
- Beda antar model: bootstrap BERPASANGAN (gambar sama untuk semua model),
  p-value dikoreksi Holm per dataset.
- "strict"  : semua salah-positif dihitung (utama).
  "lenient" : salah-positif pada piksel berlabel kelas lain diabaikan. Perlu
  untuk S2DS, karena satu piksel hanya punya satu label walaupun kerusakannya
  bertumpuk (mis. karat di dalam spalling).

IoU bergantung pada banyaknya piksel positif, sehingga IoU dua dataset tidak
setara. Karena itu tiap uji disertai:
  prevalence : proporsi piksel positif = IoU model yang menandai SEMUA piksel
  recall, fpr: tidak bergantung pada prevalence; dipakai menilai pergeseran domain

Beberapa seed (--seeds 42 123 456):
- Skor model = rata-rata skor tiap seed (mis. rata-rata mIoU tiga run).
- Selang dan uji berpasangan: bootstrap gambar yang SAMA dipakai untuk semua
  seed dan semua model, lalu skor dirata-rata antar seed. Selang ini tetap hanya
  variasi gambar untuk model rata-rata; variasi antar seed dilaporkan terpisah
  (miou_seed_sd/min/max, dan di pairwise: rentang selisih antar seed serta
  apakah arahnya konsisten).
Dengan satu seed (bawaan), hasilnya sama persis dengan versi sebelumnya.

Usage:
    python eval/external_stats.py            # ambang tuned (utama), seed 42
    python eval/external_stats.py --setting default
    python eval/external_stats.py --seeds 42 123 456   # -> tables_tuned_3seed/
"""

import argparse
import re
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["segformer", "deeplabv3", "unet_effnet", "unet_resnet", "yolov8", "yolov11"]
IMG_PIXELS = 512 * 512   # harus sama dengan img_size di external_test.py
COUNTS = ["tp", "fp_bg", "fp_other", "fn"]
CRACK_ALL = "crack (gabungan)"
S2DS_ON_DACL = [CRACK_ALL, "spalling", "rust", "efflorescence"]
# nama uji -> (dataset, kelas). None = semua kelas selain gabungan crack
TESTS = {
    "DACL10k (19 kelas)": ("dacl10k", None),
    "DACL10k (4 kelas)" : ("dacl10k", S2DS_ON_DACL),
    "S2DS (4 kelas)"    : ("s2ds", ["crack", "spalling", "rust", "efflorescence"]),
    "DACL10k (rust)"    : ("dacl10k", ["rust"]),
    "Korosi (rust)"     : ("corrosion", ["rust"]),
}
SHIFTS = [("DACL10k (4 kelas)", "S2DS (4 kelas)"), ("DACL10k (rust)", "Korosi (rust)")]


def run_name(model, seed):
    """Sama dengan eval/external_test.run_name (tanpa impor torch)."""
    return model if int(seed) == 42 else f"{model}_s{int(seed)}"


def ratio(a, b):
    return np.divide(a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=b > 0)


def metrics(c, n_images):
    """c (...,K,4) jumlah piksel dari n_images gambar -> dict metrik (...,K)."""
    tp, bg, other, fn = np.moveaxis(c.astype(float), -1, 0)
    fp = bg + other
    return {"iou": ratio(tp, tp + fp + fn), "iou_lenient": ratio(tp, tp + bg + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "fpr": ratio(fp, n_images * IMG_PIXELS - tp - fn)}


def ci(x):
    return np.nanpercentile(x, [2.5, 97.5])


def holm(p):
    p, out, prev = np.asarray(p, float), np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        prev = max(prev, min(1.0, (len(p) - rank) * p[i]))
        out[i] = prev
    return out


def load_counts(folder, dataset, setting, seeds):
    """-> {model: (seed yang ada, array (seed, gambar, kelas, 4))}, kelas.
    Urutan gambar sama untuk semua model dan seed."""
    cube, ref, classes = {}, None, None
    for m in MODELS:
        used, arrays = [], []
        for sd in seeds:
            run = run_name(m, sd)
            path = folder / f"counts_{run}_{dataset}.csv.gz"
            if not path.exists():
                continue
            df = pd.read_csv(path)
            df = df[df.setting == setting]
            classes = list(dict.fromkeys(df["class"])) if classes is None else classes
            ids = sorted(df.image_id.unique())
            if ref is not None and ids != ref:
                raise ValueError(f"{run}/{dataset}: daftar gambar beda dengan run lain; "
                                 f"jalankan ulang external_test.py untuk run ini.")
            ref = ids
            idx = pd.MultiIndex.from_product([ids, classes], names=["image_id", "class"])
            arrays.append(df.set_index(["image_id", "class"])[COUNTS].loc[idx]
                          .to_numpy().reshape(len(ids), len(classes), 4))
            used.append(sd)
        if arrays:
            cube[m] = (used, np.stack(arrays))
    return cube, classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="outputs/external")
    ap.add_argument("--setting", default="tuned", choices=["tuned", "default"])
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42, help="seed bootstrap")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42],
                    help="seed training yang digabung, mis. --seeds 42 123 456")
    args = ap.parse_args()
    folder = Path(args.folder)
    suffix = "" if args.seeds == [42] else f"_{len(args.seeds)}seed"
    out = folder / f"tables_{args.setting}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    summary, per_class, pairs, boot_miou, point = [], [], [], {}, {}
    shift_info = {}
    weights = {}   # bobot bootstrap per dataset, sama untuk semua model & uji
    seed_note = set()
    for test, (ds, wanted) in TESTS.items():
        runs, classes = load_counts(folder, ds, args.setting, args.seeds)
        if not runs:
            print(f"[LEWATI] {test}: belum ada hasil")
            continue
        models = list(runs)
        wanted = wanted or [c for c in classes if c != CRACK_ALL]
        sel = [classes.index(c) for c in wanted]
        n = runs[models[0]][1].shape[1]
        if ds not in weights:
            weights[ds] = rng.multinomial(n, np.full(n, 1 / n), size=args.boot).astype(float)
        # positif = tp + fn, sama untuk semua model dan seed
        first = runs[models[0]][1][0][:, sel]
        prevalence = first.sum(0)[:, [0, 3]].sum(1) / (n * IMG_PIXELS)
        full, boot, seed_miou, b_miou = {}, {}, {}, []
        for m in models:
            used, arr = runs[m]
            if used != args.seeds:
                seed_note.add(f"{m}: seed {used} (diminta {args.seeds})")
            c = arr[:, :, sel]                                  # (seed, gambar, kelas, 4)
            full[m] = metrics(c.sum(1), n)                       # (seed, kelas)
            boot[m] = metrics(np.stack([
                (weights[ds] @ x.reshape(n, -1)).reshape(args.boot, len(wanted), 4)
                for x in c]), n)                                 # (seed, boot, kelas)
            seed_miou[m] = np.nanmean(full[m]["iou"], -1)        # (seed,)
            b_miou.append(np.nanmean(boot[m]["iou"], -1).mean(0))
        b_miou = np.stack(b_miou)
        best = (b_miou == b_miou.max(0)).mean(1)
        for i, m in enumerate(models):
            used = runs[m][0]
            row = {"test": test, "model": m, "n_images": n, "n_seeds": len(used),
                   "seeds": " ".join(map(str, used)), "prevalence": prevalence.mean()}
            for k in full[m]:
                lo, hi = ci(np.nanmean(boot[m][k], -1).mean(0))
                row |= {k: np.nanmean(full[m][k], -1).mean(), f"{k}_lo": lo, f"{k}_hi": hi}
            sm = seed_miou[m]
            row |= {"miou_seed_sd": sm.std(ddof=1) if len(sm) > 1 else np.nan,
                    "miou_seed_min": sm.min(), "miou_seed_max": sm.max()}
            row["p_best"] = best[i]
            summary.append(row)
            point[test, m], boot_miou[test, m] = row["iou"], b_miou[i]
            shift_info[test, m] = row
            for j, c in enumerate(wanted):
                lo, hi = ci(boot[m]["iou"][:, :, j].mean(0))
                per_class.append({"test": test, "model": m, "class": c,
                                  "prevalence": prevalence[j],
                                  **{k: full[m][k][:, j].mean() for k in full[m]},
                                  "iou_lo": lo, "iou_hi": hi})
        block = []
        for a, b in combinations(range(len(models)), 2):
            d = b_miou[a] - b_miou[b]
            lo, hi = ci(d)
            p = min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (args.boot + 1))
            # selisih untuk setiap pasangan seed (run model A vs run model B)
            ds_ = (seed_miou[models[a]][:, None] - seed_miou[models[b]][None, :]).ravel()
            block.append({"test": test, "model_a": models[a], "model_b": models[b],
                          "diff_miou": point[test, models[a]] - point[test, models[b]],
                          "lo": lo, "hi": hi, "p": p,
                          "diff_min_antar_seed": ds_.min(), "diff_max_antar_seed": ds_.max(),
                          "arah_konsisten": bool((ds_ > 0).all() or (ds_ < 0).all())})
        for r, p in zip(block, holm([r["p"] for r in block])):
            # klaim "A lebih baik dari B" hanya jika signifikan DAN arahnya sama di
            # semua pasangan seed (dengan satu seed, sama dengan "signifikan")
            pairs.append({**r, "p_holm": p, "signifikan": p < 0.05,
                          "klaim_kuat": bool(p < 0.05 and r["arah_konsisten"])})

    if not summary:
        raise SystemExit(f"Tidak ada hasil di {folder}. Jalankan eval/external_test.py dulu.")
    for note in sorted(seed_note):
        print(f"[PERHATIAN] seed tidak lengkap -> {note}")

    shift = []
    for src, dst in SHIFTS:
        for m in MODELS:
            if (src, m) in point and (dst, m) in point:
                lo, hi = ci(boot_miou[src, m] - boot_miou[dst, m])
                shift.append({"dari": src, "ke": dst, "model": m,
                              "iou_internal": point[src, m], "iou_eksternal": point[dst, m],
                              "penurunan": point[src, m] - point[dst, m], "lo": lo, "hi": hi,
                              **{f"{k}_{tag}": shift_info[t, m][k]
                                 for k in ("prevalence", "recall", "fpr")
                                 for tag, t in (("internal", src), ("eksternal", dst))}})

    severity = []
    for m in MODELS:
        frames = {sd: folder / f"severity_{run_name(m, sd)}.csv.gz" for sd in args.seeds}
        frames = {sd: pd.read_csv(p) for sd, p in frames.items() if p.exists()}
        if not frames or "corrosion" not in weights:
            continue
        w = weights["corrosion"]   # bobot yang sama dengan uji korosi (urutan: image_id)
        levels = sorted(next(iter(frames.values())).level.unique())
        for level in levels:
            rec, boot_rec, n_img = [], [], 0
            for df in frames.values():
                g = df[(df.setting == args.setting) & (df.level == level)].sort_values("image_id")
                rec.append(float(ratio(g.hit.sum(), g.total.sum())))
                boot_rec.append(ratio(w @ g.hit.to_numpy(), w @ g.total.to_numpy()))
                n_img = int((g.total > 0).sum())
            lo, hi = ci(np.mean(boot_rec, 0))
            severity.append({"model": m, "level": level, "n_images": n_img,
                             "n_seeds": len(frames), "recall": float(np.mean(rec)),
                             "lo": lo, "hi": hi})

    tables = {"summary": summary, "per_class": per_class, "pairwise": pairs,
              "generalization_drop": shift, "corrosion_severity_recall": severity}
    for name, rows in tables.items():
        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(out / f"{name}.csv", index=False)
            show = df[[c for c in df if not c.startswith(("f1_", "precision_", "recall_lo",
                                                          "recall_hi", "fpr_lo", "fpr_hi",
                                                          "iou_lenient_"))]]
            print(f"\n=== {name} ===\n{show.round(4).to_string(index=False)}")

    plot(pd.DataFrame(summary), out / "external_miou.png")
    print(f"\nTersimpan di {out}/")


def plot(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tests, models = list(dict.fromkeys(df.test)), list(dict.fromkeys(df.model))
    colors = ["#4e79a7", "#f28e2b", "#59a14f", "#b07aa1", "#76b7b2", "#e15759"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.8 / len(models)
    for i, m in enumerate(models):
        g = df[df.model == m].set_index("test").reindex(tests)
        x = np.arange(len(tests)) + (i - (len(models) - 1) / 2) * w
        # Selang persentil bisa tidak memuat nilai titik; matplotlib menolak error negatif.
        err = np.clip([g.iou - g.iou_lo, g.iou_hi - g.iou], 0, None)
        ax.bar(x, g.iou, w * 0.92, yerr=err, capsize=3, label=m, color=colors[i])
    ax.set_xticks(range(len(tests)), tests)
    ax.set_ylabel("mIoU (selang kepercayaan 95%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
