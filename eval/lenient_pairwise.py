"""
lenient_pairwise.py
===================
Uji berpasangan antar model untuk IoU LENIENT di S2DS (salah-positif pada
piksel berlabel kelas lain diabaikan), dengan cara yang sama seperti uji IoU
biasa di external_stats.py: bootstrap gambar berpasangan (sampel sama untuk
semua model dan seed), Holm, klaim_kuat = signifikan DAN arah sama di semua
pasangan seed. Tanpa GPU; membaca outputs/external/counts_*_s2ds.csv.gz.

Usage:
    python eval/lenient_pairwise.py --setting tuned
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.external_stats import TESTS, ci, holm, load_counts, metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="outputs/external")
    ap.add_argument("--setting", default="tuned", choices=["tuned", "default"])
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456])
    args = ap.parse_args()
    folder = Path(args.folder)
    test = next(t for t, (ds, _) in TESTS.items() if ds == "s2ds")
    ds, wanted = TESTS[test]
    runs, classes = load_counts(folder, ds, args.setting, args.seeds)
    wanted = wanted or classes
    sel = [classes.index(c) for c in wanted]
    models = list(runs)
    n = runs[models[0]][1].shape[1]
    rng = np.random.default_rng(args.seed)
    w = rng.multinomial(n, np.full(n, 1 / n), size=args.boot).astype(float)

    point, boot, seed_m = {}, {}, {}
    for m in models:
        c = runs[m][1][:, :, sel]                                   # (seed, n, K, 4)
        seed_m[m] = np.nanmean(metrics(c.sum(1), n)["iou_lenient"], -1)
        point[m] = seed_m[m].mean()
        boot[m] = np.stack([np.nanmean(metrics(
            (w @ x.reshape(n, -1)).reshape(args.boot, len(sel), 4), n)["iou_lenient"], -1)
            for x in c]).mean(0)                                    # (boot,)

    rows = []
    for a, b in combinations(models, 2):
        d = boot[a] - boot[b]
        lo, hi = ci(d)
        p = min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (args.boot + 1))
        ds_ = (seed_m[a][:, None] - seed_m[b][None, :]).ravel()
        rows.append({"model_a": a, "model_b": b, "lenient_a": point[a], "lenient_b": point[b],
                     "diff": point[a] - point[b], "lo": lo, "hi": hi, "p": p,
                     "arah_konsisten": bool((ds_ > 0).all() or (ds_ < 0).all())})
    for r, q in zip(rows, holm([r["p"] for r in rows])):
        r |= {"p_holm": q, "signifikan": q < 0.05,
              "klaim_kuat": bool(q < 0.05 and r["arah_konsisten"])}
    df = pd.DataFrame(rows)
    out = folder / f"tables_{args.setting}_{len(args.seeds)}seed" / "pairwise_lenient_s2ds.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.4f")
    print(df.round(4).to_string(index=False))
    print(f"Tersimpan di {out}")


if __name__ == "__main__":
    main()
