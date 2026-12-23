"""
threshold_curve.py
==================
Kurva sensitivitas ambang: IoU sebagai fungsi ambang (0.05 ... 0.90, langkah 0.05)
untuk semua run (4 model x 3 seed) pada test DACL10k, S2DS, dan data korosi.
Menjawab: seberapa datar kurvanya, di mana ambang terbaik tiap dataset, dan
berapa yang hilang bila memakai ambang default atau ambang hasil tuning DACL10k.

Tahap 1 (GPU, Colab): jumlah piksel TP / FP (latar) / FP (kelas lain) / FN per
ambang per kelas, dijumlah atas semua gambar. File kecil, satu per run:
  outputs/threshold_curve/sums_<run>.npz
Run yang sudah selesai untuk checkpoint yang sama dilewati.

Tahap 2 (CPU, --plot): tabel dan grafik di outputs/threshold_curve/tables/.
Ambang tuned dibaca dari outputs/external/meta_<run>.json (hasil external_test.py).
Untuk YOLO11 "ambang" adalah confidence instance.

Usage (Colab, dari folder project):
    python eval/threshold_curve.py --limit 16        # uji cepat
    python eval/threshold_curve.py                   # penuh, 12 run
    python eval/threshold_curve.py --plot            # tabel + grafik
"""

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MODELS = ["segformer", "deeplabv3", "unet_effnet", "yolov11"]
SEEDS = [42, 123, 456]
DATASETS = ["dacl10k", "s2ds", "corrosion"]
LABEL = {"segformer": "SegFormer", "unet_effnet": "UNet-EffNet",
         "deeplabv3": "DeepLabV3+", "yolov11": "YOLO11"}
CRACK_ALL = "crack (gabungan)"
# nama uji -> (dataset, kelas); None = 19 kelas DACL10k
TESTS = {
    "DACL10k (19 kelas)": ("dacl10k", None),
    "DACL10k (4 kelas)": ("dacl10k", [CRACK_ALL, "spalling", "rust", "efflorescence"]),
    "S2DS (4 kelas)": ("s2ds", ["crack", "spalling", "rust", "efflorescence"]),
    "DACL10k (rust)": ("dacl10k", ["rust"]),
    "Korosi (rust)": ("corrosion", ["rust"]),
}


def run_name(model, seed):
    return model if int(seed) == 42 else f"{model}_s{int(seed)}"


# ───────────────────────── tahap 1: GPU ─────────────────────────

def collect(scorer, loader, dataset, thresholds, device):
    """-> (T, K, 4) jumlah piksel [tp, fp_bg, fp_other, fn], daftar kelas."""
    import torch
    from tqdm import tqdm
    from datasets.dacl10k_loader import ALL_CLASSES
    from datasets.external_data import EVAL_CLASSES
    from eval.external_test import count_pixels, group_channels

    internal = dataset == "dacl10k"
    classes = ALL_CLASSES + [CRACK_ALL] if internal else EVAL_CLASSES[dataset]
    acc = torch.zeros(len(thresholds), len(classes), 4, dtype=torch.float64)
    for b in tqdm(loader, desc=f"  {dataset}", mininterval=20):
        score = scorer(b["image"].to(device))
        target = b["mask"].to(device).bool()
        if internal:
            target = torch.cat([target, group_channels(target, ["crack"])], 1)
            labeled = target.any(1)
        else:
            labeled = b["labeled"].to(device).bool()
        for i, th in enumerate(thresholds):
            p = score > th
            p = (torch.cat([p, group_channels(p, ["crack"])], 1) if internal
                 else group_channels(p, classes))
            c = count_pixels(p, target, labeled)
            acc[i] += torch.stack([x.sum(0).double().cpu() for x in c], -1)
    return acc.numpy(), classes


def run_gpu(args):
    import torch
    from torch.utils.data import DataLoader, Subset
    from datasets.build_yolo_dataset import ensure_cache
    from datasets.dacl10k_loader import ALL_CLASSES, Dacl10kDataset
    from datasets.external_data import ExternalDataset, download
    from eval.external_test import (THRESHOLDS, TorchScorer, YoloScorer, checkpoint_path)
    from eval.robustness_levels import load_npz_safe, save_npz_atomic

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.outputs) / ("threshold_curve_quicktest" if args.limit
                                else "threshold_curve")
    out.mkdir(parents=True, exist_ok=True)

    def loader(ds):
        if args.limit:
            ds = Subset(ds, range(min(args.limit, len(ds))))
        return DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers)

    ensure_cache(args.data_root, ALL_CLASSES)
    tests = {}
    for name in DATASETS:
        if name == "dacl10k":
            tests[name] = loader(Dacl10kDataset(args.data_root, "test"))
        else:
            download(name, args.external_root)
            tests[name] = loader(ExternalDataset(name, args.external_root))

    missing = []
    for s in args.seeds:
        for m in args.models:
            name = run_name(m, s)
            path = checkpoint_path(args.outputs, name)
            if not path.exists():
                print(f"[LEWATI] {name}: {path} belum ada")
                missing.append(name)
                continue
            md5 = hashlib.md5(path.read_bytes()).hexdigest()
            f = out / f"sums_{name}.npz"
            z = load_npz_safe(f) if f.exists() else None
            if z is not None and str(z["checkpoint_md5"]) == md5:
                print(f"[SUDAH] {name}")
                continue
            print(f"\n=== {name} ===")
            scorer = (YoloScorer if name.startswith("yolo") else TorchScorer)(name, path,
                                                                              device)
            res = {}
            for ds_name, ld in tests.items():
                arr, classes = collect(scorer, ld, ds_name, THRESHOLDS, device)
                res[f"{ds_name}__counts"] = arr
                res[f"{ds_name}__classes"] = np.array(classes)
                res[f"{ds_name}__n_images"] = np.array(len(ld.dataset))
            save_npz_atomic(f, thresholds=np.array(THRESHOLDS),
                                default_threshold=np.array(scorer.default_threshold),
                                checkpoint_md5=np.array(md5), **res)
            print(f"  tersimpan {f}")
            del scorer
            if device == "cuda":
                torch.cuda.empty_cache()
    (out / "meta.json").write_text(json.dumps({
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "limit": args.limit, "missing": missing,
        "time": datetime.now().isoformat(timespec="seconds")}, indent=2))
    print(f"\nSelesai. Hasil di {out}/")


# ───────────────────────── tahap 2: tabel & grafik ─────────────────────────

def iou_curve(z, dataset, classes):
    """-> (T,) mIoU dan (T,) mIoU lenient atas kelas yang diminta."""
    c = z[f"{dataset}__counts"]
    names = z[f"{dataset}__classes"].tolist()
    if classes is None:
        from datasets.dacl10k_loader import ALL_CLASSES
        classes = ALL_CLASSES
    k = [names.index(x) for x in classes]
    tp, bg, other, fn = (c[:, k, i] for i in range(4))
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / (tp + bg + other + fn)
        len_ = tp / (tp + bg + fn)
    return np.nanmean(iou, 1), np.nanmean(len_, 1)


def plot(args):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(args.outputs) / ("threshold_curve_quicktest" if args.limit
                                   else "threshold_curve")
    ext = Path(args.outputs) / "external"
    out = folder / "tables"
    out.mkdir(parents=True, exist_ok=True)

    curves, rows = {}, []
    for m in args.models:
        for s in args.seeds:
            name = run_name(m, s)
            f = folder / f"sums_{name}.npz"
            if not f.exists():
                print(f"[BELUM ADA] {f}")
                continue
            z = np.load(f, allow_pickle=False)
            th = z["thresholds"]
            default = float(z["default_threshold"])
            meta = ext / f"meta_{name}.json"
            tuned = (json.loads(meta.read_text())["thresholds"]["tuned"]
                     if meta.exists() else np.nan)
            for test, (ds, cls) in TESTS.items():
                if f"{ds}__counts" not in z:
                    continue
                y, yl = iou_curve(z, ds, cls)
                curves.setdefault((test, m), []).append(y)
                at = lambda t: float(y[np.argmin(np.abs(th - t))]) if np.isfinite(t) else np.nan
                best = int(np.nanargmax(y))
                near = th[y >= y[best] - 0.01]
                rows.append({"uji": test, "model": LABEL[m], "seed": s,
                             "ambang_default": default, "iou_default": at(default),
                             "ambang_tuned": tuned, "iou_tuned": at(tuned),
                             "ambang_terbaik": float(th[best]), "iou_terbaik": float(y[best]),
                             "rugi_default": float(y[best]) - at(default),
                             "rugi_tuned": float(y[best]) - at(tuned) if np.isfinite(tuned)
                             else np.nan,
                             "rentang_datar_lo": float(near.min()),
                             "rentang_datar_hi": float(near.max()),
                             "iou_lenient_default": float(yl[np.argmin(np.abs(th - default))])})
    if not rows:
        raise SystemExit("Belum ada hasil; jalankan tahap GPU dulu.")
    df = pd.DataFrame(rows)
    df.to_csv(out / "threshold_per_run.csv", index=False, float_format="%.4f")
    agg = (df.groupby(["uji", "model"], sort=False)
             .agg(iou_default=("iou_default", "mean"), iou_tuned=("iou_tuned", "mean"),
                  iou_terbaik=("iou_terbaik", "mean"), rugi_default=("rugi_default", "mean"),
                  rugi_tuned=("rugi_tuned", "mean"),
                  ambang_terbaik=("ambang_terbaik", lambda x: " / ".join(f"{v:.2f}" for v in x)),
                  ambang_tuned=("ambang_tuned", lambda x: " / ".join(f"{v:.2f}" for v in x)))
             .reset_index())
    agg.to_csv(out / "threshold_summary.csv", index=False, float_format="%.4f")

    tests = [t for t in TESTS if any(k[0] == t for k in curves)]
    fig, axes = plt.subplots(1, len(tests), figsize=(3.6 * len(tests), 3.8), sharey=False)
    axes = np.atleast_1d(axes)
    th = np.array([round(0.05 * i, 2) for i in range(1, 19)])
    for ax, test in zip(axes, tests):
        for m in args.models:
            if (test, m) not in curves:
                continue
            Y = np.array(curves[(test, m)])
            line, = ax.plot(th, Y.mean(0), label=LABEL[m])
            ax.fill_between(th, Y.min(0), Y.max(0), alpha=0.15, color=line.get_color())
            d = df[(df.uji == test) & (df.model == LABEL[m])]
            ax.axvline(d.ambang_default.iloc[0], color=line.get_color(), ls=":", lw=0.8)
        ax.set_title(test, fontsize=10)
        ax.set_xlabel("ambang")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("IoU (rata-rata seed; pita = min-maks)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "threshold_curves.png", dpi=150)
    plt.close(fig)

    print(agg.round(3).to_string(index=False))
    print(f"\nTabel dan grafik: {out}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--data-root", default="data/dacl10k")
    ap.add_argument("--external-root", default="/content/external")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="uji cepat: N gambar per dataset")
    ap.add_argument("--plot", action="store_true", help="hanya tabel dan grafik (CPU)")
    args = ap.parse_args()
    plot(args) if args.plot else run_gpu(args)


if __name__ == "__main__":
    main()
