"""
evaluate_internal.py
====================
Evaluasi satu model pada test DACL10k: metrik 19 kelas, robustness, FPS, dan
contoh prediksi. Hasilnya dibaca eval/merge_results.py. Dipanggil train/run.py.

- Ambang default (0.5 / conf 0.25), sama dengan notebook sebelumnya.
- Gangguan gambar (blur, noise, brightness) memakai seed tetap, sehingga semua
  model diuji pada gambar rusak yang sama persis.
- FPS: batch 1, gambar asli, sampai menjadi mask (termasuk NMS pada YOLO),
  dengan sinkronisasi GPU.
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from datasets.dacl10k_loader import (ALL_CLASSES, NUM_CLASSES, Dacl10kDataset,
                                     get_robust_transforms, get_val_transforms)
from eval.external_test import TorchScorer, YoloScorer, arch_of, checkpoint_path, seed_of
from eval.metrics import MultilabelMetric
from eval.yolo_semantic import predict_multilabel

BATCH, WORKERS, SEED = 8, 2, 42   # jangan beda antar model: menentukan gangguan acak
CORRUPTIONS = ["blur", "noise", "brightness"]


def _loader(data_root, transform, limit):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    ds = Dacl10kDataset(data_root, "test", transform=transform)
    if limit:
        ds = Subset(ds, range(min(limit, len(ds))))
    return DataLoader(ds, batch_size=BATCH, num_workers=WORKERS)


def _score(scorer, loader, device, desc):
    metric = MultilabelMetric(NUM_CLASSES)
    for b in tqdm(loader, desc=desc, mininterval=15):
        metric.update(scorer(b["image"].to(device)) > scorer.default_threshold,
                      b["mask"].to(device))
    return metric.compute()


def _fps(scorer, image, device, n=50):
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    if isinstance(scorer, YoloScorer):
        run = lambda: predict_multilabel(scorer.yolo, image, NUM_CLASSES,
                                         conf=scorer.default_threshold)
    else:
        run = lambda: scorer(image) > scorer.default_threshold
    for _ in range(min(10, n)):
        run()
    sync()
    t0 = time.time()
    for _ in range(n):
        run()
    sync()
    return n / (time.time() - t0)


def _history(out_dir, yolo):
    """Ringkasan log training; None kalau log tidak ada."""
    path = out_dir / ("results.csv" if yolo else "training_log.csv")
    if not path.exists():
        return {}
    df = pd.read_csv(path).rename(columns=str.strip)
    if not yolo:
        return {"total_epochs_run": int(df["epoch"].max()),
                "total_train_time_s": float(df["time_s"].sum())}
    # Ultralytics: kolom time kumulatif; epoch terbaik = fitness tertinggi
    # (0.1*mAP50 + 0.9*mAP50-95, box + mask), sama dengan pemilihan best.pt
    fit = sum(0.1 * df[f"metrics/mAP50({k})"] + 0.9 * df[f"metrics/mAP50-95({k})"]
              for k in "BM")
    # Kolom time di-reset ke 0 setiap resume: jumlahkan akhir tiap segmen
    t = df["time"].astype(float)
    total_time = float(t[(t.shift(-1) < t) | t.shift(-1).isna()].sum())
    return {"total_epochs_run": int(df["epoch"].max()),
            "total_train_time_s": total_time,
            "best_epoch": int(df["epoch"][fit.idxmax()])}


def _figure(scorer, loader, name, path, device):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval.visualize import multilabel_to_rgb
    colors = [(255,192,203),(178,223,138),(0,255,128),(0,0,255),(139,0,0),(255,140,0),
              (169,169,169),(207,52,118),(128,0,0),(246,124,104),(128,0,128),(128,128,0),
              (212,175,162),(253,191,111),(255,0,0),(123,211,247),(0,0,139),(0,128,0),(0,139,139)]
    b = next(iter(loader))
    n = min(4, len(b["image"]))
    pred = (scorer(b["image"][:n].to(device)) > scorer.default_threshold).cpu()
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    fig, ax = plt.subplots(3, n, figsize=(4 * n, 12), squeeze=False)
    for c in range(n):
        img = (b["image"][c].permute(1, 2, 0).numpy() * std + mean).clip(0, 1)
        for r, (x, t) in enumerate([(img, "Input"),
                                    (multilabel_to_rgb(b["mask"][c], colors), "Label"),
                                    (multilabel_to_rgb(pred[c], colors), f"Prediksi {name}")]):
            ax[r, c].imshow(x); ax[r, c].set_title(t, fontsize=9); ax[r, c].axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate(name, outputs="outputs", data_root="data/dacl10k", config=None, limit=0):
    outputs, device = Path(outputs), "cuda" if torch.cuda.is_available() else "cpu"
    yolo   = name.startswith("yolo")
    scorer = (YoloScorer if yolo else TorchScorer)(name, checkpoint_path(outputs, name), device)
    net    = scorer.yolo.model if yolo else scorer.model
    params = sum(p.numel() for p in net.parameters()) / 1e6

    clean = _loader(data_root, get_val_transforms(512), limit)
    _figure(scorer, clean, name, outputs / "figures" / f"{name}_predictions.png", device)
    fps = _fps(scorer, next(iter(clean))["image"][:1].to(device), device, n=3 if limit else 50)
    res = _score(scorer, clean, device, f"test {name}")
    robust = {c: _score(scorer, _loader(data_root, get_robust_transforms(512, c), limit),
                        device, f"robust {c}") for c in CORRUPTIONS}

    mean = {k: res[k].mean().item() for k in ("precision", "recall")}
    results = outputs / "results"
    results.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "class": ALL_CLASSES + ["MEAN"],
        "iou": res["iou"].tolist() + [res["miou"]], "f1": res["f1"].tolist() + [res["mf1"]],
        **{k: res[k].tolist() + [mean[k]] for k in mean},
        "false_alarm": res["false_alarm"], "model": name, "fps": fps, "params_m": params,
    }).to_csv(results / f"{name}_test_results.csv", index=False)
    pd.DataFrame([{"model": name, "normal": res["miou"],
                   **{c: r["miou"] for c, r in robust.items()},
                   **{f"delta_{c}": res["miou"] - r["miou"] for c, r in robust.items()}}]
                 ).to_csv(results / f"{name}_robustness.csv", index=False)

    summary = {
        "model_name": name, "arch": arch_of(name), "seed": seed_of(name),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "best_epoch": scorer.info.get("epoch"),
        "val_best_miou": scorer.info.get("val_miou"),
        "total_epochs_run": None, "total_train_time_s": None, **_history(outputs / name, yolo),
        "test_miou": res["miou"], "test_f1": res["mf1"], "test_precision": mean["precision"],
        "test_recall": mean["recall"], "test_false_alarm": res["false_alarm"],
        "test_per_class_iou": dict(zip(ALL_CLASSES, res["iou"].tolist())),
        "test_per_class_f1": dict(zip(ALL_CLASSES, res["f1"].tolist())),
        "fps": fps, "params_m": params, "threshold": scorer.default_threshold,
        "robustness": {"normal": res["miou"], **{c: r["miou"] for c, r in robust.items()}},
        "robustness_false_alarm": {"normal": res["false_alarm"],
                                   **{c: r["false_alarm"] for c, r in robust.items()}},
        "config": config,
    }
    (outputs / name / "final_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n=== HASIL TEST: {name} ===")
    for c, i, f in zip(ALL_CLASSES, res["iou"], res["f1"]):
        print(f"  {c:<30} IoU={i:.4f}  F1={f:.4f}")
    print(f"  {'RATA-RATA':<30} IoU={res['miou']:.4f}  F1={res['mf1']:.4f}")
    print(f"  precision={mean['precision']:.4f} recall={mean['recall']:.4f} "
          f"alarm palsu={res['false_alarm']:.4f} FPS={fps:.1f} params={params:.1f}M")
    print("  robustness: " + "  ".join(f"{c}={r['miou']:.4f}" for c, r in robust.items()))
    return summary
