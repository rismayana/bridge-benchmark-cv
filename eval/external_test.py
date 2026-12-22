"""
external_test.py
================
Jalankan model hasil fine-tuning DACL10k pada test DACL10k (internal) dan
dataset eksternal (S2DS, korosi), TANPA pelatihan ulang. Hasilnya jumlah piksel
TP/FP/FN per gambar per kelas, yang lalu diolah eval/external_stats.py.

Ambang
  default : 0.5 (model PyTorch) / conf 0.25 (YOLO), sama dengan notebook training
  tuned   : satu ambang per model, dipilih dari mIoU 19 kelas pada VALIDASI DACL10k
  Keduanya dicatat. Data test dan data eksternal tidak pernah dipakai memilih ambang.

Usage (Colab, dari folder project):
    python eval/external_test.py --models segformer deeplabv3 unet_effnet yolov11
"""

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from datasets.dacl10k_loader import ALL_CLASSES, NUM_CLASSES, Dacl10kDataset
from datasets.build_yolo_dataset import ensure_cache
from datasets.external_data import (CLASS_GROUPS, CORROSION_LEVELS, EVAL_CLASSES,
                                    ExternalDataset, download)
from eval.yolo_semantic import denormalize_batch

MODELS     = ["segformer", "deeplabv3", "unet_effnet", "yolov11"]
DATASETS   = ["dacl10k", "s2ds", "corrosion"]
SEEDS      = [42, 123, 456]   # 42 = run pertama; folder hasilnya tanpa akhiran


# ───────────────────────── nama run per seed ─────────────────────────
# outputs/segformer/ = seed 42, outputs/segformer_s123/ = seed 123, dst.

def run_name(model, seed=42):
    return model if int(seed) == 42 else f"{model}_s{int(seed)}"


def arch_of(name):
    m = re.fullmatch(r"(.+)_s(\d+)", name)
    return m.group(1) if m else name


def seed_of(name):
    m = re.fullmatch(r"(.+)_s(\d+)", name)
    return int(m.group(2)) if m else 42
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 19)]   # 0.05 ... 0.90
CRACK_ALL  = "crack (gabungan)"


# ───────────────────────── model → peta skor ─────────────────────────

def build_torch_model(name):
    name = arch_of(name)
    if name == "segformer":
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        cfg = SegformerConfig.from_pretrained(
            "nvidia/segformer-b2-finetuned-ade-512-512", num_labels=NUM_CLASSES)
        return SegformerForSemanticSegmentation(cfg)
    import segmentation_models_pytorch as smp
    kw = dict(encoder_weights=None, in_channels=3, classes=NUM_CLASSES)
    return {
        "deeplabv3"  : lambda: smp.DeepLabV3Plus("resnet50", **kw),
        "unet_effnet": lambda: smp.Unet("efficientnet-b4", **kw),
        "unet_resnet": lambda: smp.Unet("resnet101", **kw),
    }[name]()


class TorchScorer:
    default_threshold = 0.5

    def __init__(self, name, ckpt_path, device):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ckpt.get("config", {}).get("task") != "multilabel":
            raise ValueError(f"{ckpt_path} checkpoint lama (bukan multi-label); latih ulang.")
        self.model = build_torch_model(name)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.to(device).eval()
        self.info = {"epoch": int(ckpt["epoch"]), "val_miou": float(ckpt["best_miou"])}

    @torch.no_grad()
    def __call__(self, images):
        out = self.model(images)
        out = getattr(out, "logits", out)
        if out.shape[-2:] != images.shape[-2:]:
            out = F.interpolate(out, size=images.shape[-2:], mode="bilinear",
                                align_corners=False)
        return out.float().sigmoid()


class YoloScorer:
    """Skor piksel = confidence tertinggi dari instance kelas itu yang
    menutupinya; skor > t sama dengan gabungan semua instance ber-conf > t."""
    default_threshold = 0.25

    def __init__(self, name, ckpt_path, device):
        from ultralytics import YOLO
        self.yolo = YOLO(str(ckpt_path))
        if len(self.yolo.names) != NUM_CLASSES:
            raise ValueError(f"{ckpt_path}: {len(self.yolo.names)} kelas, harusnya {NUM_CLASSES}")
        self.info = {}

    @torch.no_grad()
    def __call__(self, images):
        size = tuple(images.shape[-2:])
        results = self.yolo.predict(denormalize_batch(images), imgsz=list(size),
                                    conf=THRESHOLDS[0], retina_masks=True,
                                    verbose=False, device=images.device)
        out = torch.zeros((len(images), NUM_CLASSES, *size), device=images.device)
        for i, r in enumerate(results):
            if r.masks is None:
                continue
            for m, c, s in zip(r.masks.data, r.boxes.cls.long().tolist(),
                               r.boxes.conf.tolist()):
                out[i, c] = torch.maximum(out[i, c], (m > 0.5).float() * s)
        return out


def checkpoint_path(outputs, name):
    d = Path(outputs) / name
    return d / "weights" / "best.pt" if name.startswith("yolo") else d / "best_model.pth"


# ───────────────────────── penghitungan ─────────────────────────

def count_pixels(pred, target, labeled):
    """(B,K,H,W), (B,K,H,W), (B,H,W) bool -> tp, fp_bg, fp_other, fn (B,K).
    fp_other = salah-positif pada piksel yang berlabel kelas LAIN."""
    d, wrong, lab = (2, 3), pred & ~target, labeled[:, None]
    return ((pred & target).sum(d), (wrong & ~lab).sum(d),
            (wrong & lab).sum(d), (~pred & target).sum(d))


def group_channels(x, classes):
    """(B,19,H,W) bool -> (B,K,H,W) bool menurut CLASS_GROUPS."""
    return torch.stack([x[:, [ALL_CLASSES.index(c) for c in CLASS_GROUPS[k]]].any(1)
                        for k in classes], 1)


def tune_threshold(scorer, loader, device):
    tp, fp, fn = (torch.zeros(len(THRESHOLDS), NUM_CLASSES, dtype=torch.double)
                  for _ in range(3))
    for b in tqdm(loader, desc="  pilih ambang (validasi DACL10k)"):
        s, t = scorer(b["image"].to(device)), b["mask"].to(device).bool()
        for i, th in enumerate(THRESHOLDS):
            p = s > th
            tp[i] += (p & t).sum((0, 2, 3)).cpu()
            fp[i] += (p & ~t).sum((0, 2, 3)).cpu()
            fn[i] += (~p & t).sum((0, 2, 3)).cpu()
    miou = (tp / (tp + fp + fn).clamp(min=1)).mean(1)
    best = int(miou.argmax())
    return THRESHOLDS[best], dict(zip(map(str, THRESHOLDS), miou.tolist()))


def evaluate(scorer, loader, dataset, thresholds, device):
    internal = dataset == "dacl10k"
    classes  = ALL_CLASSES + [CRACK_ALL] if internal else EVAL_CLASSES[dataset]
    rows, sev = [], []
    for b in tqdm(loader, desc=f"  uji {dataset}"):
        score  = scorer(b["image"].to(device))
        target = b["mask"].to(device).bool()
        if internal:
            target  = torch.cat([target, group_channels(target, ["crack"])], 1)
            labeled = target.any(1)
        else:
            labeled = b["labeled"].to(device).bool()
        for setting, th in thresholds.items():
            p = score > th
            p = (torch.cat([p, group_channels(p, ["crack"])], 1) if internal
                 else group_channels(p, classes))
            counts = [c.cpu().tolist() for c in count_pixels(p, target, labeled)]
            for i, img in enumerate(b["image_id"]):
                split = "test" if internal else b["split"][i]
                for k, cls in enumerate(classes):
                    rows.append((setting, img, split, cls, *(c[i][k] for c in counts)))
            if dataset == "corrosion":
                lv  = b["levels"].to(device).bool()
                hit = (lv & p).sum((2, 3)).cpu().tolist()
                tot = lv.sum((2, 3)).cpu().tolist()
                for i, img in enumerate(b["image_id"]):
                    for k, level in enumerate(CORROSION_LEVELS):
                        sev.append((setting, img, level, hit[i][k], tot[i][k]))
    return (pd.DataFrame(rows, columns=["setting", "image_id", "split", "class",
                                        "tp", "fp_bg", "fp_other", "fn"]),
            pd.DataFrame(sev, columns=["setting", "image_id", "level", "hit", "total"]))


# ───────────────────────── main ─────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42],
                    help="seed yang diuji, mis. --seeds 42 123 456")
    ap.add_argument("--redo", action="store_true",
                    help="uji ulang walaupun hasil untuk checkpoint yang sama sudah ada")
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--data-root", default="data/dacl10k")
    ap.add_argument("--external-root", default="/content/external")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="uji cepat: N gambar per dataset")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Uji cepat disimpan terpisah supaya tidak tercampur dengan hasil asli.
    out = Path(args.outputs) / ("external_quicktest" if args.limit else "external")
    out.mkdir(parents=True, exist_ok=True)

    def loader(ds):
        if args.limit:
            ds = torch.utils.data.Subset(ds, range(min(args.limit, len(ds))))
        return DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers)

    ensure_cache(args.data_root, ALL_CLASSES)
    val, tests, excluded = loader(Dacl10kDataset(args.data_root, "val")), {}, {}
    for name in args.datasets:
        if name == "dacl10k":
            tests[name] = loader(Dacl10kDataset(args.data_root, "test"))
        else:
            download(name, args.external_root)
            ds = ExternalDataset(name, args.external_root)
            tests[name], excluded[name] = loader(ds), ds.excluded

    missing, runs = [], [run_name(m, s) for s in args.seeds for m in args.models]
    for name in runs:
        path = checkpoint_path(args.outputs, name)
        if not path.exists():
            print(f"\n[LEWATI] {name}: {path} belum ada")
            missing.append(name)
            continue
        meta_path = out / f"meta_{name}.json"
        if meta_path.exists() and not args.redo:
            old = json.loads(meta_path.read_text())
            if old.get("checkpoint_md5") == hashlib.md5(path.read_bytes()).hexdigest():
                print(f"\n[SUDAH] {name}: hasil untuk checkpoint ini sudah ada, dilewati")
                continue
        print(f"\n=== {name} ({path}) ===")
        scorer = (YoloScorer if name.startswith("yolo") else TorchScorer)(name, path, device)
        tuned, curve = tune_threshold(scorer, val, device)
        thresholds = {"default": scorer.default_threshold, "tuned": tuned}
        print(f"  ambang: {thresholds}")
        for ds_name, ld in tests.items():
            df, sev = evaluate(scorer, ld, ds_name, thresholds, device)
            df.to_csv(out / f"counts_{name}_{ds_name}.csv.gz", index=False)
            if len(sev):
                sev.to_csv(out / f"severity_{name}.csv.gz", index=False)
        meta = {"model": name, "checkpoint": str(path),
                "checkpoint_md5": hashlib.md5(path.read_bytes()).hexdigest(),
                **scorer.info, "thresholds": thresholds, "val_miou_per_threshold": curve,
                "excluded_images": excluded, "limit": args.limit,
                "time": datetime.now().isoformat(timespec="seconds")}
        (out / f"meta_{name}.json").write_text(json.dumps(meta, indent=2))
        del scorer
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"\nSelesai. Hasil di {out}/")
    if missing:
        print(f"BELUM DIUJI (checkpoint tidak ada): {missing}")


if __name__ == "__main__":
    main()
