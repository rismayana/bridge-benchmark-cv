"""
run.py
======
Latih SATU model lalu evaluasi, dengan resume otomatis. Dipakai oleh
notebooks/colab_2_training.ipynb.

    python train/run.py --model segformer --smoke   # uji cepat, tidak menyentuh outputs/
    python train/run.py --model segformer           # 50 epoch, lanjut otomatis bila terputus
    python train/run.py --model segformer --seed 123   # seed lain -> outputs/segformer_s123/

Di Colab dengan GPU, skrip berhenti kalau cache data belum lengkap, supaya
kuota GPU tidak habis untuk menyiapkan data.
"""

import argparse
import os
import random
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path

os.environ.setdefault("TQDM_MININTERVAL", "20")   # log di Drive tetap ringkas

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from datasets.build_yolo_dataset import (LOCAL_CACHE, build_yolo_dataset, cache_missing,
                                         on_colab_drive)
from datasets.dacl10k_loader import ALL_CLASSES, NUM_CLASSES, build_dataloaders
from eval.external_test import arch_of, run_name

TORCH_MODELS = ["segformer", "deeplabv3", "unet_effnet", "unet_resnet"]
YOLO_WEIGHTS = {"yolov11": "yolo11m-seg.pt", "yolov8": "yolov8m-seg.pt"}
BATCH        = 8


def build_model(name):
    """Model dengan bobot pralatih."""
    name = arch_of(name)
    if name == "segformer":
        from transformers import SegformerForSemanticSegmentation
        return SegformerForSemanticSegmentation.from_pretrained(
            "nvidia/segformer-b2-finetuned-ade-512-512",
            num_labels=NUM_CLASSES, ignore_mismatched_sizes=True)
    import segmentation_models_pytorch as smp
    kw = dict(encoder_weights="imagenet", in_channels=3, classes=NUM_CLASSES)
    return {
        "deeplabv3"  : lambda: smp.DeepLabV3Plus("resnet50", **kw),
        "unet_effnet": lambda: smp.Unet("efficientnet-b4", **kw),
        "unet_resnet": lambda: smp.Unet("resnet101", **kw),
    }[name]()


def archive_other_run(out_dir, last, epochs):
    """Kalau checkpoint berasal dari training dengan jumlah epoch lain (mis. uji
    1 epoch), pindahkan ke outputs_archive/. Kembalikan checkpoint yang cocok."""
    if not last.exists():
        return None
    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    old  = (ckpt.get("config") or ckpt.get("train_args") or {}).get("epochs")
    if old == epochs:
        return ckpt
    dst = out_dir.parent.parent / "outputs_archive" / f"{out_dir.name}_{old}epoch_{time.strftime('%Y%m%d_%H%M%S')}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(out_dir), str(dst))
    print(f"Checkpoint lama ({old} epoch) dipindah ke {dst}; mulai dari awal.")
    return None


def train_torch(name, args, outputs):
    from train.trainer import Trainer
    random.seed(args.seed); np.random.seed(args.seed)
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    workers = args.workers if args.workers is not None else min(8, os.cpu_count() or 2)
    loaders = build_dataloaders(args.data_root, 512, BATCH, workers,
                                pin_memory=torch.cuda.is_available())
    if args.smoke:
        loaders = [torch.utils.data.DataLoader(
            torch.utils.data.Subset(l.dataset, range(min(n, len(l.dataset)))), BATCH,
            shuffle=(i == 0), num_workers=workers, drop_last=False)
            for i, (l, n) in enumerate(zip(loaders, (64, 32, 32)))]
    config = dict(
        model_name=name, epochs=args.epochs, lr=1e-4, weight_decay=1e-4, loss_alpha=0.5,
        use_focal=False, scheduler="cosine", warmup_epochs=3, patience=10,
        use_amp=torch.cuda.is_available(), num_classes=NUM_CLASSES, task="multilabel",
        img_size=512, batch_size=BATCH, seed=args.seed, output_dir=str(outputs),
        use_wandb=args.wandb, wandb_project="bridge-benchmark-cv", wandb_artifact=False)
    last = outputs / name / "last_checkpoint.pth"
    ckpt = archive_other_run(outputs / name, last, args.epochs)
    trainer = Trainer(build_model(name), loaders[0], loaders[1], config,
                      "cuda" if torch.cuda.is_available() else "cpu")
    start = trainer.load_checkpoint(str(last)) if ckpt else 1
    print(f"{'LANJUT dari' if ckpt else 'MULAI dari'} epoch {start}", flush=True)
    trainer.fit(start_epoch=start)
    return config


def train_yolo(name, args, outputs):
    from ultralytics import YOLO
    data = build_yolo_dataset(args.data_root, LOCAL_CACHE, ALL_CLASSES, 512)
    cfg = dict(
        data=str(data), epochs=args.epochs, imgsz=512, batch=BATCH, optimizer="AdamW",
        lr0=1e-4, lrf=0.01, warmup_epochs=3,
        warmup_bias_lr=0.0,   # bawaan 0.1 terlalu besar untuk AdamW
        patience=10, project=str(outputs.resolve()), name=name, exist_ok=True,
        seed=args.seed, amp=True, overlap_mask=False,   # mask bertumpuk jangan dipotong
        device=0 if torch.cuda.is_available() else "cpu",
        workers=args.workers if args.workers is not None else min(8, os.cpu_count() or 2),
        fraction=args.smoke_fraction if args.smoke else 1.0)
    last = outputs / name / "weights" / "last.pt"
    ckpt = archive_other_run(outputs / name, last, args.epochs)
    if ckpt is None:
        print("MULAI dari epoch 1", flush=True)
        YOLO(args.yolo_weights or YOLO_WEIGHTS[arch_of(name)]).train(**cfg)
    elif ckpt.get("epoch", -1) < 0:   # Ultralytics menandai training selesai dengan -1
        print("Training sudah selesai di sesi sebelumnya; langsung evaluasi.")
    else:
        used = ckpt["train_args"].get("warmup_bias_lr")
        if used != 0.0:
            print(f"[PERHATIAN] run ini dimulai dengan warmup_bias_lr={used}, bukan 0.0")
        print(f"LANJUT dari epoch {ckpt['epoch'] + 2}", flush=True)
        YOLO(str(last)).train(resume=True)
    return cfg


def start_wandb():
    """Login memakai wandb-key.cfg (baris ke-2). Gagal login tidak menghentikan training."""
    try:
        import wandb
        key = Path("wandb-key.cfg").read_text().strip().splitlines()[1].strip()
        return bool(wandb.login(key=key))
    except Exception as e:
        print(f"[WandB] dimatikan: {type(e).__name__}")
        return False


def log_wandb(name, summary, outputs):
    import wandb
    if wandb.run is None:
        id_file = outputs / name / "wandb_run_id.txt"
        if not id_file.exists():
            id_file.write_text(uuid.uuid4().hex[:8])
        wandb.init(project="bridge-benchmark-cv", name=name, id=id_file.read_text().strip(),
                   resume="allow")
    log = {f"test/{k}": summary[f"test_{v}"] for k, v in
           (("mIoU", "miou"), ("mF1", "f1"), ("false_alarm", "false_alarm"))}
    log |= {"test/fps": summary["fps"], "test/params_M": summary["params_m"]}
    log |= {f"test/iou/{c}": v for c, v in summary["test_per_class_iou"].items()}
    log |= {f"robustness/{c}": v for c, v in summary["robustness"].items()}
    log["test/predictions_figure"] = wandb.Image(str(outputs / "figures" / f"{name}_predictions.png"))
    wandb.log(log)
    wandb.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=TORCH_MODELS + list(YOLO_WEIGHTS))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42,
                    help="42 = run pertama (outputs/<model>/); seed lain -> outputs/<model>_s<seed>/")
    ap.add_argument("--smoke", action="store_true", help="uji cepat seluruh alur")
    ap.add_argument("--smoke-fraction", type=float, default=0.02)
    ap.add_argument("--data-root", default="data/dacl10k")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--yolo-weights", default=None)
    ap.add_argument("--no-wandb", dest="wandb", action="store_false")
    args = ap.parse_args()

    if on_colab_drive(args.data_root):
        n = cache_missing(args.data_root)
        if n and torch.cuda.is_available():
            raise SystemExit(f"\nBERHENTI: {n} gambar belum ada di cache. Jalankan dulu "
                             f"colab_1_siapkan_data.ipynb dengan runtime CPU.")
    outputs = Path(args.outputs)
    if args.smoke:
        args.epochs, args.wandb = 1, False
        outputs = Path(tempfile.mkdtemp(prefix="uji_"))
        print(f"UJI CEPAT: 1 epoch, sebagian kecil data, hasil di {outputs} (bukan di Drive)")
    if args.wandb:
        args.wandb = start_wandb()

    name = run_name(args.model, args.seed)
    print(f"Run: {name} (seed {args.seed})", flush=True)
    t0 = time.time()
    config = (train_yolo if name.startswith("yolo") else train_torch)(name, args, outputs)
    from eval.evaluate_internal import evaluate
    summary = evaluate(name, outputs, args.data_root, config, limit=32 if args.smoke else 0)
    if args.wandb:
        try:
            log_wandb(name, summary, outputs)
        except Exception as e:
            print(f"[WandB] hasil test gagal dikirim ({type(e).__name__}); file lokal tetap ada.")
    print(f"\n{'UJI CEPAT LULUS' if args.smoke else 'SELESAI'}: {name} "
          f"({(time.time() - t0) / 60:.0f} menit)")


if __name__ == "__main__":
    main()
