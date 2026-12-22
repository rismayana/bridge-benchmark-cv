"""
measure_fps.py
==============
Ukur ulang kecepatan keempat model di SATU GPU yang sama, supaya FPS bisa
dibandingkan. FPS di final_summary.json diukur di GPU masing-masing sesi
training (L4, T4, dst.) sehingga tidak setara.

Cara ukur sama dengan evaluate_internal._fps: batch 1, gambar 512x512,
sampai menjadi mask biner (YOLO termasuk NMS dan penggabungan instance),
presisi float32, dengan sinkronisasi GPU.

Agar adil:
- 8 gambar test DACL10k yang sama untuk semua model, dipakai bergiliran.
- Model diukur bergantian dalam beberapa putaran (bukan satu model sampai
  habis), sehingga perubahan suhu atau clock GPU terbagi rata.
- Dilaporkan median dan rentang antar putaran.

Output: outputs/results/fps_same_gpu.csv (dibaca eval/merge_results.py)

Usage (Colab, runtime GPU):
    python eval/measure_fps.py
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from datasets.dacl10k_loader import NUM_CLASSES, Dacl10kDataset, get_val_transforms
from eval.external_test import TorchScorer, YoloScorer, checkpoint_path
from eval.yolo_semantic import predict_multilabel

MODELS = ["segformer", "deeplabv3", "unet_effnet", "yolov11"]


def make_runner(scorer):
    if isinstance(scorer, YoloScorer):
        return lambda img: predict_multilabel(scorer.yolo, img, NUM_CLASSES,
                                              conf=scorer.default_threshold)
    return lambda img: scorer(img) > scorer.default_threshold


def time_round(run, images, n):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(n):
        run(images[i % len(images)])
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--data-root", default="data/dacl10k")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=200, help="gambar per putaran")
    ap.add_argument("--warmup", type=int, default=30)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("Butuh runtime GPU.")
    device = "cuda"
    gpu = torch.cuda.get_device_name(0)
    torch.backends.cudnn.benchmark = False

    ds = Dacl10kDataset(args.data_root, "test", transform=get_val_transforms(512))
    batch = next(iter(DataLoader(Subset(ds, range(8)), batch_size=8)))
    images = [batch["image"][i:i + 1].to(device) for i in range(8)]

    runners, params = {}, {}
    for name in args.models:
        path = checkpoint_path(Path(args.outputs), name)
        scorer = (YoloScorer if name.startswith("yolo") else TorchScorer)(name, path, device)
        net = scorer.yolo.model if name.startswith("yolo") else scorer.model
        params[name] = sum(p.numel() for p in net.parameters()) / 1e6
        runners[name] = make_runner(scorer)
        with torch.no_grad():
            for i in range(args.warmup):
                runners[name](images[i % 8])
        print(f"  siap: {name} ({params[name]:.1f} jt parameter)", flush=True)

    times = {n: [] for n in runners}
    with torch.no_grad():
        for r in range(args.rounds):
            order = list(runners) if r % 2 == 0 else list(runners)[::-1]
            for name in order:
                times[name].append(time_round(runners[name], images, args.iters))
            print(f"  putaran {r + 1}/{args.rounds} selesai", flush=True)

    rows = []
    for name, t in times.items():
        t = np.array(t) * 1000
        rows.append({"model": name, "gpu": gpu,
                     "latency_ms": float(np.median(t)),
                     "latency_ms_min": float(t.min()), "latency_ms_max": float(t.max()),
                     "fps": float(1000 / np.median(t)), "params_m": params[name],
                     "rounds": args.rounds, "iters": args.iters,
                     "torch": torch.__version__})
    df = pd.DataFrame(rows).sort_values("fps", ascending=False)
    out = Path(args.outputs) / "results" / "fps_same_gpu.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    print(f"\n=== FPS di satu GPU: {gpu} (batch 1, 512x512, float32) ===")
    for r in df.itertuples():
        print(f"  {r.model:12s} {r.fps:6.1f} FPS   {r.latency_ms:6.2f} ms "
              f"(rentang {r.latency_ms_min:.2f}-{r.latency_ms_max:.2f})   {r.params_m:.1f} jt param")
    print(f"\nTersimpan: {out}")


if __name__ == "__main__":
    main()
