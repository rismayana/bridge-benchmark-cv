"""
robustness_levels.py
====================
Uji ketahanan multi-tingkat pada test DACL10k (791 gambar): 6 jenis gangguan x
5 tingkat + gambar bersih, untuk semua run (model x seed), TANPA pelatihan ulang.

Gangguan (dipilih karena terjadi pada foto inspeksi dan video drone):
  gaussian_blur  : fokus meleset          sigma 1, 2, 3, 4, 6 piksel
  motion_blur    : guncangan/gerak drone  panjang 5, 9, 15, 21, 31 piksel, sudut acak
  gaussian_noise : sensor, cahaya kurang  sd 8, 12, 18, 26, 38 (skala 0-255)
  low_light      : bawah dek jembatan     kecerahan x0.65, 0.5, 0.38, 0.28, 0.2
  jpeg           : kompresi video/kirim   kualitas 50, 30, 20, 12, 7
  haze           : kabut/udara lembap     transmisi 0.8, 0.65, 0.5, 0.4, 0.3

Gangguan diterapkan setelah gambar diubah ke 512x512 (sama dengan uji ketahanan
sebelumnya). Uji lama setara kira-kira tingkat 1-2: blur kernel 7-11 (sigma
1.4-2.0) dan noise varians 80-150 (sd 9-12).

Acak tetapi sama untuk semua model: bilangan acak tiap gambar diturunkan dari isi
gambar dan jenis gangguan, sehingga semua model, seed, dan worker melihat gambar
rusak yang identik, dan hasilnya sama kalau dijalankan ulang. Pola acaknya sama
di kelima tingkat; hanya kekuatannya yang naik.

Ambang default (0.5 PyTorch / conf 0.25 YOLO), sama dengan hasil ketahanan utama.

Hasil (jumlah piksel TP/FP/FN per gambar per kelas, untuk bootstrap):
  outputs/robustness_levels/partial/<kondisi>.npz   satu file per kondisi
  outputs/robustness_levels/meta.json
Kondisi yang sudah selesai dilewati, jadi kalau runtime putus cukup jalankan ulang.
Statistik: eval/robustness_stats.py.

Usage (Colab, dari folder project):
    python eval/robustness_levels.py --limit 16           # uji cepat
    python eval/robustness_levels.py                      # semua run yang ada
    python eval/robustness_levels.py --example            # gambar contoh gangguan
"""

import argparse
import json
import sys
import zlib
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch


def save_npz_atomic(path, **arrays):
    """Tulis ke file sementara lalu ganti nama, supaya runtime yang putus saat
    menulis tidak meninggalkan file .npz setengah jadi."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **arrays)
    tmp.replace(path)


def load_npz_safe(path):
    """Baca .npz; file yang rusak (misalnya sisa versi lama) dianggap belum ada."""
    try:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    except Exception as e:  # noqa: BLE001
        print(f"[PERINGATAN] {Path(path).name} rusak ({e}); dikerjakan ulang")
        return None


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MODELS = ["segformer", "deeplabv3", "unet_effnet", "yolov11"]
SEEDS = [42, 123, 456]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)

LEVELS = {
    "gaussian_blur":  [1, 2, 3, 4, 6],
    "motion_blur":    [5, 9, 15, 21, 31],
    "gaussian_noise": [8, 12, 18, 26, 38],
    "low_light":      [0.65, 0.5, 0.38, 0.28, 0.2],
    "jpeg":           [50, 30, 20, 12, 7],
    "haze":           [0.8, 0.65, 0.5, 0.4, 0.3],
}
CORRUPTIONS = list(LEVELS)


def conditions():
    """[(nama_kondisi, gangguan, tingkat)], tingkat 0 = bersih."""
    return [("clean", "clean", 0)] + [(f"{c}_{s}", c, s) for c in CORRUPTIONS
                                      for s in range(1, 6)]


# ───────────────────────── gangguan (uint8 RGB HxWx3) ─────────────────────────

def _rng(img, name):
    key = zlib.crc32(np.ascontiguousarray(img[::8, ::8]).tobytes())
    return np.random.default_rng([key, zlib.crc32(name.encode())])


def corrupt(img, corruption, level, key_img=None):
    """key_img: gambar asal untuk kunci acak (dipakai gangguan gabungan supaya
    pola acaknya sama dengan gangguan tunggal); default = img."""
    if corruption == "clean" or level == 0:
        return img
    p = LEVELS[corruption][level - 1]
    # Pola acak (arah gerak, arah kabut, pola noise) sama untuk semua tingkat:
    # yang berubah hanya kekuatannya, sehingga tingkat naik = lebih berat.
    rng = _rng(img if key_img is None else key_img, corruption)
    x = img.astype(np.float32)
    if corruption == "gaussian_blur":
        out = cv2.GaussianBlur(img, (0, 0), p)
    elif corruption == "motion_blur":
        k = np.zeros((p, p), np.float32)
        k[p // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D(((p - 1) / 2, (p - 1) / 2), rng.uniform(0, 180), 1.0)
        k = cv2.warpAffine(k, rot, (p, p))
        out = cv2.filter2D(img, -1, k / max(k.sum(), 1e-6), borderType=cv2.BORDER_REFLECT)
    elif corruption == "gaussian_noise":
        out = x + rng.normal(0.0, p, x.shape)
    elif corruption == "low_light":
        out = x * p
    elif corruption == "jpeg":
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, int(p)])
        out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    elif corruption == "haze":
        h = img.shape[0]
        g = np.linspace(0.0, 1.0, h, dtype=np.float32)
        if rng.random() < 0.5:
            g = g[::-1]
        t = np.clip(p * (1.15 - 0.3 * g), 0.05, 1.0)[:, None, None]
        air = rng.uniform(0.75, 0.9) * 255.0
        out = x * t + air * (1.0 - t)
    else:
        raise ValueError(corruption)
    return np.clip(out, 0, 255).astype(np.uint8)


class CorruptTransform:
    """Pengganti transform albumentations di Dacl10kDataset: resize (sudah
    dilakukan dataset), gangguan, normalisasi, tensor.
    steps: daftar (gangguan, tingkat) yang diterapkan berurutan (gangguan gabungan)."""

    def __init__(self, corruption=None, level=0, size=512, steps=None):
        self.steps = steps if steps is not None else [(corruption, level)]
        self.size = size

    def __call__(self, image, mask):
        if image.shape[:2] != (self.size, self.size):
            image = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        key = image
        for c, s in self.steps:
            image = corrupt(image, c, s, key_img=key)
        x = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return {"image": torch.from_numpy(x.transpose(2, 0, 1).copy()), "mask": mask}


# ───────────────────────── contoh gambar ─────────────────────────

def example_figure(data_root, out_path, index=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from datasets.dacl10k_loader import Dacl10kDataset
    ds = Dacl10kDataset(data_root, "test", transform=lambda image, mask: {"image": image,
                                                                         "mask": mask})
    img = ds[index]["image"]
    fig, ax = plt.subplots(len(CORRUPTIONS), 6, figsize=(15, 2.6 * len(CORRUPTIONS)))
    for r, c in enumerate(CORRUPTIONS):
        for s in range(6):
            ax[r, s].imshow(corrupt(img, c, s))
            ax[r, s].set_xticks([]); ax[r, s].set_yticks([])
            if r == 0:
                ax[r, s].set_title("bersih" if s == 0 else f"tingkat {s}")
        ax[r, 0].set_ylabel(c)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"Contoh tersimpan: {out_path} ({ds.samples[index]['image_id']})")


# ───────────────────────── inferensi ─────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--corruptions", nargs="+", default=CORRUPTIONS, choices=CORRUPTIONS)
    ap.add_argument("--data-root", default="data/dacl10k")
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="uji cepat: N gambar")
    ap.add_argument("--example", action="store_true", help="hanya buat gambar contoh")
    args = ap.parse_args()

    out = Path(args.outputs) / ("robustness_levels_quicktest" if args.limit
                                else "robustness_levels")
    if args.example:
        from datasets.build_yolo_dataset import ensure_cache
        from datasets.dacl10k_loader import ALL_CLASSES
        ensure_cache(args.data_root, ALL_CLASSES)
        example_figure(args.data_root, Path(args.outputs) / "robustness_levels" /
                       "contoh_gangguan.png")
        return

    conds = [(cond, [(c, s)]) for cond, c, s in conditions()
             if c == "clean" or c in args.corruptions]
    run_conditions(args, out, conds, {"levels": LEVELS})


def run_conditions(args, out, conds, meta_extra):
    """conds: [(nama_kondisi, [(gangguan, tingkat), ...])]. Menyimpan TP/FP/FN per
    gambar per kelas ke out/partial/<nama>.npz; kondisi yang lengkap dilewati."""
    from torch.utils.data import DataLoader, Subset
    from tqdm import tqdm
    from datasets.build_yolo_dataset import ensure_cache
    from datasets.dacl10k_loader import ALL_CLASSES, NUM_CLASSES, Dacl10kDataset
    from eval.external_test import TorchScorer, YoloScorer, checkpoint_path, run_name

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ensure_cache(args.data_root, ALL_CLASSES)
    part = out / "partial"
    part.mkdir(parents=True, exist_ok=True)

    runs, missing = [], []
    for s in args.seeds:
        for m in args.models:
            name = run_name(m, s)
            (runs if checkpoint_path(args.outputs, name).exists() else missing).append(name)
    if missing:
        print(f"[LEWATI] checkpoint belum ada: {missing}")
    if not runs:
        sys.exit("Tidak ada checkpoint.")

    # Kondisi yang sudah lengkap untuk semua run ini dilewati
    todo = []
    for cond, steps in conds:
        f = part / f"{cond}.npz"
        z = load_npz_safe(f) if f.exists() else None
        if z is not None and set(runs) <= set(z["runs"].tolist()):
            continue
        todo.append((cond, steps))
    print(f"Run: {runs}\nKondisi yang dikerjakan: {len(todo)} dari {len(conds)}")
    if not todo:
        print("Semua kondisi sudah selesai.")
        return

    scorers = {}
    for name in runs:
        cls = YoloScorer if name.startswith("yolo") else TorchScorer
        scorers[name] = cls(name, checkpoint_path(args.outputs, name), device)
        print(f"  dimuat: {name} (ambang {scorers[name].default_threshold})")

    ids = None
    for cond, steps in todo:
        ds = Dacl10kDataset(args.data_root, "test", transform=CorruptTransform(steps=steps))
        if args.limit:
            ds = Subset(ds, range(min(args.limit, len(ds))))
        loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers)
        acc = {n: {"tp": [], "fp": [], "fn": [], "unl": [], "flag": []} for n in runs}
        img_ids = []
        for b in tqdm(loader, desc=f"{cond:<17}", mininterval=20):
            x = b["image"].to(device)
            t = b["mask"].to(device).bool()
            unl = ~t.any(1)
            img_ids += list(b["image_id"])
            for n, sc in scorers.items():
                p = sc(x) > sc.default_threshold
                a = acc[n]
                a["tp"].append((p & t).sum((2, 3)).cpu())
                a["fp"].append((p & ~t).sum((2, 3)).cpu())
                a["fn"].append((~p & t).sum((2, 3)).cpu())
                a["unl"].append(unl.sum((1, 2)).cpu())
                a["flag"].append((p.any(1) & unl).sum((1, 2)).cpu())
        if ids is None:
            ids = img_ids
        elif img_ids != ids:
            raise RuntimeError("Urutan gambar berubah antar kondisi")
        stack = lambda k: np.stack([torch.cat(acc[n][k]).numpy() for n in runs]).astype(np.int32)
        save_npz_atomic(part / f"{cond}.npz", runs=np.array(runs), image_ids=np.array(ids),
                            classes=np.array(ALL_CLASSES), tp=stack("tp"), fp=stack("fp"),
                            fn=stack("fn"), unlabeled=stack("unl"), flagged=stack("flag"))
        tp, fp, fn = stack("tp").sum(1), stack("fp").sum(1), stack("fn").sum(1)
        miou = (tp / np.maximum(tp + fp + fn, 1)).mean(1)
        print("   " + "  ".join(f"{n}={v:.3f}" for n, v in zip(runs, miou)))

    meta = {"runs": runs, **meta_extra, "n_images": len(ids), "limit": args.limit,
            "thresholds": {n: sc.default_threshold for n, sc in scorers.items()},
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "time": datetime.now().isoformat(timespec="seconds")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSelesai. Hasil di {out}/")


if __name__ == "__main__":
    main()
