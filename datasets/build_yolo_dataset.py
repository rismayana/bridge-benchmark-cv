"""
build_yolo_dataset.py
=====================
Konversi dacl10k -> format YOLO-seg MEMAKAI manifest_{train,val,test}.csv,
sehingga YOLO dilatih & diuji pada split yang sama persis dengan 4 model
PyTorch. (Versi lama membaca folder train/val/test asli: sebagian besar
gambar test manifest ikut terlatih = kebocoran data.)

Gambar di-resize langsung ke img_size x img_size (tanpa letterbox), sama
dengan A.Resize di dacl10k_loader, supaya geometri input saat training
YOLO sama dengan saat evaluasi. Koordinat polygon ternormalisasi, jadi
tidak terpengaruh resize.

Output sebaiknya di disk lokal Colab (mis. /content/dacl10k_yolo), bukan di
Drive: tidak memicu sync ribuan file, dan dua notebook YOLO tidak menulis ke
folder yang sama.
"""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

SPLITS = ("train", "val", "test")


def _read_manifest(data_root: Path, split: str) -> list:
    path = data_root / f"manifest_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} tidak ada. Jalankan datasets/build_split.py (akun master).")
    with open(path, "r", encoding="utf-8", newline="") as f:
        return [(r["image_id"], r["source_split"]) for r in csv.DictReader(f)]


def _label_lines(ann: dict, class_to_idx: dict) -> list:
    h, w = ann["size"]["height"], ann["size"]["width"]
    lines = []
    for obj in ann.get("objects", []):
        cls = obj.get("classTitle", "")
        ext = obj.get("points", {}).get("exterior", [])
        if cls not in class_to_idx or len(ext) < 3:
            continue
        pts = []
        for px, py in ext:
            pts.append(f"{min(1.0, max(0.0, px / w)):.6f}")
            pts.append(f"{min(1.0, max(0.0, py / h)):.6f}")
        lines.append(f"{class_to_idx[cls]} " + " ".join(pts))
    return lines


def _convert_one(job) -> None:
    img_src, ann_src, img_dst, lbl_dst, class_to_idx, img_size = job
    if img_dst.exists() and lbl_dst.exists():
        return
    # imdecode/imencode: aman untuk path non-ASCII di semua OS.
    # IGNORE_ORIENTATION: samakan dengan ukuran piksel mentah di anotasi.
    img = cv2.imdecode(np.fromfile(str(img_src), dtype=np.uint8),
                       cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise ValueError(f"Gambar tidak terbaca: {img_src}")
    with open(ann_src, "r", encoding="utf-8") as f:
        lines = _label_lines(json.load(f), class_to_idx)
    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError(f"Gagal encode: {img_src}")
    buf.tofile(str(img_dst))
    # Label ditulis terakhir = penanda gambar ini selesai.
    lbl_dst.write_text("\n".join(lines), encoding="utf-8")


def build_yolo_dataset(data_root, out_root, class_names, img_size=512,
                       workers=16, limit=None) -> Path:
    """Bangun dataset YOLO dari manifest; kembalikan path dacl10k.yaml.
    Aman diulang: file yang sudah jadi dilewati. `limit` hanya untuk tes."""
    data_root, out_root = Path(data_root), Path(out_root)
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    manifests = {s: _read_manifest(data_root, s) for s in SPLITS}
    ids = {s: {i for i, _ in m} for s, m in manifests.items()}
    if ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]:
        raise ValueError("Manifest saling tumpang tindih: ada kebocoran antar split.")

    for split, rows in manifests.items():
        rows = rows[:limit] if limit else rows
        img_dir, lbl_dir = out_root / "images" / split, out_root / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        expected = {Path(i).stem for i, _ in rows}
        extra = {p.stem for p in img_dir.glob("*.jpg")} - expected
        if extra:
            raise ValueError(
                f"{img_dir} berisi {len(extra)} gambar di luar manifest. "
                f"Pakai folder output baru.")

        jobs = [(data_root / src / "img" / image_id,
                 data_root / src / "ann" / f"{image_id}.json",
                 img_dir / f"{Path(image_id).stem}.jpg",
                 lbl_dir / f"{Path(image_id).stem}.txt",
                 class_to_idx, img_size) for image_id, src in rows]
        with ThreadPoolExecutor(workers) as ex:
            for n, _ in enumerate(ex.map(_convert_one, jobs), 1):
                if n % 500 == 0:
                    print(f"  [{split}] {n}/{len(jobs)}")
        print(f"  [{split}] selesai: {len(jobs)} gambar")

    yaml_path = out_root / "dacl10k.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump({"path": str(out_root.resolve()),
                   "train": "images/train", "val": "images/val",
                   "test": "images/test",
                   "nc": len(class_names), "names": list(class_names)},
                  f, default_flow_style=False, allow_unicode=True)
    return yaml_path
