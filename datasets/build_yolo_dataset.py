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

Cache
-----
Membaca ribuan file kecil dari Drive sangat lambat, dan /content hilang saat
runtime terputus. Karena itu hasilnya juga disimpan sebagai beberapa zip di
Drive (data/dacl10k_cache/, satu zip tiap SAVE_EVERY gambar). Sesi berikutnya
cukup mengambil zip itu; kalau terputus di tengah, yang sudah tersimpan tidak
diulang. Cache yang sama dipakai dacl10k_loader.py untuk model PyTorch, jadi
semua model melihat piksel masukan yang sama (512x512, JPEG kualitas 95).
"""

import csv
import json
import os
import shutil
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

SPLITS = ("train", "val", "test")

CACHE_SIZE  = 512     # cache hanya untuk resolusi ini
SAVE_EVERY  = 1000    # gambar per zip
LOCAL_CACHE = Path(os.environ.get("DACL10K_LOCAL", "/content/dacl10k_yolo"))


def on_colab_drive(data_root) -> bool:
    """True kalau data dibaca dari Google Drive yang di-mount di Colab."""
    return str(Path(data_root).resolve()).startswith("/content/drive/")


def ensure_cache(data_root, class_names):
    """Siapkan cache lokal untuk model PyTorch. Di luar Colab tidak berbuat apa-apa."""
    if on_colab_drive(data_root):
        build_yolo_dataset(data_root, LOCAL_CACHE, class_names, CACHE_SIZE)


def cache_missing(data_root) -> int:
    """Jumlah gambar yang belum ada di cache (lokal maupun zip di Drive)."""
    data_root, have = Path(data_root), {"images": set(), "ann": set()}
    for kind in have:
        have[kind] |= {p.stem for p in (LOCAL_CACHE / kind).glob("*/*") if p.suffix != ".tmp"}
    zips = list((data_root.parent / "dacl10k_cache").glob("part_*.zip"))
    for z in zips + [data_root.parent / "dacl10k_yolo.zip"]:
        try:
            with zipfile.ZipFile(z) as f:
                for n in f.namelist():
                    parts = n.split("/")
                    if len(parts) == 4 and parts[1] in have and parts[3]:
                        have[parts[1]].add(Path(parts[3]).stem)
        except (zipfile.BadZipFile, OSError):
            continue
    want = {Path(i).stem for s in SPLITS for i, _ in _read_manifest(data_root, s)}
    return len(want - (have["images"] & have["ann"]))


def _restore(drive_dir: Path, out_root: Path) -> None:
    """Ambil zip cache dari Drive ke disk lokal."""
    zips = sorted(drive_dir.glob("part_*.zip"))
    manual = drive_dir.parent / "dacl10k_yolo.zip"   # zip yang disimpan manual
    if manual.exists():
        zips.insert(0, manual)
    for n, z in enumerate(zips, 1):
        t0, tmp = time.time(), out_root.parent / f"_restore_{uuid.uuid4().hex[:8]}.zip"
        try:
            shutil.copyfile(z, tmp)
            with zipfile.ZipFile(tmp) as f:
                f.extractall(out_root.parent)
            print(f"  [cache] {n}/{len(zips)} {z.name} diambil ({time.time() - t0:.0f} dtk)")
        except (zipfile.BadZipFile, OSError) as e:
            print(f"  [cache] {z.name} dilewati, rusak atau belum lengkap: {e}")
        finally:
            tmp.unlink(missing_ok=True)


def _save(files: list, drive_dir: Path, out_root: Path) -> None:
    """Simpan file yang baru dibuat sebagai satu zip di Drive."""
    drive_dir.mkdir(parents=True, exist_ok=True)
    name = f"part_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.zip"
    tmp  = out_root.parent / f"_save_{name}"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, Path(out_root.name) / p.relative_to(out_root),
                    zipfile.ZIP_STORED if p.suffix == ".jpg" else None)
    # Salin dengan nama sementara, supaya zip setengah jadi tidak terbaca sebagai cache.
    shutil.copyfile(tmp, drive_dir / (name + ".tmp"))
    (drive_dir / (name + ".tmp")).rename(drive_dir / name)
    tmp.unlink()
    print(f"  [cache] tersimpan di Drive: {name}")


def _write(path: Path, data: bytes) -> Path:
    """Tulis atomik: file yang ada pasti utuh."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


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


def _convert_one(job) -> list:
    """Buat file yang belum ada; kembalikan daftar file yang baru ditulis."""
    img_src, ann_src, img_dst, lbl_dst, ann_dst, class_to_idx, img_size = job
    new = []
    if ann_dst.exists():
        raw = ann_dst.read_bytes()
    else:
        raw = ann_src.read_bytes()
        new.append(_write(ann_dst, raw))
    if img_dst.exists() and lbl_dst.exists():
        return new
    # imdecode/imencode: aman untuk path non-ASCII di semua OS.
    # IGNORE_ORIENTATION: samakan dengan ukuran piksel mentah di anotasi.
    img = cv2.imdecode(np.fromfile(str(img_src), dtype=np.uint8),
                       cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise ValueError(f"Gambar tidak terbaca: {img_src}")
    lines = _label_lines(json.loads(raw), class_to_idx)
    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError(f"Gagal encode: {img_src}")
    new.append(_write(img_dst, buf.tobytes()))
    # Label ditulis terakhir = penanda gambar ini selesai.
    new.append(_write(lbl_dst, "\n".join(lines).encode("utf-8")))
    return new


def build_yolo_dataset(data_root, out_root, class_names, img_size=512,
                       workers=16, limit=None, drive_cache=None) -> Path:
    """Bangun dataset YOLO dari manifest; kembalikan path dacl10k.yaml.
    Aman diulang: file yang sudah jadi dilewati. `limit` hanya untuk tes.
    drive_cache: folder zip cache; otomatis data/dacl10k_cache di Colab."""
    data_root, out_root = Path(data_root), Path(out_root)
    if drive_cache is None and on_colab_drive(data_root) and img_size == CACHE_SIZE:
        drive_cache = data_root.parent / "dacl10k_cache"
    drive_cache = Path(drive_cache) if drive_cache else None
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    manifests = {s: _read_manifest(data_root, s) for s in SPLITS}
    ids = {s: {i for i, _ in m} for s, m in manifests.items()}
    if ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]:
        raise ValueError("Manifest saling tumpang tindih: ada kebocoran antar split.")

    def missing():
        return any(not (out_root / d / s / (Path(i).stem + ext)).exists()
                   for s, m in manifests.items() for i, _ in (m[:limit] if limit else m)
                   for d, ext in (("images", ".jpg"), ("labels", ".txt"), ("ann", ".json")))

    out_root.mkdir(parents=True, exist_ok=True)
    if drive_cache and missing():
        _restore(drive_cache, out_root)

    for split, rows in manifests.items():
        rows = rows[:limit] if limit else rows
        img_dir, lbl_dir, ann_dir = (out_root / d / split for d in ("images", "labels", "ann"))
        for d in (img_dir, lbl_dir, ann_dir):
            d.mkdir(parents=True, exist_ok=True)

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
                 ann_dir / f"{Path(image_id).stem}.json",
                 class_to_idx, img_size) for image_id, src in rows]
        for start in range(0, len(jobs), SAVE_EVERY):
            new = []
            with ThreadPoolExecutor(workers) as ex:
                for n, files in enumerate(ex.map(_convert_one, jobs[start:start + SAVE_EVERY]),
                                          start + 1):
                    new += files
                    if new and n % 250 == 0:
                        print(f"  [{split}] {n}/{len(jobs)}", flush=True)
            if new and drive_cache:
                _save(new, drive_cache, out_root)
        print(f"  [{split}] selesai: {len(jobs)} gambar")

    yaml_path = out_root / "dacl10k.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump({"path": str(out_root.resolve()),
                   "train": "images/train", "val": "images/val",
                   "test": "images/test",
                   "nc": len(class_names), "names": list(class_names)},
                  f, default_flow_style=False, allow_unicode=True)
    return yaml_path
