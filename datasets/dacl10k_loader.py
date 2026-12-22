"""
dacl10k_loader.py  (Supervisely format — Dataset Ninja)
========================================================
DataLoader untuk dacl10k yang didownload via datasetninja.com
Format: Supervisely (bukan COCO)

Struktur folder yang diharapkan:
    data/dacl10k/
    ├── meta.json          ← class definitions
    ├── train/
    │   ├── ann/           ← 1 JSON per gambar (nama: img.jpg.json)
    │   └── img/           ← file gambar
    ├── val/
    │   ├── ann/
    │   └── img/
    └── test/
        ├── ann/
        └── img/

19 kelas total (13 damage + 6 komponen), sesuai meta.json
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Optional, Callable, Tuple, List

import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ─────────────────────────────────────────────
#  KONSTANTA KELAS (sesuai meta.json)
# ─────────────────────────────────────────────

# 13 kelas damage
DAMAGE_CLASSES = [
    "crack",                      # 0
    "alligator crack",            # 1
    "efflorescence",              # 2
    "exposed rebars",             # 3
    "graffiti",                   # 4
    "hollowareas",                # 5
    "joint tape",                 # 6
    "restformwork",               # 7
    "rockpocket",                 # 8
    "rust",                       # 9
    "spalling",                   # 10
    "washouts/concrete corrosion",# 11
    "weathering",                 # 12
    "wetspot",                    # 13
    "cavity",                     # 14
]

# 6 kelas komponen/objek jembatan
COMPONENT_CLASSES = [
    "bearing",                    # 15
    "drainage",                   # 16
    "expansion joint",            # 17
    "protective equipment",       # 18
]

# Semua kelas (urutan sesuai index training)
ALL_CLASSES = DAMAGE_CLASSES + COMPONENT_CLASSES

# Map nama kelas → index (dari meta.json, diurutkan alfabetis sesuai Dataset Ninja)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(ALL_CLASSES)}

# Map class_id Supervisely → index training kita
# (diambil dari meta.json)
SUPERVISELY_ID_TO_IDX = {
    6510463: CLASS_TO_IDX["alligator crack"],
    6510470: CLASS_TO_IDX["bearing"],
    6510460: CLASS_TO_IDX["cavity"],
    6510473: CLASS_TO_IDX["crack"],
    6510461: CLASS_TO_IDX["drainage"],
    6510462: CLASS_TO_IDX["efflorescence"],
    6510471: CLASS_TO_IDX["expansion joint"],
    6510469: CLASS_TO_IDX["exposed rebars"],
    6510466: CLASS_TO_IDX["graffiti"],
    6510472: CLASS_TO_IDX["hollowareas"],
    6510464: CLASS_TO_IDX["joint tape"],
    6510458: CLASS_TO_IDX["protective equipment"],
    6510467: CLASS_TO_IDX["restformwork"],
    6510475: CLASS_TO_IDX["rockpocket"],
    6510459: CLASS_TO_IDX["rust"],
    6510465: CLASS_TO_IDX["spalling"],
    6510474: CLASS_TO_IDX["washouts/concrete corrosion"],
    6510457: CLASS_TO_IDX["weathering"],
    6510468: CLASS_TO_IDX["wetspot"],
}

NUM_CLASSES  = len(ALL_CLASSES)   # 19


def _cache_module():
    """Muat build_yolo_dataset.py lewat path: nama paket `datasets` bisa
    tertutup oleh paket `datasets` milik HuggingFace di Colab."""
    import importlib.util
    path = Path(__file__).resolve().parent / "build_yolo_dataset.py"
    spec = importlib.util.spec_from_file_location("_dacl10k_cache", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ImageNet normalisasi
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ─────────────────────────────────────────────
#  TRANSFORMS
# ─────────────────────────────────────────────

def get_train_transforms(img_size: int = 512) -> A.Compose:
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.RandomRotate90(p=0.2),
        A.RandomBrightnessContrast(
            brightness_limit=0.3, contrast_limit=0.3, p=0.5),
        A.ColorJitter(
            brightness=0.2, contrast=0.2,
            saturation=0.2, hue=0.1, p=0.3),
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0)),
            A.ISONoise(),
        ], p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms(img_size: int = 512) -> A.Compose:
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_robust_transforms(
    img_size: int = 512,
    corruption: str = "blur"
) -> A.Compose:
    """Simulasi kondisi lapangan: blur | noise | brightness."""
    assert corruption in ("blur", "noise", "brightness")
    corruption_aug = {
        "blur"      : A.GaussianBlur(blur_limit=(7, 11), p=1.0),
        "noise"     : A.GaussNoise(var_limit=(80.0, 150.0), p=1.0),
        "brightness": A.RandomBrightnessContrast(
                        brightness_limit=(-0.5, 0.5),
                        contrast_limit=0.4, p=1.0),
    }[corruption]

    return A.Compose([
        A.Resize(img_size, img_size),
        corruption_aug,
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


# ─────────────────────────────────────────────
#  DATASET CLASS
# ─────────────────────────────────────────────

class Dacl10kDataset(Dataset):
    """
    PyTorch Dataset untuk dacl10k (Supervisely format dari Dataset Ninja).

    Target MULTI-LABEL: "mask" berukuran (19, H, W) bernilai 0/1. Satu piksel
    boleh punya beberapa kelas; piksel tanpa label bernilai 0 di semua kelas
    (contoh negatif, tidak diabaikan).

    Sejak TAHAP 2 (resplit 80:10:10 stratified multi-label), split
    train/val/test dibaca dari manifest (`manifest_{split}.csv` di
    root_dir) yang dihasilkan `datasets/build_split.py` — BUKAN dari
    folder train/val/test asli DACL10k secara langsung. Manifest hanya
    berisi daftar image_id + folder asal (`source_split`); file gambar/
    JSON tetap di lokasi fisik aslinya (folder `train/` atau `val/`
    lama), tidak direorganisasi. Ini menghindari sync storm Google
    Drive Desktop kalau ribuan file dipindah/disalin.

    Kalau manifest tidak ditemukan (mis. belum dijalankan
    `build_split.py`), otomatis fallback ke folder `root_dir/split/`
    langsung (perilaku lama) — berguna juga untuk mengakses folder
    `test/` ASLI DACL10k (official, tanpa label) lewat
    `use_manifest=False`.

    Args:
        root_dir     : path ke folder dacl10k/ (yang berisi meta.json)
        split        : "train" | "val" | "test"
        transform    : albumentations Compose object
        img_size     : ukuran input model
        debug        : jika True, hanya load 50 sampel pertama
        use_manifest : True (default) = baca manifest_{split}.csv kalau
                       ada. False = paksa baca folder root_dir/split/
                       langsung (dipakai untuk official unlabeled test).
    """

    def __init__(
        self,
        root_dir     : str,
        split        : str = "train",
        transform    : Optional[Callable] = None,
        img_size     : int = 512,
        debug        : bool = False,
        use_manifest : bool = True,
    ):
        assert split in ("train", "val", "test"), \
            "split harus: 'train', 'val', atau 'test'"

        self.root_dir = Path(root_dir)
        self.split    = split
        self.img_size = img_size
        self.debug    = debug

        self.transform = transform or (
            get_train_transforms(img_size) if split == "train"
            else get_val_transforms(img_size)
        )

        manifest_path = self.root_dir / f"manifest_{split}.csv"
        if use_manifest and manifest_path.exists():
            self.samples = self._load_samples_from_manifest(manifest_path)
        else:
            # Fallback (atau dipaksa via use_manifest=False): baca
            # folder root_dir/split/img + ann langsung.
            self.img_dir = self.root_dir / split / "img"
            self.ann_dir = self.root_dir / split / "ann"
            self._validate_dirs()
            self.samples = self._load_samples_from_folder()

        if self.debug:
            self.samples = self.samples[:50]

        print(f"[Dacl10kDataset] split={split} | "
              f"samples={len(self.samples)} | "
              f"img_size={img_size} | "
              f"num_classes={NUM_CLASSES}")

    def _validate_dirs(self):
        """Pastikan folder img/ dan ann/ ada."""
        if not self.img_dir.exists():
            raise FileNotFoundError(
                f"Folder gambar tidak ditemukan: {self.img_dir}\n"
                f"Struktur yang diharapkan: {self.root_dir}/{self.split}/img/"
            )
        if not self.ann_dir.exists():
            raise FileNotFoundError(
                f"Folder annotasi tidak ditemukan: {self.ann_dir}\n"
                f"Struktur yang diharapkan: {self.root_dir}/{self.split}/ann/"
            )

    def _load_samples_from_manifest(self, manifest_path: Path) -> List[dict]:
        """
        Baca manifest_{split}.csv (kolom: image_id, source_split, ...kelas).
        File gambar/JSON diambil dari root_dir/source_split/{img,ann}/ —
        source_split adalah folder train/ atau val/ ASLI (pre-resplit),
        bukan folder split baru (karena file tidak dipindah secara fisik).
        """
        import csv as _csv

        cache_mod = _cache_module()
        cache = cache_mod.LOCAL_CACHE if self.img_size == cache_mod.CACHE_SIZE else None
        samples, n_cached = [], 0
        with open(manifest_path, "r", encoding="utf-8", newline="") as f:
            for row in _csv.DictReader(f):
                image_id     = row["image_id"]
                source_split = row["source_split"]
                if cache:
                    # Cache lokal 512x512 (build_yolo_dataset.py), kalau ada.
                    stem  = Path(image_id).stem
                    c_img = cache / "images" / self.split / f"{stem}.jpg"
                    c_ann = cache / "ann" / self.split / f"{stem}.json"
                    if c_img.exists() and c_ann.exists():
                        samples.append({"img_path": str(c_img), "ann_path": str(c_ann),
                                        "image_id": stem})
                        n_cached += 1
                        continue
                img_path = self.root_dir / source_split / "img" / image_id
                ann_path = self.root_dir / source_split / "ann" / (image_id + ".json")
                if not img_path.exists() or not ann_path.exists():
                    continue
                samples.append({
                    "img_path" : str(img_path),
                    "ann_path" : str(ann_path),
                    "image_id" : Path(image_id).stem,
                })

        if len(samples) == 0:
            raise FileNotFoundError(
                f"Manifest {manifest_path} tidak menghasilkan sample valid.\n"
                f"Cek apakah folder train/val lama masih ada di {self.root_dir}."
            )
        print(f"[Dacl10kDataset] {n_cached}/{len(samples)} gambar dibaca dari cache lokal")
        return samples

    def _load_samples_from_folder(self) -> List[dict]:
        """
        Scan folder img/ dan pasangkan dengan annotation di ann/.
        Supervisely: annotation bernama <namagambar>.json
        Contoh: img001.jpg → ann/img001.jpg.json
        """
        img_exts = {".jpg", ".jpeg", ".png", ".bmp"}
        samples  = []

        for img_path in sorted(self.img_dir.iterdir()):
            if img_path.suffix.lower() not in img_exts:
                continue

            # Supervisely: ann file = img_filename + ".json"
            ann_path = self.ann_dir / (img_path.name + ".json")
            if not ann_path.exists():
                # Fallback: coba tanpa ekstensi gambar
                ann_path_alt = self.ann_dir / (img_path.stem + ".json")
                if ann_path_alt.exists():
                    ann_path = ann_path_alt
                else:
                    # Skip jika tidak ada annotation
                    continue

            samples.append({
                "img_path" : str(img_path),
                "ann_path" : str(ann_path),
                "image_id" : img_path.stem,
            })

        if len(samples) == 0:
            raise FileNotFoundError(
                f"Tidak ada gambar+annotation di {self.img_dir}\n"
                f"Pastikan struktur folder sudah benar:\n"
                f"  {self.root_dir}/{self.split}/img/  ← gambar\n"
                f"  {self.root_dir}/{self.split}/ann/  ← JSON annotation"
            )
        return samples

    def _build_mask(self, ann_data: dict) -> np.ndarray:
        """
        Bangun mask multi-label dari Supervisely annotation.

        Polygon diskalakan lalu digambar langsung pada resolusi target,
        satu channel per kelas, sehingga kelas yang tumpang tindih tidak
        saling menimpa dan objek tipis tidak hilang karena resize.

        Returns:
            mask: np.ndarray (img_size, img_size, 19) uint8, nilai 0/1
        """
        size  = self.img_size
        scale = np.array([size / ann_data["size"]["width"],
                          size / ann_data["size"]["height"]])
        mask  = np.zeros((NUM_CLASSES, size, size), dtype=np.uint8)

        def to_pts(points):
            pts = np.floor(np.asarray(points, dtype=np.float64) * scale)
            return pts.clip(0, size - 1).astype(np.int32).reshape(-1, 1, 2)

        for obj in ann_data.get("objects", []):
            class_idx = CLASS_TO_IDX.get(obj.get("classTitle", ""))
            exterior  = obj.get("points", {}).get("exterior", [])
            if class_idx is None or len(exterior) < 3:
                continue
            obj_mask = np.zeros((size, size), dtype=np.uint8)
            cv2.fillPoly(obj_mask, [to_pts(exterior)], color=1)
            for interior in obj["points"].get("interior", []):
                if len(interior) >= 3:
                    cv2.fillPoly(obj_mask, [to_pts(interior)], color=0)
            mask[class_idx] |= obj_mask

        return mask.transpose(1, 2, 0)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]

        # Load gambar
        image = cv2.imread(sample["img_path"])
        if image is None:
            raise IOError(f"Gagal load gambar: {sample['img_path']}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Load & parse annotation
        with open(sample["ann_path"], "r") as f:
            ann_data = json.load(f)

        # Build mask
        mask = self._build_mask(ann_data)

        image = cv2.resize(image, (self.img_size, self.img_size),
                           interpolation=cv2.INTER_LINEAR)

        # Apply transforms
        augmented = self.transform(image=image, mask=mask)
        mask_t = torch.as_tensor(augmented["mask"]).permute(2, 0, 1).contiguous()

        return {
            "image"    : augmented["image"],  # FloatTensor (3, H, W)
            "mask"     : mask_t,              # uint8 (19, H, W), nilai 0/1
            "image_id" : sample["image_id"],
            "img_path" : sample["img_path"],
        }


# ─────────────────────────────────────────────
#  DATALOADER FACTORY
# ─────────────────────────────────────────────

def build_dataloaders(
    root_dir    : str,
    img_size    : int = 512,
    batch_size  : int = 8,
    num_workers : int = 4,
    pin_memory  : bool = True,
    debug       : bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Buat train / val / test DataLoader sekaligus.

    Split diambil dari manifest_{split}.csv (hasil TAHAP 2 resplit
    80:10:10) kalau tersedia di root_dir — BUKAN folder test/ ASLI
    DACL10k (yang tanpa label). Untuk akses ke official unlabeled test
    set (visualisasi kualitatif saja), pakai `build_official_test_loader()`.

    Returns:
        train_loader, val_loader, test_loader

    Di Colab, cache lokal disiapkan dulu (lama pada pemakaian pertama,
    selanjutnya diambil dari zip di Drive).
    """
    if img_size == _cache_module().CACHE_SIZE and not debug:
        _cache_module().ensure_cache(root_dir, ALL_CLASSES)
    splits = {
        "train": get_train_transforms(img_size),
        "val"  : get_val_transforms(img_size),
        "test" : get_val_transforms(img_size),
    }
    loaders = {}
    for split, transform in splits.items():
        ds = Dacl10kDataset(
            root_dir  = root_dir,
            split     = split,
            transform = transform,
            img_size  = img_size,
            debug     = debug,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size  = batch_size,
            shuffle     = (split == "train"),
            num_workers = num_workers,
            pin_memory  = pin_memory,
            drop_last   = (split == "train"),
        )

    return loaders["train"], loaders["val"], loaders["test"]


def build_robust_loader(
    root_dir    : str,
    corruption  : str = "blur",
    img_size    : int = 512,
    batch_size  : int = 8,
    num_workers : int = 4,
) -> DataLoader:
    """
    DataLoader khusus robustness evaluation pada test split (manifest,
    berlabel). Sebelum TAHAP 2, ini diam-diam mengevaluasi terhadap
    folder test/ ASLI DACL10k yang tanpa label (objects=[]), sehingga
    mIoU robustness selalu 0 — sama seperti bug evaluasi test set biasa.
    """
    ds = Dacl10kDataset(
        root_dir  = root_dir,
        split     = "test",
        transform = get_robust_transforms(img_size, corruption),
        img_size  = img_size,
    )
    return DataLoader(
        ds,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
    )


def build_official_test_loader(
    root_dir    : str,
    img_size    : int = 512,
    batch_size  : int = 8,
    num_workers : int = 4,
) -> DataLoader:
    """
    DataLoader untuk official DACL10k test set ASLI (`root_dir/test/`,
    tanpa label — semua "objects": []). HANYA untuk visualisasi
    kualitatif prediksi di paper, BUKAN untuk evaluasi kuantitatif
    (mIoU/F1 dari sini tidak bermakna karena tidak ada ground truth).
    """
    ds = Dacl10kDataset(
        root_dir     = root_dir,
        split        = "test",
        transform    = get_val_transforms(img_size),
        img_size     = img_size,
        use_manifest = False,   # paksa baca folder test/ asli, skip manifest
    )
    return DataLoader(
        ds,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
    )


# ─────────────────────────────────────────────
#  POS WEIGHT (opsional)
# ─────────────────────────────────────────────

def compute_pos_weight(
    train_loader : DataLoader,
    device       : str = "cpu",
    max_weight   : float = 20.0,
) -> torch.Tensor:
    """pos_weight BCE per kelas = sqrt(negatif / positif), dibatasi max_weight.
    Opsional; default benchmark tidak memakai bobot kelas."""
    pos, total = torch.zeros(NUM_CLASSES, dtype=torch.double), 0
    for batch in train_loader:
        m = batch["mask"]
        pos   += m.sum(dim=(0, 2, 3), dtype=torch.double)
        total += m.shape[0] * m.shape[2] * m.shape[3]
    weights = ((total - pos) / pos.clamp(min=1)).sqrt().clamp(1.0, max_weight)
    for cls, n, w in zip(ALL_CLASSES, pos, weights):
        print(f"{cls:<32} {int(n):>12} {w:>8.3f}")
    return weights.float().to(device)


# ─────────────────────────────────────────────
#  QUICK TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="data/dacl10k")
    parser.add_argument("--split", type=str, default="train",
                        choices=["train", "val", "test"])
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    print("=" * 55)
    print("  Dacl10k DataLoader — Quick Test (Supervisely format)")
    print("=" * 55)
    print(f"\nKonfigurasi:")
    print(f"  root  : {args.root}")
    print(f"  split : {args.split}")
    print(f"  debug : {args.debug}")
    print(f"  kelas : {NUM_CLASSES} total "
          f"({len(DAMAGE_CLASSES)} damage + {len(COMPONENT_CLASSES)} komponen)")

    # Test dataset
    dataset = Dacl10kDataset(
        root_dir = args.root,
        split    = args.split,
        debug    = args.debug,
    )

    sample = dataset[0]
    print(f"\nSample [0]:")
    print(f"  image  : {sample['image'].shape}  {sample['image'].dtype}")
    print(f"  mask   : {sample['mask'].shape}   {sample['mask'].dtype}")
    present = sample['mask'].flatten(1).any(1)
    print(f"  labels : {[c for c, p in zip(ALL_CLASSES, present) if p]}")
    print(f"  id     : {sample['image_id']}")

    # Test DataLoader
    print(f"\nMembangun DataLoader (batch_size={args.batch_size})...")
    train_l, val_l, test_l = build_dataloaders(
        root_dir   = args.root,
        batch_size = args.batch_size,
        num_workers= 0,     # 0 untuk Windows compatibility
        debug      = args.debug,
    )
    print(f"  train batches : {len(train_l)}")
    print(f"  val batches   : {len(val_l)}")
    print(f"  test batches  : {len(test_l)}")

    batch = next(iter(train_l))
    print(f"\nBatch pertama:")
    print(f"  images : {batch['image'].shape}")
    print(f"  masks  : {batch['mask'].shape}")
    print(f"  range  : [{batch['image'].min():.2f}, {batch['image'].max():.2f}]")

    print("\n✅ Semua test PASSED!")
    print("\nLangkah berikutnya:")
    print("  python datasets/dacl10k_loader.py --root data/dacl10k --split train --debug")