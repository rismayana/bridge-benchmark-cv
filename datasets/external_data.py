"""
external_data.py
================
Dataset EKSTERNAL, hanya untuk pengujian. Jangan dipakai melatih model atau
memilih ambang.

  s2ds      : Structural Defects Dataset (Benz & Rodehorst, 2022)
              743 patch 1024x1024, satu kelas per piksel.
              Hanya untuk keperluan akademik dan TIDAK BOLEH disebarkan:
              unduh ke disk lokal Colab, jangan simpan di folder Drive
              bersama atau di git.
  corrosion : Corrosion Condition State (Bianchi & Hebdon, 2021), CC0
              440 foto jembatan baja; Fair / Poor / Severe.
              8 foto dikeluarkan karena sudah dipotong sedangkan mask-nya
              belum, sehingga labelnya bergeser.

Gambar dibaca langsung dari zip dan diproses sama dengan data DACL10k.
"""

import hashlib
import io
import os
import subprocess
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from datasets.dacl10k_loader import get_val_transforms

SOURCES = {
    "s2ds": {
        "file": "s2ds.zip",
        "url" : "https://drive.usercontent.google.com/download"
                "?id=1PQ50QKfy2vnDOHSmw5bpBFi33hZsSXuM&export=download&confirm=t",
        "md5" : "c6a736d83e4c2913bdd88557d9e48d43",
    },
    "corrosion": {
        "file": "corrosion.zip",
        "url" : "https://ndownloader.figshare.com/files/31729733",
        "md5" : "bbc9b8b8a5bb065e9ace028893dfd983",
    },
}

# Warna label S2DS (RGB). Jumlah gambar per warna sudah dicocokkan dengan README.
S2DS_COLORS = {
    "crack"        : (255, 255, 255),
    "spalling"     : (255, 0, 0),
    "corrosion"    : (255, 255, 0),
    "efflorescence": (0, 255, 255),
    "vegetation"   : (0, 255, 0),
    "control_point": (0, 0, 255),
}
# Nilai mask korosi, sudah dicocokkan dengan label JSON. 0 = Good / latar.
CORROSION_LEVELS = {"fair": 1, "poor": 2, "severe": 3}

# kelas uji -> kelas DACL10k yang digabung
CLASS_GROUPS = {
    "crack"        : ["crack", "alligator crack"],
    "spalling"     : ["spalling"],
    "rust"         : ["rust"],
    "efflorescence": ["efflorescence"],
}
EVAL_CLASSES = {
    "s2ds"     : ["crack", "spalling", "rust", "efflorescence"],
    "corrosion": ["rust"],
}


def _md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(name: str, root: str = "/content/external") -> Path:
    """Unduh zip (dilewati kalau sudah ada) dan periksa MD5-nya."""
    src, path = SOURCES[name], Path(root) / SOURCES[name]["file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"[{name}] mengunduh ke {path} ...")
        tmp = path.with_suffix(".part")
        subprocess.run(["curl", "-fL", "--retry", "3", "-sS", "-o", str(tmp), src["url"]],
                       check=True)
        tmp.rename(path)
    if _md5(path) != src["md5"]:
        raise RuntimeError(
            f"MD5 {path} tidak cocok: unduhan rusak, atau datanya diperbarui "
            f"pemiliknya. Hapus file itu lalu coba lagi.")
    print(f"[{name}] OK: {path}")
    return path


def shrink_mask(mask: np.ndarray, size: int) -> np.ndarray:
    """Kecilkan mask biner; piksel tujuan = 1 jika tersentuh label sedikit pun.
    Setara dengan fillPoly di dacl10k_loader, sehingga retak tipis tidak hilang."""
    return (cv2.resize(mask.astype(np.float32), (size, size),
                       interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)


class ExternalDataset(Dataset):
    """
    Item: image (3,H,W) ternormalisasi; mask (K,H,W) sesuai EVAL_CLASSES;
    labeled (H,W) = piksel berlabel apa pun; levels (3,H,W) tingkat korosi
    (nol untuk s2ds); image_id; split (split asli dataset).
    """

    def __init__(self, name: str, root: str = "/content/external", img_size: int = 512):
        self.name, self.size = name, img_size
        self.path      = Path(root) / SOURCES[name]["file"]
        self.transform = get_val_transforms(img_size)
        self._zip, self._pid = None, None
        self.excluded = []

        names = self._open().namelist()
        if name == "s2ds":
            labels = sorted(n for n in names if n.endswith("_lab.png"))
            self.samples = [(n.replace("_lab.png", ".png"), n, n.split("/")[0])
                            for n in labels]
        else:
            labels = sorted(n for n in names
                            if "/original/" in n and "/masks/" in n and n.endswith(".png"))
            self.samples = []
            for n in labels:
                img = n.replace("/masks/", "/images/")[:-4] + ".jpeg"
                if self._size(img) != self._size(n):
                    self.excluded.append(img.split("/original/")[1])
                    continue
                self.samples.append((img, n, n.split("/")[-3].lower()))
        print(f"[ExternalDataset] {name}: {len(self.samples)} gambar, "
              f"{len(self.excluded)} dikeluarkan")

    def _open(self):
        # Satu handle per proses: handle zip tidak aman dibagi antar worker.
        if self._pid != os.getpid():
            self._zip, self._pid = zipfile.ZipFile(self.path), os.getpid()
        return self._zip

    def __getstate__(self):
        return {**self.__dict__, "_zip": None, "_pid": None}

    def _size(self, member):
        with self._open().open(member) as f:
            return Image.open(f).size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        img_name, lab_name, split = self.samples[i]
        z = self._open()
        image = cv2.imdecode(np.frombuffer(z.read(img_name), np.uint8), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        lab   = Image.open(io.BytesIO(z.read(lab_name)))

        levels = np.zeros((3, self.size, self.size), np.uint8)
        if self.name == "s2ds":
            lab  = np.array(lab.convert("RGB"))
            by   = {k: shrink_mask((lab == c).all(-1), self.size)
                    for k, c in S2DS_COLORS.items()}
            mask = np.stack([by["crack"], by["spalling"], by["corrosion"],
                             by["efflorescence"]])
            labeled = np.any(list(by.values()), axis=0)
        else:
            lab     = np.array(lab)
            levels  = np.stack([shrink_mask(lab == v, self.size)
                                for v in CORROSION_LEVELS.values()])
            mask    = levels.any(0, keepdims=True).astype(np.uint8)
            labeled = mask[0].astype(bool)

        return {
            "image"   : self.transform(image=image)["image"],
            "mask"    : torch.from_numpy(mask),
            "labeled" : torch.from_numpy(labeled),
            "levels"  : torch.from_numpy(levels),
            "image_id": f"{split}/{Path(img_name).stem}",
            "split"   : split,
        }
