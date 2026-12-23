"""
check_overlap.py
================
Dua mode:
  --mode s2ds (bawaan): apakah patch S2DS (uji eksternal) berasal dari foto yang
      juga ada di DACL10k? S2DS berisi potongan 1024x1024 dari foto yang lebih
      besar, jadi pencarian duplikat utuh saja tidak cukup.
  --mode dacl: apakah foto test DACL10k punya "tetangga" di train, yaitu foto
      lain dari adegan yang sama (diambil berurutan, sebagian tumpang tindih)?
      Kalau ya, skor test internal bisa terlalu optimis.

Tahap:
  1. dHash seluruh gambar          -> tanda duplikat utuh, untuk dicek manual.
  2. Fitur lokal SIFT + kosakata visual (vocabulary tree, tf-idf), dihitung juga
     per ubin foto DACL10k -> kandidat per gambar S2DS, tahan potong dan skala.
  3. Verifikasi geometris: pencocokan SIFT + RANSAC homografi pada kandidat.
     Jumlah inlier tinggi = gambar S2DS adalah bagian dari foto DACL10k itu.

Kontrol positif: potongan acak dari gambar DACL10k (diubah ukuran, kecerahan,
dan dikompres JPEG) ikut dicari. Kontrol harus ditemukan; kalau tidak, metode
ini tidak cukup peka dan hasil "tidak ada tumpang tindih" tidak bisa dipercaya.

Jalankan di Colab dengan runtime GPU T4 (GPU hanya untuk CNN; tanpa GPU tahap
CNN sekitar 3 jam, atau matikan dengan --no-cnn):
    python -u eval/check_overlap.py
Uji cepat (sebagian kecil data):
    python -u eval/check_overlap.py --quick 300

Mode dacl:  python -u eval/check_overlap.py --mode dacl   (hasil di outputs/overlap_dacl/)

Output (hanya nama file dan angka, tanpa gambar S2DS):
    outputs/overlap/s2ds_matches.csv   kecocokan terbaik per gambar S2DS
    outputs/overlap/controls.csv       hasil kontrol positif
    outputs/overlap/pairs.csv          pasangan dengan inlier mentah >= 8
    outputs/overlap/summary.json       ringkasan dan parameter
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances_argmin

ROOT = Path(__file__).resolve().parents[1]
IMG_EXT = {".jpg", ".jpeg", ".png"}
MIN_SPREAD = 0.05     # luas sebaran inlier minimal, relatif terhadap gambar kueri

# Diisi di setiap proses pekerja
_SIFT = None
_DB = {}


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ── Fitur ────────────────────────────────────────────────────────────────────
def _init_worker(n_feat):
    global _SIFT
    cv2.setNumThreads(1)
    _SIFT = cv2.SIFT_create(nfeatures=n_feat)


def _read_gray(path, max_side):
    """Baca grayscale; JPEG besar langsung didekode dalam ukuran kecil."""
    w, h = Image.open(path).size
    flag = cv2.IMREAD_GRAYSCALE
    for r, f in ((8, cv2.IMREAD_REDUCED_GRAYSCALE_8),
                 (4, cv2.IMREAD_REDUCED_GRAYSCALE_4),
                 (2, cv2.IMREAD_REDUCED_GRAYSCALE_2)):
        if max(w, h) / r >= max_side:
            flag = f
            break
    g = cv2.imread(str(path), flag)
    if g is None:
        raise IOError(f"Gagal membaca {path}")
    return g


def _fit(g, max_side):
    s = max_side / max(g.shape)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return g


def _dhash(g):
    small = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return np.packbits(bits).view(">u8")[0].item()


def _make_control(path, ctrl, min_kp=300, tries=20):
    """Kontrol positif dari foto DACL10k. ctrl = (seed, frac_lo, frac_hi, square, size).
    square=True: potongan persegi diubah ke size x size (meniru patch S2DS).
    square=False: potongan dengan rasio foto asli, sisi terpanjang = size (meniru foto
    bertetangga yang hanya sebagian tumpang tindih).
    Potongan polos dilewati: dicoba ulang sampai punya >= min_kp titik SIFT."""
    seed, lo, hi, square, size = ctrl
    rng = random.Random(seed)
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    h, w = g.shape
    det = cv2.SIFT_create(nfeatures=2000)
    best = None
    for _ in range(tries):
        f = rng.uniform(lo, hi)
        ch, cw = (int(min(h, w) * f),) * 2 if square else (int(h * f), int(w * f))
        y0, x0 = rng.randint(0, h - ch), rng.randint(0, w - cw)
        out = (size, size) if square else (int(round(size * cw / max(ch, cw))),
                                           int(round(size * ch / max(ch, cw))))
        crop = cv2.resize(g[y0:y0 + ch, x0:x0 + cw], out, interpolation=cv2.INTER_AREA)
        n = len(det.detect(crop, None))
        if best is None or n > best[0]:
            best = (n, crop)
        if n >= min_kp:
            break
    crop = best[1]
    crop = np.clip(crop.astype(np.float32) * rng.uniform(0.8, 1.2), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def _features(job):
    """job = (key, path, max_side, control_seed or None) -> key, kp, desc, dhash."""
    key, path, max_side, ctrl = job
    try:
        g = _make_control(path, ctrl) if ctrl is not None else _read_gray(path, max_side)
        g = _fit(g, max_side)
        kps, desc = _SIFT.detectAndCompute(g, None)
        if desc is None:
            kp = np.zeros((0, 2), np.float32)
            desc = np.zeros((0, 128), np.uint8)
        else:
            kp = np.array([k.pt for k in kps], np.float32)
            desc = np.clip(desc, 0, 255).astype(np.uint8)
        return key, kp, desc, _dhash(g), None
    except Exception as e:                                   # gambar rusak
        return key, np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8), 0, str(e)


def extract(jobs, n_feat, workers, label):
    keys, kps, descs, hashes, errors = [], [], [], [], []
    t0 = time.time()
    if workers == 1:
        _init_worker(n_feat)
        pool, it = None, map(_features, jobs)
    else:
        pool = Pool(workers, initializer=_init_worker, initargs=(n_feat,))
        it = pool.imap(_features, jobs, chunksize=8)
    with (pool or _Null()):
        for i, (k, kp, d, h, err) in enumerate(it, 1):
            keys.append(k); kps.append(kp); descs.append(d); hashes.append(h)
            if err:
                errors.append((k, err))
            if i % 500 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"  [{label}] {i}/{len(jobs)}  {el / 60:.1f} menit, "
                      f"sisa ~{el / i * (len(jobs) - i) / 60:.1f} menit", flush=True)
    for k, e in errors[:10]:
        print(f"  [PERINGATAN] {k}: {e}")
    if errors:
        print(f"  [PERINGATAN] {len(errors)} gambar gagal dibaca (dilewati)")
    offs = np.cumsum([0] + [len(d) for d in descs])
    return {"keys": keys, "kp": np.concatenate(kps), "desc": np.concatenate(descs),
            "offs": offs, "hash": np.array(hashes, np.uint64), "n_err": len(errors)}


# ── Kosakata visual (vocabulary tree 2 tingkat) ──────────────────────────────
def build_vocab(desc, branch, sample, seed):
    rng = np.random.default_rng(seed)
    X = desc[rng.choice(len(desc), min(sample, len(desc)), replace=False)].astype(np.float32)
    top = MiniBatchKMeans(branch, batch_size=10_000, n_init=3, random_state=seed).fit(X)
    lab = top.labels_
    subs = []
    for c in range(branch):
        Xi = X[lab == c]
        k = min(branch, max(1, len(Xi) // 20))
        subs.append(MiniBatchKMeans(k, batch_size=4096, n_init=1, random_state=seed)
                    .fit(Xi).cluster_centers_ if k > 1 else Xi.mean(0, keepdims=True))
    return top.cluster_centers_, subs


def assign_words(desc, vocab, branch, chunk=400_000):
    top, subs = vocab
    words = np.empty(len(desc), np.int32)
    for s in range(0, len(desc), chunk):
        X = desc[s:s + chunk].astype(np.float32)
        t = pairwise_distances_argmin(X, top)
        w = np.empty(len(X), np.int32)
        for c in np.unique(t):
            idx = np.where(t == c)[0]
            w[idx] = c * branch + pairwise_distances_argmin(X[idx], subs[c])
        words[s:s + chunk] = w
    return words


def bow_matrix(words, offs, n_words):
    rows = np.repeat(np.arange(len(offs) - 1), np.diff(offs))
    M = sparse.csr_matrix((np.ones(len(words), np.float32), (rows, words)),
                          shape=(len(offs) - 1, n_words))
    M.sum_duplicates()
    M.data = np.sqrt(M.data)                       # redam kata yang berulang
    return M


def tile_bow(words, kp, offs, n_words, grids, chunk=500):
    """BoW per ubin: seluruh gambar (grid 1) dan ubin berukuran 1/n dengan langkah
    1/(2n). Potongan kecil cocok jauh lebih baik ke ubin yang memuatnya daripada ke
    seluruh foto. Kembalikan matriks (ubin x kata) dan pemilik tiap ubin."""
    mats, owner = [], []
    for s0 in range(0, len(offs) - 1, chunk):
        rows, cols, t = [], [], 0
        for i in range(s0, min(s0 + chunk, len(offs) - 1)):
            w = words[offs[i]:offs[i + 1]]
            p = kp[offs[i]:offs[i + 1]]
            if len(p) == 0:
                owner.append(i); t += 1
                continue
            lo, span = p.min(0), np.maximum(np.ptp(p, 0), 1)
            u = (p - lo) / span                             # koordinat 0..1
            for n in grids:
                steps = [0.0] if n == 1 else np.arange(2 * n - 1) / (2 * n)
                for y0 in steps:
                    for x0 in steps:
                        m = ((u[:, 0] >= x0) & (u[:, 0] <= x0 + 1 / n) &
                             (u[:, 1] >= y0) & (u[:, 1] <= y0 + 1 / n))
                        rows.append(np.full(m.sum(), t, np.int32)); cols.append(w[m])
                        owner.append(i); t += 1
        r, c = np.concatenate(rows), np.concatenate(cols)
        M = sparse.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(t, n_words))
        M.sum_duplicates()
        M.data = np.sqrt(M.data)
        mats.append(M)
    return sparse.vstack(mats).tocsr(), np.array(owner)


def l2norm(M):
    n = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel())
    n[n == 0] = 1
    return sparse.diags(1 / n) @ M


# ── Kemiripan global per ubin (CNN) ──────────────────────────────────────────
class _TileSet:
    """Satu item = semua ubin satu gambar, dinormalisasi untuk ImageNet."""

    def __init__(self, jobs, grids, size, read_side):
        self.jobs, self.grids, self.size, self.read_side = jobs, grids, size, read_side

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, i):
        import torch
        path, ctrl = self.jobs[i]
        if ctrl is not None:
            g = _make_control(path, ctrl)
            img = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
        else:
            img = cv2.cvtColor(_read_gray(path, self.read_side), cv2.COLOR_GRAY2RGB)
        img = _fit(img, self.read_side)
        h, w = img.shape[:2]
        tiles = []
        for n in self.grids:
            steps = [0.0] if n == 1 else np.arange(2 * n - 1) / (2 * n)
            for y0 in steps:
                for x0 in steps:
                    t = img[int(y0 * h):int((y0 + 1 / n) * h), int(x0 * w):int((x0 + 1 / n) * w)]
                    tiles.append(cv2.resize(t, (self.size, self.size), interpolation=cv2.INTER_AREA))
        x = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).float() / 255
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return (x - mean) / std


def cnn_embed(jobs, grids, size, read_side, workers, weights, label):
    """Embedding ResNet-18 (GeM pooling, L2) untuk tiap ubin; grayscale supaya
    perbedaan warna antar dataset tidak berpengaruh."""
    import torch
    import torchvision
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = torchvision.models.resnet18()
    if weights:
        net.load_state_dict(torch.load(weights, map_location="cpu"))
    else:
        net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    net = torch.nn.Sequential(*list(net.children())[:-2]).eval().to(dev)
    dl = torch.utils.data.DataLoader(_TileSet(jobs, grids, size, read_side), batch_size=None,
                                     num_workers=workers, prefetch_factor=4 if workers else None)
    out, t0 = [], time.time()
    with torch.no_grad():
        for i, x in enumerate(dl, 1):
            f = net(x.to(dev)).clamp(min=1e-6).pow(3).mean((2, 3)).pow(1 / 3)
            out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
            if i % 500 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"  [CNN {label}, {dev}] {i}/{len(jobs)}  {el / 60:.1f} menit, "
                      f"sisa ~{el / i * (len(jobs) - i) / 60:.1f} menit", flush=True)
    return out


def cnn_scores(EQ, ED):
    """Skor = kemiripan kosinus tertinggi antara ubin kueri dan ubin gambar basis."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    E = torch.from_numpy(np.stack(ED)).to(dev)                    # (N, T, C)
    N, T, C = E.shape
    Ef = E.reshape(N * T, C)
    out = np.empty((len(EQ), N), np.float32)
    with torch.no_grad():
        for i, q in enumerate(EQ):
            s = torch.from_numpy(q).to(dev) @ Ef.T                 # (Tq, N*T)
            out[i] = s.max(0).values.reshape(N, T).max(1).values.cpu().numpy()
    return out


# ── Verifikasi geometris ─────────────────────────────────────────────────────
def _verify(pair):
    """Cocokkan SIFT dua arah, lalu RANSAC model similaritas (geser, putar, skala).
    Kembalikan jumlah inlier unik, skala, dan sebaran inlier di gambar kueri.
    Model similaritas (bukan homografi) dipakai supaya tidak bisa 'runtuh' ke satu
    titik dan menghasilkan inlier palsu pada tekstur berulang."""
    qi, di = pair
    Q, D = _DB["q"], _DB["d"]
    dq = Q["desc"][Q["offs"][qi]:Q["offs"][qi + 1]].astype(np.float32)
    dd = D["desc"][D["offs"][di]:D["offs"][di + 1]].astype(np.float32)
    zero = (qi, di, 0, 0, 0.0, 0.0)
    if len(dq) < 8 or len(dd) < 8:
        return zero
    bf = cv2.BFMatcher(cv2.NORM_L2)
    fwd = {a.queryIdx: a.trainIdx for a, *b in bf.knnMatch(dq, dd, k=2)
           if b and a.distance < 0.8 * b[0].distance}
    if len(fwd) < 8:
        return (qi, di, len(fwd), 0, 0.0, 0.0)
    cand = np.array(sorted(set(fwd.values())))
    back = {int(cand[m.queryIdx]): m.trainIdx for m in bf.match(dd[cand], dq)}
    good = [(q, d) for q, d in fwd.items() if back.get(d) == q]          # dua arah
    if len(good) < 8:
        return (qi, di, len(good), 0, 0.0, 0.0)
    kq = Q["kp"][Q["offs"][qi]:Q["offs"][qi + 1]]
    kd = D["kp"][D["offs"][di]:D["offs"][di + 1]]
    src = kq[[g[0] for g in good]]
    dst = kd[[g[1] for g in good]]
    M, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                          ransacReprojThreshold=4.0, maxIters=3000,
                                          confidence=0.995)
    if M is None:
        return (qi, di, len(good), 0, 0.0, 0.0)
    scale = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))
    inl = mask.ravel().astype(bool)
    if not 0.05 <= scale <= 5 or inl.sum() < 3:
        return (qi, di, len(good), 0, scale, 0.0)
    n_unique = min(len(np.unique(np.round(src[inl]), axis=0)),
                   len(np.unique(np.round(dst[inl]), axis=0)))
    hull = cv2.convexHull(src[inl].astype(np.float32))
    span = np.ptp(kq, axis=0).prod() or 1.0
    spread = float(cv2.contourArea(hull) / span)
    return (qi, di, len(good), int(n_unique), scale, spread)


def verify(Q, D, pairs, workers):
    global _DB
    _DB = {"q": Q, "d": D}                        # dibagi ke pekerja lewat fork
    t0, out = time.time(), []
    if workers == 1 or os.name == "nt":            # pembagian lewat fork hanya di Linux
        pool, it = None, map(_verify, pairs)
    else:
        pool = Pool(workers, initializer=cv2.setNumThreads, initargs=(1,))
        it = pool.imap(_verify, pairs, chunksize=16)
    with (pool or _Null()):
        for i, r in enumerate(it, 1):
            out.append(r)
            if i % 5000 == 0 or i == len(pairs):
                print(f"  [verifikasi] {i}/{len(pairs)}  {(time.time() - t0) / 60:.1f} menit",
                      flush=True)
    V = pd.DataFrame(out, columns=["qi", "di", "n_match", "inliers_raw", "scale", "spread"])
    # Inlier dihitung hanya jika titiknya tersebar (bukan menumpuk di satu sudut)
    V["inliers"] = np.where(V.spread >= MIN_SPREAD, V.inliers_raw, 0)
    return V


# ── Data ─────────────────────────────────────────────────────────────────────
def prepare_dacl(tar, out_dir):
    out_dir = Path(out_dir)
    imgs = [p for p in out_dir.rglob("*") if p.suffix.lower() in IMG_EXT and p.parent.name == "img"]
    if len(imgs) < 9000 and Path(tar).exists():
        print(f"[DACL10k] mengekstrak gambar dari {tar} ke {out_dir} (beberapa menit) ...",
              flush=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xf", str(tar), "-C", str(out_dir), "--wildcards", "*/img/*"],
                       check=True)
        imgs = [p for p in out_dir.rglob("*")
                if p.suffix.lower() in IMG_EXT and p.parent.name == "img"]
    print(f"[DACL10k] {len(imgs)} gambar")
    return sorted(imgs)


def dacl_split_map(data_root):
    m = {}
    for s in ("train", "val", "test"):
        f = Path(data_root) / f"manifest_{s}.csv"
        if f.exists():
            for i in pd.read_csv(f)["image_id"]:
                m[Path(i).stem] = s
    return m


def prepare_s2ds(zip_path, out_dir):
    out_dir = Path(out_dir)
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist()
                 if n.lower().endswith(".png") and not n.endswith("_lab.png")]
        for n in names:
            dst = out_dir / n
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(n))
    print(f"[S2DS] {len(names)} gambar")
    return [(f"{n.split('/')[0]}/{Path(n).stem}", out_dir / n) for n in sorted(names)]


# ── Utama ────────────────────────────────────────────────────────────────────
def _number(stem):
    """'dacl10k_v2_train_0123' -> ('dacl10k_v2_train', 123); lainnya -> (stem, None)."""
    head, _, tail = stem.rpartition("_")
    return (head, int(tail)) if tail.isdigit() else (stem, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["s2ds", "dacl"], default="s2ds",
                    help="s2ds: patch S2DS vs semua DACL10k; "
                         "dacl: foto test/val DACL10k vs foto train (foto bertetangga)")
    ap.add_argument("--query-splits", nargs="+", default=["test"],
                    help="mode dacl: split manifest yang dijadikan kueri")
    ap.add_argument("--dacl-tar", default="data/dacl10k/dacl10k-DatasetNinja.tar")
    ap.add_argument("--dacl-dir", default="/content/dacl10k_full")
    ap.add_argument("--manifest-dir", default="data/dacl10k")
    ap.add_argument("--s2ds-zip", default="/content/external/s2ds.zip")
    ap.add_argument("--work", default="/content/overlap_work")
    ap.add_argument("--out", default="", help="bawaan: outputs/overlap atau outputs/overlap_dacl")
    ap.add_argument("--dacl-side", type=int, default=1600, help="sisi terpanjang gambar DACL10k")
    ap.add_argument("--query-side", type=int, default=0,
                    help="sisi terpanjang kueri; bawaan 1024 (s2ds) atau --dacl-side (dacl)")
    ap.add_argument("--n-feat", type=int, default=2000)
    ap.add_argument("--branch", type=int, default=128, help="kosakata = branch^2 kata")
    ap.add_argument("--topk", type=int, default=50,
                    help="kandidat per skor yang diverifikasi (gabungan semua skor)")
    ap.add_argument("--grids", type=int, nargs="+", default=[1, 2, 3],
                    help="pembagian ubin DACL10k untuk pencarian kandidat")
    ap.add_argument("--no-cnn", dest="cnn", action="store_false",
                    help="matikan pencarian kandidat dengan CNN")
    ap.add_argument("--cnn-size", type=int, default=224)
    ap.add_argument("--cnn-side", type=int, default=1024)
    ap.add_argument("--cnn-weights", default="", help="file bobot ResNet-18 lokal (opsional)")
    ap.add_argument("--n-ctrl", type=int, default=40)
    ap.add_argument("--min-inliers", type=int, default=10,
                    help="dikalibrasi 22-12-2026: pasangan tidak cocok <= 4 inlier")
    ap.add_argument("--max-dhash", type=int, default=6, help="dHash dekat: ditandai untuk dicek")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--quick", type=int, default=0, help="uji cepat: batasi jumlah gambar DACL10k")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    s2ds_mode = a.mode == "s2ds"
    qn = "s2ds" if s2ds_mode else "kueri"
    qside = a.query_side or (1024 if s2ds_mode else a.dacl_side)
    # Kontrol: (frac_lo, frac_hi, persegi, ukuran)
    ctrl_cfg = (0.25, 0.5, True, 1024) if s2ds_mode else (0.5, 0.85, False, qside)
    workers = a.workers or os.cpu_count()
    out = Path(a.out or ("outputs/overlap" if s2ds_mode else "outputs/overlap_dacl"))
    if a.quick:
        out = out.with_name(out.name + "_quicktest")
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # Data
    all_dacl = prepare_dacl(a.dacl_tar, a.dacl_dir)
    split_of = dacl_split_map(a.manifest_dir)
    rng = random.Random(a.seed)
    if s2ds_mode:
        if not Path(a.s2ds_zip).exists():
            sys.path.insert(0, str(ROOT))
            from datasets.external_data import download
            download("s2ds", str(Path(a.s2ds_zip).parent))
        queries = [(k, p, k.split("/")[0])
                   for k, p in prepare_s2ds(a.s2ds_zip, Path(a.work) / "s2ds")]
        dacl = all_dacl
        if a.quick:
            dacl = rng.sample(dacl, min(a.quick, len(dacl)))
            queries = rng.sample(queries, min(max(20, a.quick // 6), len(queries)))
    else:
        dacl = [p for p in all_dacl if split_of.get(p.stem) == "train"]
        queries = [(p.stem, p, split_of[p.stem]) for p in all_dacl
                   if split_of.get(p.stem) in a.query_splits]
        if a.quick:
            dacl = rng.sample(dacl, min(a.quick, len(dacl)))
            queries = rng.sample(queries, min(max(20, a.quick // 6), len(queries)))
        print(f"[mode dacl] kueri {len(queries)} foto ({'/'.join(a.query_splits)}), "
              f"basis {len(dacl)} foto train")
    dacl_keys = [p.stem for p in dacl]
    dsplit = [split_of.get(k, "testchallenge (tidak dipakai)") for k in dacl_keys]

    # Kontrol positif: dari gambar train (yang dilihat model)
    pool_ctrl = [i for i, s in enumerate(dsplit) if s == "train"] or list(range(len(dacl)))
    ctrl_src = rng.sample(pool_ctrl, min(a.n_ctrl, len(pool_ctrl)))

    # Fitur
    print(f"\n[1/4] Fitur SIFT ({workers} proses)", flush=True)
    D = extract([(k, p, a.dacl_side, None) for k, p in zip(dacl_keys, dacl)],
                a.n_feat, workers, "DACL10k")
    qjobs = [(f"q:{k}", p, qside, None) for k, p, _ in queries]
    qjobs += [(f"ctrl:{dacl_keys[i]}", dacl[i], qside, (a.seed * 100_000 + i, *ctrl_cfg))
              for i in ctrl_src]
    qsplit = {k: s for k, _, s in queries}
    Q = extract(qjobs, a.n_feat, workers, "kueri + kontrol")
    print(f"  deskriptor: basis {len(D['desc']):,}, kueri {len(Q['desc']):,}")

    # Kandidat lewat kosakata visual
    print(f"\n[2/4] Kosakata visual ({a.branch}^2 kata) dan pencarian kandidat", flush=True)
    vocab = build_vocab(D["desc"], a.branch, 400_000, a.seed)
    n_words = a.branch * a.branch
    wD = assign_words(D["desc"], vocab, a.branch)
    MD = bow_matrix(wD, D["offs"], n_words)
    MQ = bow_matrix(assign_words(Q["desc"], vocab, a.branch), Q["offs"], n_words)
    df = np.asarray((MD > 0).sum(0)).ravel()
    idf = np.log((MD.shape[0] + 1) / (df + 1)).astype(np.float32)
    # Skor 1: kosinus tf-idf per ubin (skor gambar = ubin terbaik).
    # Skor 2: porsi kata kueri (berbobot idf) yang ada di gambar basis.
    MT, owner = tile_bow(wD, D["kp"], D["offs"], n_words, a.grids)
    print(f"  {MT.shape[0]:,} ubin dari {len(dacl):,} gambar", flush=True)
    QN, TN = l2norm(MQ @ sparse.diags(idf)).tocsr(), l2norm(MT @ sparse.diags(idf)).tocsr()
    S1 = np.full((QN.shape[0], len(dacl)), -1.0, np.float32)
    for t0 in range(0, TN.shape[0], 50_000):                # per bagian supaya hemat RAM
        St = (QN @ TN[t0:t0 + 50_000].T).toarray()
        np.maximum.at(S1.T, owner[t0:t0 + 50_000], St.T)
    del St, TN, MT
    qb = (MQ > 0).astype(np.float32) @ sparse.diags(idf ** 2)
    S2s = (qb @ (MD > 0).astype(np.float32).T).toarray()
    S2s /= np.maximum(np.asarray(qb.sum(1)), 1e-9)
    topk = min(a.topk, S1.shape[1])
    orders = [np.argsort(-S1, axis=1)[:, :topk], np.argsort(-S2s, axis=1)[:, :topk]]

    # Skor 3: kemiripan global CNN per ubin
    if a.cnn:
        print("\n[2b/4] Kemiripan global CNN per ubin", flush=True)
        ED = cnn_embed([(p, None) for p in dacl], a.grids, a.cnn_size, a.cnn_side,
                       workers, a.cnn_weights, "basis")
        qgrid = [1] if s2ds_mode else a.grids               # foto utuh: ubin juga
        EQ = cnn_embed([(p, c) for _, p, _, c in qjobs], qgrid, a.cnn_size, a.cnn_side,
                       workers, a.cnn_weights, "kueri")
        S3 = cnn_scores(EQ, ED)
        orders.append(np.argsort(-S3, axis=1)[:, :topk])
    cand = [list(dict.fromkeys(np.ravel(np.column_stack([o[i] for o in orders]))))
            for i in range(len(orders[0]))]

    # dHash: jarak minimum ke semua gambar basis
    x = Q["hash"][:, None] ^ D["hash"][None, :]
    ham = np.unpackbits(x.view(np.uint8).reshape(len(Q["hash"]), -1, 8), axis=-1).sum(-1)
    dh_min, dh_arg = ham.min(1), ham.argmin(1)

    # Verifikasi
    print(f"\n[3/4] Verifikasi geometris ({len(Q['keys'])} kueri x <= "
          f"{len(orders) * topk} kandidat)", flush=True)
    pairs = [(qi, int(di)) for qi in range(len(Q["keys"])) for di in cand[qi]]
    pairs += [(qi, int(dh_arg[qi])) for qi in range(len(Q["keys"]))
              if dh_arg[qi] not in cand[qi]]
    V = verify(Q, D, pairs, workers)

    # Ringkasan per kueri
    print("\n[4/4] Ringkasan", flush=True)
    rank = {(qi, int(di)): r + 1 for qi in range(len(cand)) for r, di in enumerate(cand[qi])}
    rows = []
    for qi, g in V.groupby("qi"):
        g = g.sort_values("inliers", ascending=False)
        kind, key = Q["keys"][qi].split(":", 1)
        b, second = g.iloc[0], (g.iloc[1]["inliers"] if len(g) > 1 else 0)
        best = dacl_keys[int(b.di)]
        r = {"kind": kind, "query": key,
             "query_split": qsplit[key] if kind == "q" else "kontrol",
             "best_dacl": best, "best_dacl_split": dsplit[int(b.di)],
             "best_inliers": int(b.inliers), "best_n_match": int(b.n_match),
             "best_scale": round(float(b.scale), 3), "best_spread": round(float(b.spread), 3),
             "second_inliers": int(second),
             "retrieval_rank": rank.get((qi, int(b.di)), 0),
             "dhash_min": int(dh_min[qi]), "dhash_dacl": dacl_keys[int(dh_arg[qi])],
             "n_kp": int(Q["offs"][qi + 1] - Q["offs"][qi])}
        if not s2ds_mode:
            (hq, nq), (hb, nb) = _number(key), _number(best)
            r["selisih_nomor"] = abs(nq - nb) if hq == hb and nq is not None else None
        # Cocok = verifikasi geometris. dHash dekat hanya tanda untuk dilihat manual:
        # gambar polos sering punya dHash mirip secara kebetulan.
        r["flag"] = bool(r["best_inliers"] >= a.min_inliers)
        r["cek_dhash"] = bool(r["dhash_min"] <= a.max_dhash and not r["flag"])
        if kind == "ctrl":
            src = dacl_keys.index(key)
            gs = g[g.di == src]
            r["source_inliers"] = int(gs.inliers.max()) if len(gs) else 0
            r["source_rank"] = rank.get((qi, src), 0)
            r["found"] = bool(r["source_inliers"] >= a.min_inliers)
            other = g[g.di != src]
            r["null_inliers"] = int(other.inliers.max()) if len(other) else 0
        rows.append(r)
    R = pd.DataFrame(rows)
    names = ["bow_ubin", "bow_porsi", "cnn_ubin"][:len(orders)]
    cq = [qi for qi, k in enumerate(Q["keys"]) if k.startswith("ctrl:")]
    method_hits = {}
    for nm, o in zip(names, orders):
        hit = sum(dacl_keys.index(Q["keys"][qi].split(":", 1)[1]) in o[qi] for qi in cq)
        method_hits[nm] = f"{hit}/{len(cq)}"
    S2 = R[R.kind == "q"].drop(columns=[c for c in R.columns
                                        if c.startswith(("source", "found", "null"))],
                               errors="ignore")
    C = R[R.kind == "ctrl"]
    match_file = "s2ds_matches.csv" if s2ds_mode else "kueri_matches.csv"
    S2.sort_values("best_inliers", ascending=False).to_csv(out / match_file, index=False)
    C.to_csv(out / "controls.csv", index=False)
    P = V[V.inliers_raw >= 8].copy()
    P["query"] = [Q["keys"][i] for i in P.qi]
    P["dacl"] = [dacl_keys[i] for i in P.di]
    P["dacl_split"] = [dsplit[i] for i in P.di]
    P.drop(columns=["qi", "di"]).sort_values("inliers", ascending=False) \
        .to_csv(out / "pairs.csv", index=False)

    flagged = S2[S2.flag]
    null = np.concatenate([C["null_inliers"].values, S2["second_inliers"].values])
    summary = {
        "mode": a.mode,
        f"n_{qn}": int(len(S2)), "n_basis": int(len(dacl)),
        "n_basis_gagal_dibaca": int(D["n_err"]),
        f"n_{qn}_flag": int(len(flagged)),
        f"n_{qn}_flag_per_split": flagged["query_split"].value_counts().to_dict(),
        f"n_{qn}_per_split": S2["query_split"].value_counts().to_dict(),
        f"n_{qn}_cek_dhash": int(S2.cek_dhash.sum()),
        f"n_{qn}_fitur_sedikit_lt100": int((S2.n_kp < 100).sum()),
        f"titik_sift_{qn}_p5_p50": [float(np.percentile(S2.n_kp, 5)), float(S2.n_kp.median())],
        "titik_sift_kontrol_min_p50": [int(C.n_kp.min()), float(C.n_kp.median())],
        f"{qn}_flag_per_split_basis": flagged["best_dacl_split"].value_counts().to_dict(),
        f"{qn}_inliers_p50_p99_max": [float(np.percentile(S2.best_inliers, 50)),
                                      float(np.percentile(S2.best_inliers, 99)),
                                      int(S2.best_inliers.max())],
        "kontrol_ditemukan": f"{int(C.found.sum())}/{len(C)}",
        "kontrol_inlier_sumber_min_median": [int(C.source_inliers.min()),
                                             float(C.source_inliers.median())],
        "kontrol_rank_sumber_ditemukan_di_topk": f"{int((C.source_rank > 0).sum())}/{len(C)}",
        "kontrol_di_topk_per_metode": method_hits,
        "inlier_bukan_pasangan_p99_max": [float(np.percentile(null, 99)), int(null.max())],
        "params": {k: v for k, v in vars(a).items()},
        "menit": round((time.time() - t_start) / 60, 1),
    }
    if not s2ds_mode and len(flagged):
        sn = flagged["selisih_nomor"].dropna()
        summary["flag_selisih_nomor_le5"] = f"{int((sn <= 5).sum())}/{len(flagged)}"
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    print(json.dumps({k: v for k, v in summary.items() if k != "params"}, indent=2,
                     ensure_ascii=False))
    print(f"\nTersimpan di {out}/")
    ok = C.found.mean() >= 0.9 if len(C) else False
    what = "patch S2DS" if s2ds_mode else f"foto {'/'.join(a.query_splits)}"
    base = "foto DACL10k" if s2ds_mode else "foto train"
    print("\nKESIMPULAN:")
    if not ok:
        print("  Kontrol positif kurang dari 90% ditemukan: metode belum cukup peka. "
              "Jangan simpulkan apa pun; laporkan ke Claude.")
    elif len(flagged) == 0:
        print(f"  Tidak ada {what} yang cocok dengan {base} "
              f"(ambang {a.min_inliers} inlier; kontrol ditemukan {summary['kontrol_ditemukan']}).")
    else:
        per = ", ".join(f"{k} {v}/{summary[f'n_{qn}_per_split'].get(k, 0)}"
                        for k, v in summary[f"n_{qn}_flag_per_split"].items())
        verb = "terindikasi berasal dari" if s2ds_mode else "punya tetangga di"
        print(f"  {len(flagged)} {what} {verb} {base} ({per}). "
              "Periksa contoh pasangan di sel berikutnya.")
    if ok and summary[f"n_{qn}_cek_dhash"]:
        print(f"  {summary[f'n_{qn}_cek_dhash']} kueri punya dHash dekat tanpa kecocokan "
              "geometris; lihat di sel berikutnya (biasanya gambar polos, bukan duplikat).")


if __name__ == "__main__":
    main()
