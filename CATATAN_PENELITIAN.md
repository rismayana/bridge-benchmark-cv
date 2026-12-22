# Catatan Penelitian: Benchmark Segmentasi Kerusakan Jembatan

Diperbarui: 22 Desember 2026 (hasil 3 seed: 42, 123, 456)
Repo: `bridge-benchmark-cv`, branch `feat/multilabel-benchmark`

Catatan ini merangkum seluruh project sampai hari ini: tujuan, data, model, cara
pengujian, hasil, temuan, keterbatasan, dan pekerjaan yang tersisa. `README.md`
masih menggambarkan rencana lama (6 model, split resmi DACL10k) dan belum diperbarui.

---

## 1. Ringkasan

Empat model segmentasi dilatih dengan protokol yang sama pada DACL10k untuk
mendeteksi 19 jenis kerusakan dan komponen jembatan. Model lalu diuji di tiga
sisi selain akurasi: ketahanan terhadap gambar rusak, generalisasi ke dua dataset
lain tanpa pelatihan ulang, dan kecepatan.

Setiap model dilatih dengan 3 seed (42, 123, 456). Angka di bawah adalah rata-rata
ketiga seed.

Hasil utama:

- **SegFormer paling akurat di DACL10k** (mIoU 0,444 ± 0,003), unggul signifikan
  atas ketiga model lain dengan arah yang sama di semua seed.
- **Keunggulan itu hilang di S2DS.** SegFormer, UNet-EffNet, dan DeepLabV3+
  setara (0,38–0,40); hanya YOLO11 yang tertinggal. Berlaku di kedua jenis ambang.
- **Di data korosi, SegFormer unggul signifikan atas ketiga model lain** di kedua
  jenis ambang.
- **DeepLabV3+ rapuh terhadap blur** (0,402 turun ke 0,165), konsisten di ketiga seed.
  SegFormer (0,345) dan UNet-EffNet (0,328) jauh lebih tahan.
- **Model tercepat bukan yang paling akurat.** DeepLabV3+ 127 FPS, SegFormer 48 FPS
  (NVIDIA L4). Keempatnya di atas 30 FPS.
- **Korosi berat lebih jarang terlewat** daripada korosi ringan, di semua model.
- **YOLO11 paling tidak stabil antar seed** (SD mIoU 0,016, model lain ≤ 0,005).

---

## 2. Status

| Tahap | Status |
|---|---|
| Pembagian data (manifest, seed 42) | Selesai |
| Konversi ke multi-label | Selesai |
| Training 4 model (seed 42) | Selesai |
| Evaluasi DACL10k + ketahanan | Selesai |
| Uji eksternal S2DS + korosi | Selesai |
| FPS di satu GPU | Selesai |
| Tabel gabungan | Selesai |
| Seed tambahan (123, 456): training, uji eksternal, tabel gabungan | Selesai 22 Desember 2026 |
| Pertanyaan penelitian (RQ) final | Belum |
| Tinjauan pustaka | Belum |
| Naskah paper | Belum |
| Commit kode terbaru ke GitHub | Belum (terakhir `01146d8`) |

---

## 3. Data

### 3.1 DACL10k (data latih dan uji utama)

Foto inspeksi jembatan beton dengan anotasi poligon, 19 kelas:

- **Kerusakan (15):** crack, alligator crack, efflorescence, exposed rebars,
  graffiti, hollowareas, joint tape, restformwork, rockpocket, rust, spalling,
  washouts/concrete corrosion, weathering, wetspot, cavity
- **Komponen (4):** bearing, drainage, expansion joint, protective equipment

**Pembagian data.** Data test resmi DACL10k tidak punya label, sehingga gambar
train + validation resmi dibagi ulang 80:10:10 dengan seed 42:

| Split | Gambar |
|---|---|
| Train | 6328 |
| Val | 791 |
| Test | 791 |

Daftar gambar tiap split disimpan di file manifest (`data/dacl10k/manifest_*.csv`)
supaya semua model memakai pembagian yang persis sama.

**Multi-label.** Sekitar 20% piksel berlabel punya dua kelas atau lebih (misalnya
rust di atas exposed rebars). Format lama hanya menyimpan satu kelas per piksel
sehingga sebagian label hilang (exposed rebars kehilangan sekitar 66% pikselnya).
Karena itu target diubah menjadi 19 kanal terpisah, satu per kelas.

### 3.2 S2DS (uji eksternal)

- 743 gambar, dipakai 4 kelas yang cocok dengan DACL10k:
  crack (gabungan crack + alligator crack), spalling, rust, efflorescence.
- Hanya satu label per piksel, jadi dihitung juga IoU "longgar" yang tidak
  menghukum prediksi pada piksel berlabel kelas lain.
- **Lisensi: hanya untuk keperluan akademik dan tidak boleh disebarkan.** Data
  hanya diunduh ke runtime Colab (`/content`), tidak disimpan di Drive bersama
  atau GitHub.

### 3.3 Corrosion Condition State (uji eksternal)

- 440 gambar; 8 dikeluarkan karena mask tidak sejajar dengan foto. **Dipakai 432.**
- Label 1 = Fair, 2 = Poor, 3 = Severe, semuanya dipetakan ke kelas rust.
- Dihitung juga recall per tingkat keparahan.
- Karat ringan dan serpihan karat sengaja tidak dilabeli oleh pembuat dataset,
  sehingga sebagian "salah positif" mungkin sebenarnya karat.

---

## 4. Model

| Model | Arsitektur | Bobot awal | Parameter |
|---|---|---|---|
| SegFormer | MiT-B2 (Transformer) | ADE20K (segmentasi) | 27,4 jt |
| DeepLabV3+ | ResNet-50 | ImageNet (klasifikasi) | 26,7 jt |
| UNet-EffNet | EfficientNet-B4 | ImageNet (klasifikasi) | 20,2 jt |
| YOLO11 | YOLO11m-seg (instance segmentation) | COCO (segmentasi instance) | 22,4 jt |

Model awalnya direncanakan 6–7. Dikurangi menjadi 4 agar analisis bisa lebih
dalam. UNet-ResNet101 dan YOLOv8 ditunda.

---

## 5. Protokol pelatihan

Sama untuk semua model kecuali yang ditandai.

| Pengaturan | Nilai |
|---|---|
| Ukuran gambar | 512 × 512 |
| Batch | 8 |
| Epoch maksimum | 50, berhenti dini jika 10 epoch tanpa perbaikan |
| Optimizer | AdamW, lr 1e-4 |
| Warmup | 3 epoch |
| Jadwal lr | Cosine (PyTorch); linear ke lrf 0,01 (YOLO11) |
| Loss | 0,5 BCE + 0,5 Dice, sigmoid per kelas (PyTorch); loss bawaan Ultralytics (YOLO11) |
| Presisi | Mixed precision (AMP) |
| Seed | 42, 123, 456 (satu run per seed) |

**Augmentasi berbeda antara kedua kelompok (penting untuk analisis ketahanan):**

- **PyTorch (SegFormer, DeepLabV3+, UNet):** flip, rotasi 90°, kecerahan/kontras
  ±0,3, color jitter, dan **Gaussian/ISO noise (p = 0,2)**. Tidak ada blur.
- **YOLO11:** augmentasi bawaan Ultralytics (mosaic, HSV, translate, scale, flip),
  **tanpa noise**. Augmentasi ringan albumentations bawaan Ultralytics (termasuk
  blur dengan peluang 0,01) tidak aktif karena albumentations dikunci di 1.4.3.

YOLO11 juga memakai `warmup_bias_lr = 0`, karena nilai bawaan 0,1 terlalu besar
untuk AdamW, dan `overlap_mask = False` agar mask yang bertumpuk tidak dipotong.

**Riwayat training:**

| Model | Seed | Epoch dijalankan | Epoch terbaik | Lama | GPU |
|---|---|---|---|---|---|
| SegFormer | 42 | 50 | 43 | 210 menit | tidak dicatat |
| SegFormer | 123 | 50 | 50 | 212 menit | L4 |
| SegFormer | 456 | 50 | 43 | 212 menit | L4 |
| DeepLabV3+ | 42 | 43 (berhenti dini) | 33 | 219 menit | tidak dicatat |
| DeepLabV3+ | 123 | 42 (berhenti dini) | 32 | 231 menit | T4 |
| DeepLabV3+ | 456 | 50 | 40 | 203 menit | T4 (epoch 1–29), lalu L4 |
| UNet-EffNet | 42 | 50 | 46 | 199 menit | tidak dicatat |
| UNet-EffNet | 123 | 50 | 46 | 197 menit | L4 |
| UNet-EffNet | 456 | 49 (berhenti dini) | 39 | 194 menit | L4 |
| YOLO11 | 42 | 43 (berhenti dini) | 33 | 72 menit | L4 |
| YOLO11 | 123 | 42 (berhenti dini) | 32 | 152 menit | T4 |
| YOLO11 | 456 | 50 | 42 | 151 menit | T4 (epoch 1–32), lalu L4 |

Lama training tidak bisa dibandingkan antar model karena GPU-nya berbeda. Run yang
terputus dilanjutkan dari checkpoint terakhir; pindah GPU di tengah run tidak
mengubah pengaturan training. Kolom GPU di `benchmark_runs.csv` berisi GPU sesi
terakhir (sesi evaluasi).

---

## 6. Protokol evaluasi

### 6.1 DACL10k (internal)

- Metrik per kelas: IoU, F1, precision, recall. Semua piksel dievaluasi.
- **Alarm palsu:** proporsi piksel tanpa label yang ditandai sebagai kelas apa pun.
- Ambang: 0,5 untuk model PyTorch, confidence 0,25 untuk YOLO11.
- Prediksi YOLO11 (instance) diubah ke mask per kelas dengan menggabungkan
  semua instance kelas yang sama.

### 6.2 Ketahanan (robustness)

Data test yang sama diberi gangguan dengan seed tetap, sehingga semua model
diuji pada gambar rusak yang identik:

| Gangguan | Pengaturan |
|---|---|
| Blur | Gaussian blur, kernel 7–11 |
| Noise | Gaussian noise, varians 80–150 |
| Kecerahan | Kecerahan ±0,5, kontras ±0,4 |

### 6.3 Uji eksternal

- Model diuji **tanpa pelatihan ulang**.
- **Ambang tiap model disetel di validasi DACL10k** (bukan di data uji) dan menjadi
  hasil utama. Ambang bawaan (0,5 / 0,25) dilaporkan sebagai analisis sensitivitas.
- Ambang disetel per run (seed 42 / 123 / 456): SegFormer 0,30 / 0,15 / 0,25;
  DeepLabV3+ 0,35 / 0,45 / 0,30; UNet-EffNet 0,40 / 0,40 / 0,25; YOLO11
  0,15 / 0,15 / 0,25. Ambang terbaik berubah antar seed, padahal mIoU validasi
  di sekitar ambang terbaik hampir datar.
- Statistik: bootstrap 10.000 kali di tingkat gambar, perbandingan berpasangan antar
  model, koreksi Holm. Skor model = rata-rata ketiga seed; bootstrap memakai
  sampel gambar yang sama untuk semua seed dan model.
- **Aturan klaim:** perbedaan hanya diklaim jika signifikan setelah koreksi Holm
  **dan** arahnya sama di ketiga seed (`klaim_kuat`).
- Karena proporsi kerusakan berbeda antar dataset, IoU antar dataset tidak bisa
  dibandingkan langsung. Dilaporkan juga prevalensi, recall, dan tingkat salah
  positif (fpr).

### 6.4 Kecepatan

- Keempat model diukur ulang di **satu GPU (NVIDIA L4)**.
- Batch 1, 512 × 512, float32, dihitung sampai menjadi mask (YOLO11 termasuk NMS).
- 8 gambar test yang sama untuk semua model, 5 putaran × 200 gambar, model
  diukur bergiliran. Dilaporkan median.

---

## 7. Hasil

Semua angka di bagian ini adalah rata-rata 3 seed (42, 123, 456), ± SD antar seed.

### 7.1 Ringkasan DACL10k (test, 791 gambar)

| Model | mIoU | F1 | Precision | Recall | Alarm palsu | FPS (L4) |
|---|---|---|---|---|---|---|
| SegFormer | **0,444 ± 0,003** | **0,586** | **0,630** | **0,555** | **0,098** | 48 |
| UNet-EffNet | 0,419 ± 0,004 | 0,561 | 0,599 | 0,543 | 0,113 | 50 |
| DeepLabV3+ | 0,402 ± 0,005 | 0,547 | 0,588 | 0,526 | 0,116 | **127** |
| YOLO11 | 0,352 ± 0,016 | 0,490 | 0,551 | 0,467 | 0,160 | 64 |

mIoU per seed: SegFormer 0,441 / 0,444 / 0,448; UNet-EffNet 0,416 / 0,418 / 0,423;
DeepLabV3+ 0,407 / 0,401 / 0,397; YOLO11 0,354 / 0,336 / 0,368.

Uji berpasangan (19 kelas, kedua jenis ambang): **semua enam pasangan berbeda
signifikan dengan arah yang sama di ketiga seed.** Urutannya SegFormer >
UNet-EffNet > DeepLabV3+ > YOLO11. Selisih UNet-EffNet vs DeepLabV3+ kecil
(0,016) tetapi konsisten. Dengan satu seed, pasangan ini belum terbukti berbeda.

### 7.2 IoU per kelas (DACL10k test)

| Kelas | YOLO11 | SegFormer | DeepLabV3+ | UNet-EffNet |
|---|---|---|---|---|
| crack | 0,211 | **0,282** | 0,250 | 0,246 |
| alligator crack | 0,312 | **0,482** | 0,414 | 0,351 |
| efflorescence | 0,321 | **0,417** | 0,372 | 0,391 |
| exposed rebars | 0,223 | **0,509** | 0,491 | 0,470 |
| graffiti | 0,607 | **0,738** | 0,657 | 0,681 |
| hollowareas | 0,492 | **0,543** | 0,471 | 0,503 |
| joint tape | 0,287 | **0,365** | 0,308 | 0,337 |
| restformwork | 0,291 | **0,354** | 0,300 | 0,321 |
| rockpocket | 0,078 | 0,141 | **0,172** | 0,161 |
| rust | 0,414 | **0,515** | 0,479 | 0,477 |
| spalling | 0,380 | **0,421** | 0,399 | 0,397 |
| washouts/concrete corrosion | 0,076 | 0,073 | **0,111** | 0,085 |
| weathering | 0,318 | **0,383** | 0,334 | 0,343 |
| wetspot | 0,130 | **0,255** | 0,198 | 0,190 |
| cavity | 0,072 | 0,143 | 0,099 | **0,152** |
| bearing | 0,671 | 0,717 | 0,670 | **0,728** |
| drainage | 0,576 | 0,690 | 0,583 | **0,713** |
| expansion joint | 0,591 | 0,660 | 0,648 | **0,672** |
| protective equipment | 0,645 | **0,752** | 0,674 | 0,738 |
| **Rata-rata** | 0,352 | **0,444** | 0,402 | 0,419 |

Rata-rata 3 seed. SegFormer terbaik di 13 dari 19 kelas, UNet-EffNet di 4
(termasuk 3 dari 4 kelas komponen), DeepLabV3+ di 2. Dengan seed 42 saja,
SegFormer terbaik atau seri di 17 kelas; sebagian keunggulan per kelas itu
ternyata tidak stabil. Kelas kecil (washouts, cavity, rockpocket, crack) sulit
bagi semua model.

### 7.3 Ketahanan (mIoU DACL10k test)

| Model | Normal | Blur | Noise | Kecerahan |
|---|---|---|---|---|
| SegFormer | **0,444** | **0,345 ± 0,002** | **0,431 ± 0,005** | **0,419 ± 0,003** |
| UNet-EffNet | 0,419 | 0,328 ± 0,026 | 0,405 ± 0,002 | 0,389 ± 0,005 |
| DeepLabV3+ | 0,402 | 0,165 ± 0,012 | 0,377 ± 0,005 | 0,369 ± 0,004 |
| YOLO11 | 0,352 | 0,227 ± 0,017 | 0,205 ± 0,029 | 0,301 ± 0,013 |

- **Koreksi dari hasil seed 42:** dengan seed 42 saja UNet-EffNet tampak paling
  tahan blur (0,356). Seed lain memberi 0,305 dan 0,323, sehingga rata-ratanya
  di bawah SegFormer. Klaim "UNet-EffNet paling tahan blur" **tidak dipakai**.
- DeepLabV3+ turun ke sekitar 0,16 pada blur di ketiga seed (0,166 / 0,152 / 0,176).
- Pada gambar blur (seed 42), alarm palsu DeepLabV3+ turun dari 0,124 ke 0,019:
  model nyaris berhenti menandai apa pun.
- **Penurunan YOLO11 pada noise kemungkinan besar dipengaruhi augmentasi**: hanya
  model PyTorch yang dilatih dengan noise (lihat bagian 5). Perbandingan noise
  antara YOLO11 dan model lain tidak adil dan harus ditulis demikian.
- Ketahanan baru punya SD antar seed, belum punya selang kepercayaan bootstrap
  atau uji signifikansi, dan tiap gangguan baru diuji di satu tingkat kekuatan.

### 7.4 Uji eksternal (ambang hasil penyetelan)

| Model | DACL10k (4 kelas) | S2DS (4 kelas) | DACL10k (rust) | Korosi (rust) |
|---|---|---|---|---|
| SegFormer | **0,450** | 0,383 | **0,516** | **0,612** |
| DeepLabV3+ | 0,412 | 0,384 | 0,482 | 0,567 |
| UNet-EffNet | 0,402 | **0,393** | 0,478 | 0,568 |
| YOLO11 | 0,344 | 0,334 | 0,411 | 0,564 |

Dengan ambang bawaan: S2DS SegFormer 0,404, UNet-EffNet 0,402, DeepLabV3+ 0,393,
YOLO11 0,357; korosi SegFormer 0,606, UNet-EffNet 0,568, DeepLabV3+ 0,565,
YOLO11 0,543. Tabel: `outputs/external/tables_tuned_3seed/` dan
`tables_default_3seed/`.

**S2DS:**
- SegFormer, DeepLabV3+, dan UNet-EffNet tidak berbeda signifikan (selisih ≤ 0,010,
  arah berganti antar seed). Ketiganya signifikan lebih baik dari YOLO11, di kedua
  jenis ambang dan di ketiga seed.
- Penurunan dari DACL10k (4 kelas) ke S2DS: SegFormer 0,067 (selang 95%
  0,019–0,111) dengan ambang tuned; dengan ambang bawaan 0,048 (−0,000–0,094),
  di batas signifikan. Model lain tidak turun signifikan (≤ 0,029).
- Semua model menandai terlalu banyak area: recall 0,88–0,91, tetapi precision
  hanya 0,36–0,42. Ambang tuned bahkan menurunkan IoU S2DS dibanding ambang
  bawaan (SegFormer 0,383 vs 0,404). Ambang yang disetel di DACL10k tidak
  berpindah ke S2DS.

**Korosi:**
- SegFormer signifikan lebih baik dari **ketiga** model lain, di kedua jenis ambang
  dan dengan arah sama di ketiga seed (selisih 0,04–0,06).
- DeepLabV3+, UNet-EffNet, dan YOLO11 tidak berbeda signifikan satu sama lain.
- IoU korosi lebih tinggi dari DACL10k karena karat menutupi sekitar 25% gambar
  (DACL10k sekitar 2%), bukan karena model lebih baik di data itu.

**Recall per tingkat keparahan korosi (ambang tuned):**

| Model | Fair | Poor | Severe |
|---|---|---|---|
| SegFormer | 0,68 | 0,84 | 0,82 |
| DeepLabV3+ | 0,66 | 0,82 | 0,79 |
| UNet-EffNet | 0,64 | 0,80 | 0,83 |
| YOLO11 | 0,63 | 0,85 | 0,84 |

**Sensitivitas terhadap ambang.** Dengan 3 seed, kedua kesimpulan yang dulu berubah
(YOLO11 vs UNet-EffNet di S2DS; SegFormer vs YOLO11 di korosi) kini sama di kedua
jenis ambang. Yang masih berubah hanya kelas rust di DACL10k: SegFormer vs
UNet-EffNet signifikan dengan ambang tuned (p Holm 0,047) tetapi tidak dengan
ambang bawaan (0,056). Pasangan ini tidak diklaim.

### 7.5 Kecepatan (NVIDIA L4)

| Model | FPS | Waktu per gambar | Parameter |
|---|---|---|---|
| DeepLabV3+ | 127 | 7,9 ms | 26,7 jt |
| YOLO11 | 64 | 15,7 ms | 22,4 jt |
| UNet-EffNet | 50 | 19,9 ms | 20,2 jt |
| SegFormer | 48 | 20,7 ms | 27,4 jt |

Selisih antar putaran kurang dari 3%. FPS di `final_summary.json` (dari sesi
training) diukur di GPU berbeda dan tidak dipakai.

---

## 8. Temuan (3 seed)

1. **Peringkat benchmark tidak berpindah utuh ke data lain.** SegFormer jelas
   terbaik di DACL10k dan korosi, tetapi setara dengan dua CNN di S2DS.
2. **Ketahanan dan akurasi adalah dua hal berbeda.** DeepLabV3+ berada di urutan
   ketiga untuk akurasi, tetapi paling rapuh terhadap blur (di bawah YOLO11).
3. **Tukar-menukar akurasi dan kecepatan jelas**, tetapi semua model cukup cepat
   untuk video, sehingga akurasi dan ketahanan lebih menentukan.
4. **Ambang yang disetel di satu dataset tidak cocok di dataset lain**
   (over-segmentasi di S2DS), dan ambang terbaik pun berubah antar seed.
5. **Kerusakan paling berat paling jarang terlewat** pada data korosi.
6. **Satu seed bisa menyesatkan.** Klaim "UNet-EffNet paling tahan blur" dan
   keunggulan SegFormer di 17 kelas hanya muncul di seed 42. Sebaliknya, selisih
   kecil UNet-EffNet vs DeepLabV3+ di DACL10k ternyata konsisten.
7. **YOLO11 paling sensitif terhadap seed** (rentang mIoU 0,336–0,368).

---

## 9. Keterbatasan

1. **Hanya 3 seed per model.** Cukup untuk melihat arah yang konsisten, tetapi
   terlalu sedikit untuk memperkirakan variasi antar pelatihan dengan teliti.
   Training memakai GPU berbeda (L4 dan T4, beberapa run pindah GPU saat resume).
2. **Bobot awal berbeda** (ADE20K, COCO, ImageNet). Yang dibandingkan adalah model
   beserta bobot awalnya, bukan arsitekturnya saja.
3. **YOLO11 adalah model segmentasi instance** yang hasilnya diubah ke mask per
   kelas, dengan loss dan augmentasi bawaan Ultralytics.
4. **Augmentasi tidak sama**: noise hanya ada di pelatihan model PyTorch.
5. **Ketahanan** baru punya SD antar seed (tanpa selang kepercayaan bootstrap)
   dan hanya satu tingkat gangguan.
6. **Tumpang tindih gambar S2DS dan DACL10k belum diperiksa.**
7. **Gambar S2DS** adalah potongan dari foto yang lebih besar, sehingga bisa saling
   berkaitan dan selang kepercayaannya terlalu sempit.
8. **Aturan pelabelan berbeda antar dataset** (S2DS satu label per piksel; data
   korosi tidak melabeli karat ringan).
9. **Perbandingan dengan paper DACL10k (mIoU sekitar 0,42) hanya acuan kasar**,
   karena data test dan formulasinya berbeda.

---

## 10. Pekerjaan berikutnya

| Prioritas | Pekerjaan | Butuh GPU? |
|---|---|---|
| 1 | Tetapkan pertanyaan penelitian (RQ) dan klaim kebaruan | Tidak |
| 2 | Kerangka paper dan draf bagian Metode | Tidak |
| 3 | Selang kepercayaan untuk ketahanan, beberapa tingkat gangguan | Sedikit |
| 4 | Periksa tumpang tindih gambar S2DS dan DACL10k | Tidak |
| 5 | ~~Seed tambahan~~ (selesai 22 Desember 2026) | – |
| 6 | Tinjauan pustaka | Tidak |
| 7 | Grafik akurasi vs kecepatan, grafik ketahanan, contoh prediksi berdampingan | Tidak |
| 8 | Perbarui `README.md` | Tidak |
| 9 | Commit dan push kode terbaru | Tidak |

Ide yang belum diputuskan:
- Studi kasus video drone Jembatan Fisabilillah, Batam (tautan video masih diusahakan).
- UNet dengan encoder MiT-B2 untuk perbandingan CNN vs Transformer yang terkontrol.
- Kerangka "Beyond Accuracy" di `saran arah penelitian.md` sebagai arah paper.

---

## 11. Alur kerja di Colab

1. **`notebooks/colab_1_siapkan_data.ipynb`** (runtime CPU, sekali saja): membuat
   cache gambar 512 × 512 di Drive (`data/dacl10k_yolo.zip`, `data/dacl10k_cache/`).
2. **`notebooks/colab_2_training.ipynb`** (GPU): pilih `MODEL` dan `MODE`.
   `uji` = 1 epoch dengan sedikit data; `penuh` = 50 epoch, lalu evaluasi.
   Bisa dilanjutkan jika terputus. Runtime diputus otomatis setelah selesai.
3. **`notebooks/external_test.ipynb`** (GPU L4): uji S2DS dan korosi, lalu statistik.
4. **`notebooks/colab_3_fps.ipynb`** (GPU L4): FPS keempat model di satu GPU.
5. **`python eval/merge_results.py`** (lokal atau CPU): tabel dan grafik gabungan.

Aturan kerja:
- Kerjakan apa pun yang tidak butuh GPU di runtime CPU, untuk menghemat kuota.
- Satu model hanya boleh dijalankan di satu sesi pada satu waktu.
- Kolaborator memakai akunnya sendiri dengan shortcut folder di
  `MyDrive/Penelitian/bridge-benchmark-cv`, dan menyimpan salinan notebook sendiri.
- Catat jenis GPU setiap sesi training.

---

## 12. Peta file

| Lokasi | Isi |
|---|---|
| `train/run.py` | Training + evaluasi satu model dalam satu perintah |
| `train/trainer.py` | Loop training model PyTorch |
| `datasets/dacl10k_loader.py` | Dataset DACL10k multi-label, augmentasi, gangguan |
| `datasets/build_yolo_dataset.py` | Cache gambar dan konversi format YOLO |
| `datasets/external_data.py` | Unduh dan baca S2DS dan data korosi |
| `eval/evaluate_internal.py` | Evaluasi DACL10k, ketahanan, FPS awal |
| `eval/external_test.py`, `eval/external_stats.py` | Uji eksternal dan statistiknya |
| `eval/measure_fps.py` | FPS di satu GPU |
| `eval/merge_results.py` | Tabel dan grafik gabungan |
| `outputs/<model>/` | Bobot, log training, `final_summary.json` |
| `outputs/results/` | `benchmark_summary.csv`, `benchmark_per_class_iou.csv`, `fps_same_gpu.csv`, hasil per model |
| `outputs/external/` | Hasil uji eksternal (`tables_tuned/` = utama, `tables_default/` = sensitivitas) |
| `outputs/figures/` | Grafik mIoU dan contoh prediksi |
| `outputs_archive/` | Hasil lama (multi-class, uji 1 epoch); tidak dipakai di paper |
| WandB | Project `bridge-benchmark-cv` |

---

## 13. Skenario seed tambahan

**Status: selesai 22 Desember 2026.** Kedelapan run, uji eksternal 3 seed, dan tabel
gabungan sudah dibuat. Hasilnya dipakai di bagian 1, 5, 7, dan 8.

**Tujuan:** memisahkan perbedaan antar model dari keacakan pelatihan. Tiap model dilatih
3 kali (seed 42, 123, 456) dan dilaporkan rata-rata ± simpangan baku.

**Yang berubah antar seed:** urutan gambar, augmentasi acak, dan bobot awal lapisan
yang dilatih dari nol (head). **Yang tetap:** pembagian data (manifest), semua
hyperparameter, bobot pralatih, dan gangguan pada uji ketahanan (seed evaluasi tetap 42).
Ambang uji eksternal disetel ulang per run di validasi DACL10k.

Catatan: hasil di GPU tidak sepenuhnya deterministik, sehingga seed yang sama pun bisa
memberi angka yang sedikit berbeda. Hal ini termasuk dalam variasi yang ingin diukur.

### 13.1 Daftar run

| Run | Folder hasil | Perkiraan di L4 |
|---|---|---|
| segformer, seed 123 | `outputs/segformer_s123/` | 3,5 jam |
| segformer, seed 456 | `outputs/segformer_s456/` | 3,5 jam |
| deeplabv3, seed 123 | `outputs/deeplabv3_s123/` | sekitar 3,5 jam (seed 42 di GPU lain) |
| deeplabv3, seed 456 | `outputs/deeplabv3_s456/` | sekitar 3,5 jam |
| unet_effnet, seed 123 | `outputs/unet_effnet_s123/` | 3,3 jam |
| unet_effnet, seed 456 | `outputs/unet_effnet_s456/` | 3,3 jam |
| yolov11, seed 123 | `outputs/yolov11_s123/` | 1,2 jam |
| yolov11, seed 456 | `outputs/yolov11_s456/` | 1,2 jam |
| **Total** | | **sekitar 23 jam** |

Usulan pembagian untuk 4 orang (sekitar 4,7–7 jam per orang):

| Orang | Run |
|---|---|
| A | segformer 123, yolov11 123 |
| B | segformer 456, yolov11 456 |
| C | deeplabv3 123, unet_effnet 456 |
| D | unet_effnet 123, deeplabv3 456 |

**Penyimpanan:** satu set 4 model butuh sekitar 1,8 GB (bobot terbaik + checkpoint
terakhir), jadi 2 seed tambahan sekitar 3,7 GB. File tersimpan di kuota Drive orang yang
menjalankannya. Checkpoint terakhir jangan dihapus, karena dipakai untuk mengenali run
yang sudah selesai.

### 13.2 Langkah per run (`colab_2_training.ipynb`)

1. Pakai salinan notebook yang baru (versi lama belum punya pilihan `SEED`).
2. Runtime **GPU L4**.
3. Isi `MODEL`, `SEED` (123 atau 456), `MODE = uji`, lalu Run all. Tunggu
   `UJI CEPAT LULUS: <model>_s<seed>`.
4. Ganti `MODE = penuh`, lalu Run all di sesi yang sama.
5. Kalau terputus: isian yang sama, Run all, pastikan muncul `LANJUT dari epoch ...`.
6. Jangan menjalankan run (model + seed) yang sama di dua sesi sekaligus.

### 13.3 Setelah kedelapan run selesai

1. `external_test.ipynb` (GPU L4): ubah `SEEDS = [42, 123, 456]`, lalu jalankan sel 1–6.
   Run seed 42 yang sudah diuji dilewati otomatis. Tabel tersimpan di
   `outputs/external/tables_tuned_3seed/` dan `tables_default_3seed/`.
2. `python eval/merge_results.py` (lokal, tanpa GPU): tabel rata-rata ± simpangan baku
   dan grafik dengan batang galat.
3. FPS tidak perlu diukur ulang (arsitektur sama).

### 13.4 Aturan membaca hasil

- Skor model = rata-rata antar seed. Simpangan baku dan rentang antar seed dilaporkan.
- Klaim "model A lebih baik dari B" hanya jika **`klaim_kuat = True`** di `pairwise.csv`:
  signifikan setelah koreksi Holm **dan** arah selisihnya sama di semua pasangan seed.
- Selang kepercayaan bootstrap tetap hanya mencakup variasi gambar untuk model
  rata-rata. Variasi antar seed dibaca dari kolom `miou_seed_sd`, `miou_seed_min/max`,
  dan `diff_min/max_antar_seed`.
- Dengan 3 seed, simpangan baku masih kasar. Tulis sebagai keterbatasan.

### 13.5 Perubahan kode (21 Desember 2026)

- `train/run.py`: pilihan `--seed`; nama run `<model>_s<seed>` (seed 42 tanpa akhiran).
- `eval/external_test.py`: `run_name`, `arch_of`, `seed_of`; pilihan `--seeds`; run yang
  hasilnya sudah ada untuk checkpoint yang sama dilewati (`--redo` untuk mengulang).
- `eval/evaluate_internal.py`: `final_summary.json` mencatat `arch`, `seed`, dan `gpu`.
- `eval/external_stats.py`: pilihan `--seeds`; rata-rata antar seed, kolom variasi antar
  seed, dan `klaim_kuat`. Dengan satu seed hasilnya identik dengan versi sebelumnya
  (sudah dicek).
- `eval/merge_results.py`: `benchmark_runs.csv` (per run) dan `benchmark_summary.csv`
  (rata-rata ± SD per model).
- Notebook `colab_2_training.ipynb` dan `external_test.ipynb`: pilihan `SEED`/`SEEDS`.

Diuji lokal di CPU dengan data mini: training seed 123 (SegFormer) dan 456 (YOLO11
nano) sampai evaluasi, uji eksternal pada DACL10k mini, statistik dan tabel gabungan
dengan seed buatan. Lalu dijalankan penuh di GPU Colab (L4 dan T4).

Perbaikan 22 Desember 2026: `evaluate_internal._history` menjumlahkan waktu training
YOLO11 per segmen, karena kolom `time` Ultralytics mulai dari nol setiap resume.
`outputs/yolov11_s456/final_summary.json` sudah dikoreksi (151 menit).
