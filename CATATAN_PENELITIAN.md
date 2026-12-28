# Catatan Penelitian: Benchmark Segmentasi Kerusakan Jembatan

[English](RESEARCH_NOTES.md) | **Bahasa Indonesia**

Diperbarui: 28 Desember 2026 (hasil 3 seed: 42, 123, 456)
Repo: `bridge-benchmark-cv`, branch `feat/multilabel-benchmark`

Catatan ini merangkum seluruh project sampai hari ini: tujuan, data, model, cara
pengujian, hasil, temuan, keterbatasan, dan pekerjaan yang tersisa. Naskah disubmit
ke *Automation in Construction* pada 28 Desember 2026 (tag `v1.0-submission`).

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

### Pertanyaan penelitian (disepakati 22 Desember 2026)

**Judul kerja:** *Beyond Benchmark Accuracy: Robustness, Cross-Dataset Generalization,
and Efficiency of Segmentation Models for Bridge Damage Inspection*

**Benang merah:** apakah model yang menang di benchmark juga paling andal untuk
inspeksi jembatan?

| RQ | Pertanyaan | Jawaban dari hasil 3 seed |
|---|---|---|
| **RQ1** Akurasi per kelas | Bagaimana empat keluarga model (Transformer, dua CNN encoder-decoder, model instance segmentation) dibandingkan pada segmentasi multi-label 19 kelas kerusakan jembatan, terutama kelas kecil dan jarang? | Urutan SegFormer > UNet-EffNet > DeepLabV3+ > YOLO11, keenam pasangan signifikan dan konsisten. SegFormer terbaik di 13 kelas, UNet-EffNet di 3 dari 6 kelas objek. Kelas kecil sulit bagi semua model. |
| **RQ2** Ketahanan | Apakah peringkat akurasi bertahan saat gambar mengalami gangguan khas lapangan (blur, noise, pencahayaan)? | Model teratas tetap teratas, tetapi model tengah bisa jatuh drastis: DeepLabV3+ (paling cepat) turun ke 0,165 saat blur, di bawah YOLO11. Perbandingan noise dibatasi ke tiga model PyTorch karena augmentasi YOLO11 berbeda. Uji multi-tingkat (7.3b): pada JPEG peringkat terbalik (UNet > SegFormer) dan YOLO11 runtuh. |
| **RQ3** Generalisasi lintas dataset | Apakah keunggulan di DACL10k bertahan pada dataset yang dilabeli secara independen, tanpa pelatihan ulang? | Tergantung dataset: keunggulan SegFormer hilang di S2DS tetapi bertahan di data korosi. Ambang yang disetel di DACL10k tidak berpindah ke dataset lain dan tidak stabil antar seed. Tidak ada tumpang tindih S2DS–DACL10k (bagian 7.4b). |
| **RQ4** Relevansi praktis | Bagaimana keseimbangan akurasi, ketahanan, kecepatan, dan kemampuan menangkap kerusakan berat untuk inspeksi nyata? | Semua model di atas 30 FPS (L4); DeepLabV3+ tercepat tetapi rapuh blur; kerusakan korosi berat lebih jarang terlewat di semua model. |
| RQ5 (opsional) | Bagaimana model bekerja pada video drone Jembatan Fisabilillah? | Hanya jika video didapat; kualitatif. |

**Kontribusi metodologis (bukan RQ):** benchmark satu seed bisa menyesatkan. Dua
klaim dari seed 42 gugur ("UNet-EffNet paling tahan blur", "SegFormer unggul di 17
kelas"), sementara selisih kecil UNet-EffNet vs DeepLabV3+ ternyata konsisten.

**Aturan penulisan:**
- Tulis sebagai pertanyaan evaluasi, bukan hipotesis: RQ disusun setelah hasil keluar.
- Klaim mengikuti bukti: jangan menulis "SegFormer paling unggul" tanpa menyebut S2DS,
  atau "YOLO11 paling lemah terhadap noise" tanpa menyebut perbedaan augmentasi.
- Hanya klaim perbedaan dengan `klaim_kuat = True`.

---

## 2. Status

| Tahap | Status |
|---|---|
| Pembagian data (manifest, seed 42) | Selesai |
| Konversi ke multi-label | Selesai |
| Training 4 model × 3 seed | Selesai |
| Evaluasi DACL10k + ketahanan | Selesai |
| Ketahanan multi-tingkat (6 × 5 tingkat) | Selesai 23 Desember 2026 (bagian 7.3b) |
| Uji eksternal S2DS + korosi | Selesai |
| FPS di satu GPU | Selesai |
| Tabel gabungan | Selesai |
| Seed tambahan (123, 456): training, uji eksternal, tabel gabungan | Selesai 22 Desember 2026 |
| Pertanyaan penelitian (RQ) final | Disepakati 22 Desember 2026 (bagian 1) |
| Cek tumpang tindih S2DS–DACL10k | Selesai 22 Desember 2026: tidak ditemukan (bagian 7.4b) |
| Cek foto bertetangga test–train DACL10k | Selesai 23 Desember 2026: 47/791 foto test, dampak kecil (bagian 7.4c) |
| Tinjauan pustaka | Selesai |
| Naskah paper | Disubmit ke *Automation in Construction*, 28 Desember 2026 |
| Versi yang disubmit | Tag `v1.0-submission` (commit `622cbfd`) |

---

## 3. Data

### 3.1 DACL10k (data latih dan uji utama)

Foto inspeksi jembatan beton dengan anotasi poligon, 19 kelas:

- **Kerusakan (13, sesuai taksonomi resmi):** crack, alligator crack, efflorescence,
  exposed rebars, graffiti, hollowareas, rockpocket, rust, spalling,
  washouts/concrete corrosion, weathering, wetspot, cavity
- **Objek/komponen (6):** bearing, drainage, expansion joint, protective equipment,
  joint tape, restformwork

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
(termasuk 3 dari 6 kelas objek), DeepLabV3+ di 2. Dengan seed 42 saja,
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

### 7.3b Ketahanan multi-tingkat (23 Desember 2026)

6 gangguan × 5 tingkat + bersih, 12 run (4 model × 3 seed), 791 gambar test, GPU L4.
Bootstrap 10.000 per gambar, uji berpasangan + Holm, `klaim_kuat` = signifikan dan arah
sama di ketiga seed. Hasil: `outputs/robustness_levels/tables/`.

Cek kondisi bersih cocok dengan hasil utama: SegFormer 0,444; UNet 0,419; DeepLabV3+ 0,402; YOLO11 0,352.

Retensi (rata-rata mIoU tingkat 1–5 dibagi mIoU bersih):

| Gangguan | SegFormer | UNet-EffNet | DeepLabV3+ | YOLO11 |
|---|---|---|---|---|
| Gaussian blur | **0,54** | 0,50 | 0,26 | 0,36 |
| Motion blur | 0,49 | **0,54** | 0,30 | 0,32 |
| Noise | **0,87** | 0,84 | 0,68 | 0,34* |
| Cahaya redup | **0,97** | 0,95 | 0,86 | 0,96 |
| JPEG | 0,68 | **0,77** | 0,61 | 0,32 |
| Kabut | **0,97** | 0,94 | 0,87 | 0,85 |

\* YOLO11 dilatih tanpa augmentasi noise.

Temuan (klaim kuat kecuali disebut lain):
- **JPEG membalik peringkat:** UNet-EffNet lebih tahan dari SegFormer (retensi +0,088;
  mIoU rata-rata +0,019). Pada tingkat 4–5 UNet unggul jelas (0,290 vs 0,258; 0,193 vs 0,132).
- **YOLO11 runtuh pada JPEG:** 0,277 → 0,173 → 0,078 → 0,028 → 0,008 (kualitas 50 → 7).
  Ini tidak bisa dijelaskan oleh perbedaan augmentasi noise. Penting untuk video drone.
- **Motion blur:** SegFormer dan UNet setara (mIoU tidak signifikan; retensi signifikan
  tetapi arah tidak konsisten antar seed).
- **Gaussian blur:** SegFormer > UNet di mIoU; retensi tidak konsisten antar seed.
  DeepLabV3+ paling rapuh blur, di bawah YOLO11 (klaim kuat).
- **Cahaya redup:** retensi YOLO11 setara SegFormer dan UNet; DeepLabV3+ paling turun.
- **Kabut dan noise:** SegFormer > UNet > DeepLabV3+ (YOLO11 terendah).
- Hasil satu tingkat sebelumnya (bagian 7.3) tetap konsisten; bagian ini menggantikan
  keterbatasan "hanya satu tingkat, tanpa CI".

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

### 7.4b Tumpang tindih S2DS–DACL10k

`eval/check_overlap.py` (Colab T4, 44 menit): 743 patch S2DS dibandingkan dengan 9.920
foto DACL10k (train, validation, testdev/testchallenge). Kandidat dicari dengan SIFT +
kosakata visual dan CNN per ubin, lalu diverifikasi geometris (RANSAC model similaritas).

| Pemeriksaan | Hasil |
|---|---|
| Inlier tertinggi gambar S2DS ke foto DACL10k mana pun | **maksimal 4** (median 3) |
| Kontrol positif (potongan acak foto train, disamarkan) yang sumbernya terdeteksi (≥ 10 inlier) | **37 dari 40** (inlier sumber 17–400, median 132) |
| Kontrol dengan sumber masuk daftar kandidat | 39 dari 40 |
| Pasangan bukan sumber, selain foto bersebelahan dari adegan sama | maksimal 9 |
| S2DS dengan dHash dekat tetapi tanpa kecocokan geometris | 37 (kebetulan; ≤ 4 inlier) |
| S2DS terlalu polos (< 100 titik SIFT) | 3 |

**Kesimpulan:** tidak ada bukti patch S2DS berasal dari foto DACL10k. Dengan kepekaan
sekitar 92% per gambar, peluang semua patch yang tumpang tindih terlewat sangat kecil,
kecuali jumlahnya hanya satu. Uji eksternal S2DS dapat dianggap independen.

Catatan metode: ambang awal 30 inlier terlalu ketat (kontrol ditemukan 32/40). Ambang
10 dipilih dari sebaran pasangan yang pasti tidak cocok (≤ 4, selain foto bersebelahan
dalam DACL10k); dengan ambang 5–15 pun hasilnya sama: 0 patch S2DS, 37/40 kontrol.

### 7.4c Foto bertetangga test–train di DACL10k

`eval/check_overlap.py --mode dacl` (Colab, 39 menit): 791 foto test dibandingkan dengan
6.328 foto train, metode sama dengan 7.4b. Dampaknya dihitung dengan
`eval/leakage_effect.py` (3 seed, image-level bootstrap).

| Pemeriksaan | Hasil |
|---|---|
| Foto test yang punya tetangga di train (≥ 10 inlier) | **47 dari 791 (5,9%)**; 37 di antaranya ≥ 30 inlier |
| Nomor file berdekatan (selisih ≤ 5) | 22 dari 47 |
| Kontrol positif terdeteksi | 39 dari 40 (sumber masuk kandidat 40/40) |
| Inlier median foto test (semua) | 3 |

Dampak ke mIoU (ambang default; ambang tuned memberi kesimpulan sama):

| Model | mIoU semua | mIoU bersih (744 foto) | mIoU bertetangga (47 foto) | Turun jika hanya bersih |
|---|---|---|---|---|
| SegFormer | 0,444 | 0,437 | 0,592 | 0,007 |
| UNet-EffNet | 0,419 | 0,413 | 0,554 | 0,006 |
| DeepLabV3+ | 0,402 | 0,395 | 0,537 | 0,006 |
| YOLO11 | 0,352 | 0,346 | 0,478 | 0,006 |

**Kesimpulan:** foto bertetangga memang dinilai jauh lebih mudah (+0,13 s.d. +0,15 mIoU,
CI tidak memuat 0), jadi ada kebocoran kecil. Tetapi karena hanya 6% foto, skor total
hanya naik sekitar 0,006–0,007, **hampir sama untuk semua model**, dan urutan model tidak
berubah. Selisih antar model (≥ 0,013) jauh lebih besar dari efek ini. Untuk paper,
laporkan juga mIoU subset bersih sebagai pemeriksaan ketahanan.

Catatan: tabel ini sudah diperbaiki (23 Des 2026). Versi lama merata-rata 20 kelas (ikut kelas
bantu "crack (gabungan)"), sehingga berbeda dari tabel utama; kini 19 kelas dan sama dengan tabel utama.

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
5. ~~Ketahanan hanya satu tingkat tanpa CI~~ **sudah diperbaiki (23 Desember 2026,
   bagian 7.3b):** 6 gangguan × 5 tingkat dengan bootstrap dan Holm. Gangguan tetap
   sintetis, belum diuji pada video lapangan.
6. ~~Tumpang tindih S2DS–DACL10k~~ **sudah diperiksa (22 Desember 2026): tidak ditemukan**
   (lihat bagian 7.4b). Tetapi pemeriksaan itu menemukan foto bersebelahan dari adegan yang
   sama **di dalam** DACL10k (misalnya train_2649 dan train_2650). Pembagian acak 80:10:10
   bisa menaruh foto bertetangga di train dan test. **Sudah diperiksa (23 Desember 2026,
   bagian 7.4c):** 47 dari 791 foto test punya tetangga di train; skor internal terlalu
   optimis sekitar 0,006–0,007 mIoU, sama untuk semua model, urutan tidak berubah.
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
| 1 | ~~Tetapkan RQ~~ (selesai, bagian 1) | – |
| 2 | ~~Kerangka paper dan draf bagian Metode~~ (selesai) | – |
| 3 | ~~Ketahanan multi-tingkat~~ (selesai 23 Desember 2026, bagian 7.3b) | – |
| 4 | ~~Tumpang tindih S2DS–DACL10k dan foto bertetangga test–train~~ (selesai, bagian 7.4b–7.4c) | – |
| 5 | ~~Seed tambahan~~ (selesai 22 Desember 2026) | – |
| 6 | ~~Tinjauan pustaka~~ (selesai) | – |
| 7 | ~~Grafik akurasi vs kecepatan, grafik ketahanan, contoh prediksi berdampingan~~ (selesai) | – |
| 8 | ~~Perbarui `README.md`~~ (selesai) | – |
| 9 | ~~Commit dan push~~ (`059d3bd`) | – |

Ide yang belum diputuskan:
- Studi kasus video drone Jembatan Fisabilillah, Batam (tautan video masih diusahakan).
- UNet dengan encoder MiT-B2 untuk perbandingan CNN vs Transformer yang terkontrol.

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
| `eval/check_overlap.py`, `notebooks/cek_tumpang_tindih.ipynb` | Cek tumpang tindih S2DS–DACL10k (hasil di `outputs/overlap/`) |
| `eval/robustness_levels.py`, `eval/robustness_stats.py`, `notebooks/uji_ketahanan_multitingkat.ipynb` | Uji ketahanan 6 gangguan × 5 tingkat untuk 12 run, dengan statistik (hasil di `outputs/robustness_levels/`) |
| `eval/check_overlap.py --mode dacl`, `notebooks/cek_bertetangga_dacl.ipynb`, `eval/leakage_effect.py` | Cek foto test DACL10k yang punya tetangga di train, dan dampaknya ke mIoU (hasil di `outputs/overlap_dacl/`) |
| `outputs/<model>/` | Bobot, log training, `final_summary.json` |
| `outputs/results/` | `benchmark_summary.csv`, `benchmark_per_class_iou.csv`, `fps_same_gpu.csv`, hasil per model |
| `outputs/external/` | Hasil uji eksternal (`tables_tuned_3seed/` = utama, `tables_default_3seed/` = sensitivitas; tanpa `_3seed` = seed 42 saja) |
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

## 14. Uji gangguan gabungan, kurva ambang, dan kerusakan kritis (23 Desember 2026)

- `eval/robustness_compound.py` (GPU, Colab): motion+jpeg, dark+noise, motion+dark+jpeg
  pada tingkat 1-3. Hasil di `outputs/robustness_compound/`.
- `eval/threshold_curve.py` (GPU, Colab): IoU pada ambang 0.05-0.90 untuk DACL10k,
  S2DS, dan korosi. Hasil di `outputs/threshold_curve/`.
- `eval/critical_damage.py` (CPU, lokal): proporsi pasangan (gambar, kelas kritis) yang
  sama sekali tidak tersentuh prediksi; kelas crack, alligator crack, exposed rebars,
  spalling. Membaca hanya bersih, gangguan tunggal tingkat 3, dan gabungan 1-3.
- Notebook: `notebooks/uji_gabungan_dan_ambang.ipynb`. File hasil kini ditulis atomik,
  dan file rusak dikerjakan ulang, jadi aman bila runtime putus.
- Temuan utama: gabungan lebih parah dari komponen terburuk (34 dari 36 kasus); di
  motion+JPEG tingkat 2 mIoU SegFormer = UNet-EffNet, tetapi UNet-EffNet melewatkan
  lebih sedikit kerusakan kritis (0.626 vs 0.679, klaim kuat); kurva ambang datar di
  DACL10k dan korosi, di S2DS terus naik sampai 0.90.
- Manuskrip: Tabel 7 (kerusakan kritis), Tabel 11 (skenario), Tabel 12 (protokol uji
  pra-penerapan); Gambar 5 (gabungan) dan 7 (ambang). `paper/manuscript_AiC_rev2.docx`.

## 15. Revisi 3 manuskrip (23 Desember 2026): tanggapan review ChatGPT rev2 dan Gemini rev2

Analisis baru (tanpa GPU):
- `eval/critical_damage.py --coverage 0.1` / `0.25`: versi ketat metrik miss
  (terlewat bila < 10% / 25% piksel label tertangkap). Hasil `critical_*_cov0.1.csv`, `_cov0.25.csv`.
  - SegFormer tetap paling sedikit melewatkan pada gambar bersih (semua kriteria, klaim kuat);
    keunggulan SegFormer pada gelap + noise tingkat 1–2 juga bertahan.
  - Keunggulan UNet-EffNet pada motion blur + JPEG MELEMAH: tingkat 2 signifikan tetapi satu seed
    berbalik (10% dan 25%); tingkat 3 klaim kuat hanya pada 10%. Artinya keunggulannya pada
    "menemukan sama sekali", bukan pada cakupan. Naskah sudah diperlunak.
- `eval/lenient_pairwise.py`: uji berpasangan lenient IoU S2DS. Ambang tuned: UNet-EffNet > SegFormer
  (0,028; CI 0,011–0,046) dan > DeepLabV3+ (0,019), klaim kuat. Ambang default: tidak ada beda di
  antara tiga model teratas.
- Beda Tabel 4 vs Tabel 9 ternyata BUG: `eval/leakage_effect.py` merata-rata 20 kelas (ikut kelas bantu
  "crack (gabungan)" untuk S2DS). Sudah diperbaiki ke 19 kelas dan dijalankan ulang; Tabel 9 kini sama
  dengan Tabel 4 (SF 0,444 / UNet 0,419 / DLV 0,402 / YOLO 0,352). Kenaikan karena kebocoran tetap
  0,006-0,007, urutan tetap; foto bertetangga 0,13-0,15 lebih tinggi.
- Nama file S2DS hanya nomor urut, jadi cluster bootstrap per foto induk tidak bisa.

Perubahan naskah -> `paper/manuscript_AiC_rev3.docx`: "Speed" dihapus dari judul; metrik diganti
"zero-overlap miss rate" + kriteria ketat; protokol disebut "proposed"; tiga tingkat evaluasi dan
batas klaim (bukan jembatan baru); kalimat S2DS diperlunak; "random split" -> "stratified image-level
split"; paragraf biaya kesalahan (terlewat vs alarm palsu); pesan kualitas pengambilan gambar di
abstrak dan kesimpulan; Tabel 10–12 dirapikan; ambang tuned keempat model; Ref Bouthillier -> MLSys 2021.

Audit klaim vs angka (23 Desember 2026, masih rev3): sekitar 150 angka dicocokkan dengan outputs/.
Diperbaiki: Tabel 9 (bug di atas); "tidak ada model menemukan sepertiga" hanya untuk gabungan tiga
gangguan; abstrak/highlight tidak lagi menyimpulkan "kualitas gambar > model" dari kalimat sebelumnya;
retensi Gaussian blur SegFormer vs UNet tidak konsisten antar seed (kini disebut mean mIoU); variasi FPS
"dalam 3% dari median"; highlight 2 "SegFormer's lead vanished on S2DS".
