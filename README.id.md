# Bridge Benchmark CV

[English](README.md) | **Bahasa Indonesia**

Kode dan hasil untuk naskah *Does the Benchmark Ranking Transfer? A Multi-Seed Audit of Robustness, Cross-Dataset Generalization and Leakage for Bridge Damage Segmentation on DACL10k* (disubmit ke *Automation in Construction* pada 28 Desember 2026; versi yang disubmit diberi tag `v1.0-submission`).

Empat model segmentasi dilatih dengan protokol yang sama pada DACL10k (19 kelas, multi-label), masing-masing dengan tiga seed (42, 123, 456). Model lalu diuji di luar akurasi benchmark:

- ketahanan terhadap 6 gangguan tunggal × 5 tingkat dan 3 gangguan gabungan × 3 tingkat;
- laju luput tanpa tumpang tindih (*zero-overlap miss rate*) untuk kerusakan kritis (crack, alligator crack, exposed rebars, spalling);
- uji tanpa pelatihan ulang pada dua dataset berlabel independen (S2DS dan Corrosion Condition State);
- sensitivitas ambang dan pengaruh seed;
- audit kebocoran: tumpang tindih adegan antara data uji dan data latih;
- kecepatan inferensi pada satu GPU NVIDIA L4.

Perbedaan antar model hanya diklaim bila signifikan setelah bootstrap berpasangan per citra (10.000 sampel ulang) dan koreksi Holm, dan arahnya sama di ketiga seed.

## Hasil utama

Rata-rata tiga seed pada split uji DACL10k (791 citra, ambang bawaan):

| Model | Backbone, bobot awal | mIoU (± SD seed) | FPS (L4, batch 1) |
|---|---|---|---|
| SegFormer-B2 | MiT-B2, ADE20K | **0.444 ± 0.003** | 48 |
| UNet-EfficientNet-B4 | EfficientNet-B4, ImageNet | 0.419 ± 0.004 | 50 |
| DeepLabV3+ | ResNet-50, ImageNet | 0.402 ± 0.005 | **127** |
| YOLO11m-seg | COCO | 0.352 ± 0.016 | 64 |

- Peringkat DACL10k stabil di ketiga seed. Pada data korosi SegFormer tetap terbaik, tetapi pada S2DS SegFormer, UNet-EffNet, dan DeepLabV3+ seri secara statistik.
- Ketahanan tidak mengikuti akurasi. Pada kompresi JPEG UNet-EffNet mengungguli SegFormer, dan pada blur DeepLabV3+ kehilangan sebagian besar prediksinya.
- Gangguan gabungan lebih merusak daripada komponen terburuknya (34 dari 36 kasus). Dengan motion blur, cahaya rendah, dan kompresi pada tingkat 2–3, tidak ada model yang menemukan sepertiga kerusakan kritis.
- Ambang yang disetel pada data validasi DACL10k tidak berlaku di S2DS. Satu seed saja membalik dua kesimpulan.
- Tumpang tindih adegan di dalam split DACL10k menaikkan mIoU kurang dari 0.01 dan tidak mengubah peringkat.

Angka lengkap ada di `outputs/` dan di naskah (`paper/manuscript.md`).

## Data

| Dataset | Peran | Akses |
|---|---|---|
| DACL10k | Latih, validasi, uji | Publik dari pembuatnya. Test resmi tidak berlabel, sehingga train + validation resmi dibagi ulang 80:10:10 secara terstratifikasi di tingkat citra (6328 / 791 / 791). Daftar citra per split ada di `data/dacl10k/manifest_*.csv`. |
| S2DS | Uji eksternal (4 kelas) | Hanya untuk penggunaan akademik dan **tidak didistribusikan ulang** di repo ini. Minta langsung ke pembuatnya. |
| Corrosion Condition State | Uji eksternal (rust) | Publik, https://doi.org/10.7294/16624663. 432 dari 440 citra dipakai; 8 dikeluarkan karena mask tidak sejajar. |

Sekitar 20% piksel berlabel di DACL10k punya lebih dari satu kelas, jadi target disimpan sebagai 19 kanal biner (satu per kelas), bukan satu label per piksel.

Untuk S2DS, repo ini hanya menyimpan angka TP/FP/FN per citra dan daftar pasangan citra yang cocok, tanpa gambar.

## Protokol pelatihan

| Pengaturan | Nilai |
|---|---|
| Ukuran input | 512 × 512 |
| Batch, epoch | 8; maksimum 50, berhenti dini setelah 10 epoch tanpa perbaikan |
| Optimizer | AdamW, lr 1e-4, warmup 3 epoch, cosine (PyTorch) / linear (YOLO11) |
| Loss | 0.5 BCE + 0.5 Dice per kelas (PyTorch); loss bawaan Ultralytics (YOLO11) |
| Augmentasi | PyTorch: flip, rotasi 90°, kecerahan/kontras, color jitter, noise Gaussian/ISO (p = 0.2), tanpa blur. YOLO11: augmentasi bawaan Ultralytics |
| Presisi | Mixed precision (AMP) |
| Seed | 42, 123, 456 |

## Menjalankan ulang

Training dan pengujian dijalankan di Google Colab. Notebook memasang dependensinya sendiri; `requirements.txt` adalah daftar untuk lingkungan lokal.

1. `notebooks/colab_1_siapkan_data.ipynb` (CPU, sekali): cache citra 512 × 512 dan format YOLO.
2. `notebooks/colab_2_training.ipynb` (GPU): pilih `MODEL`, `SEED`, dan `MODE` (`uji` atau `penuh`). Training bisa dilanjutkan dari checkpoint bila runtime terputus, lalu evaluasi DACL10k dijalankan.
3. `notebooks/uji_ketahanan_multitingkat.ipynb` (GPU): gangguan tunggal 6 × 5 tingkat.
4. `notebooks/uji_gabungan_dan_ambang.ipynb` (GPU): gangguan gabungan dan kurva ambang.
5. `notebooks/external_test.ipynb` (GPU): uji S2DS dan korosi beserta statistiknya.
6. `notebooks/colab_3_fps.ipynb` (GPU L4): kecepatan keempat model di satu GPU.
7. `notebooks/cek_tumpang_tindih.ipynb` dan `notebooks/cek_bertetangga_dacl.ipynb`: audit tumpang tindih S2DS–DACL10k dan test–train DACL10k.
8. Lokal tanpa GPU:
   - `python eval/merge_results.py` untuk tabel gabungan;
   - `python eval/critical_damage.py` untuk laju luput kerusakan kritis;
   - `python eval/leakage_effect.py` untuk dampak kebocoran;
   - `python eval/lenient_pairwise.py` untuk IoU longgar S2DS.
9. Naskah: `python paper/make_figures.py` (gambar), `python paper/build_docx.py` (docx Inggris), `python paper/build_docx.py id` (docx Indonesia).

## Struktur repositori

| Lokasi | Isi |
|---|---|
| `datasets/` | Loader DACL10k multi-label, pembuatan split, konversi YOLO, loader S2DS dan korosi, gangguan citra |
| `models/` | Pembungkus SegFormer, DeepLabV3+, UNet-EffNet, YOLO11 (serta model yang ditunda: Swin-UNet, YOLOv8) |
| `train/` | `run.py` (training + evaluasi satu model), trainer, loss, scheduler, logger WandB |
| `eval/` | Metrik, evaluasi internal, ketahanan, uji eksternal, statistik, kerusakan kritis, kurva ambang, audit kebocoran, FPS |
| `notebooks/` | Notebook Colab di atas (notebook lain adalah eksperimen awal) |
| `outputs/` | Tabel hasil, angka per citra, ringkasan tiap run. Bobot model tidak disimpan di repo |
| `paper/` | Naskah (Markdown dan docx), skrip gambar dan docx, referensi, file impor Zotero |
| `CATATAN_PENELITIAN.md`, `RESEARCH_NOTES.md` | Catatan lengkap proyek (Indonesia, Inggris): keputusan, hasil, keterbatasan |

Eksperimen dicatat di Weights & Biases (project `bridge-benchmark-cv`).

## Catatan

- Rencana awal membandingkan enam model (termasuk Swin-UNet dan YOLOv8). Cakupan dipersempit menjadi empat model dengan tiga seed agar setiap perbandingan bisa diuji secara statistik.
- Hasil lama (label satu kelas per piksel, uji 1 epoch) tidak dipakai di naskah.
