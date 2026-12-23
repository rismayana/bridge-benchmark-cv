Pembaruan naskah ini melonjak jauh dibanding draf PDF sebelumnya dan kini sudah berstruktur serta bernada layaknya manuskrip siap kirim ke *Automation in Construction*. Pemetaan literatur (60 referensi lengkap dengan DOI), penomoran tabel yang rapi, dan kebersihan teksnya sudah sangat kuat. Catatan teknis singkat: di pratinjau dokumen pada sistem saya, keenam gambar yang disisipkan (`Fig. 1–6`) tidak terender sebagai grafik/diagram aslinya, jadi tanggapan ini fokus pada teks, tabel, metodologi, dan referensi—pastikan Anda mengecek langsung ketajaman, ukuran huruf, dan label berbahasa Inggris seluruh gambar tersebut saat ekspor ke PDF dari Word.

## Lompatan Kualitas yang Sudah Sangat Baik

Dibandingkan draf sebelumnya, sebagian besar kelemahan struktural sudah berhasil Anda tutup:

* **Tinjauan pustaka (*Section 2*) jauh lebih matang untuk pembaca *Automation in Construction*:** Penambahan Subbab 2.1 (konteks inspeksi jembatan/drone termasuk 5 artikel terbaru *Automation in Construction* 2025–2026) dan Subbab 2.5 (literatur *robustness*, *dataset shift*, varians *seed*, dan *data leakage* hingga *Nature Methods* & *Patterns*) langsung menempatkan riset Anda di percakapan ilmiah yang tepat.
* **Tabel 1 (*Position of this study*) sudah sinkron:** Kolom *Corruptions* kini akurat (`6 types, 5 levels`), narasi pembeda terhadap Rafiei et al. [12] dan Ali & Nasir [13] sudah rapi, dan nama penulis pertama Ref [12] telah dikoreksi dari sebelumnya.
* **Kelengkapan tabel, referensi, dan kebersihan naskah:** Seluruh 8 tabel sudah bernomor dan ber-*caption*, `Table 5` (IoU per kelas) sudah terisi penuh, Ref U-Net [47] dan EfficientNet [48] sudah dipisah, sitasi metode audit (SIFT, *vocabulary tree*, GeM, RANSAC, Holm, *bootstrap*) sudah masuk, dan semua catatan kerja (*draft note*, *to verify*, salah ketik `mloU`/`Cl`) sudah bersih.



## Celah & Inkonsistensi Tersisa yang Wajib Dibereskan Sebelum Submit

Masih ada beberapa ketidaksinkronan dari draf lama serta aturan teknis Elsevier yang sangat mungkin langsung dicegat editor atau *reviewer*:

| Bagian | Masalah di `manuscript_AiC.docx` | Perbaikan yang Disarankan |
| --- | --- | --- |
| **Highlights** | Tiga dari lima poin melebihi batas ketat Elsevier (**85 karakter termasuk spasi**): poin 1 (**101**), poin 3 (**109**), dan poin 5 (**92**). | Pangkas poin 1, 3, dan 5 menjadi $\le 85$ karakter sebelum unggah ke Editorial Manager. |
| **Judul vs Abstrak & RQ** | Kata **Speed** ada di Judul, Kontribusi #4, Subbab 4.5, dan Fig. 6, tetapi **sama sekali tidak muncul di *Abstract*, *Highlights*, maupun RQ1–RQ4**. | Sisipkan satu frasa ringkas di *Abstract* (mis. *all $\ge 48$ FPS on one L4 GPU*) dan masukkan aspek efisiensi ke RQ1 atau RQ4. |
| **3.1 → 4.3 (*Lenient IoU*)** | Subbab 3.1 masih menjanjikan *"we also report a lenient IoU..."* untuk S2DS, tetapi angka tersebut tidak pernah muncul di Subbab 4.3 atau Tabel 7. | Masukkan hasil *lenient IoU* di Subbab 4.3 / Tabel 7 (atau lampiran), atau hapus kalimat janjinya di 3.1. |
| **3.4 → 4.3 (Uji eksternal & ambang)** | Subbab 3.4 menjanjikan hasil ambang *default* sebagai analisis sensitivitas dan 4.3 menyinggung beda prevalensi serta *drop* `0.048`, tetapi tabel ambang *default*, angka prevalensi (~25% vs ~2%), *recall/precision* S2DS (0,88–0,91 vs 0,36–0,42), serta ambang *tuned* UNet-EffNet dan YOLO11 belum ditampilkan. | Tambahkan ringkasan angka prevalensi & *precision/recall* S2DS di teks 4.3, lengkapi daftar ambang keempat model, dan sertakan tabel ambang *default* (di teks atau *Supplementary*). |
| **4.3 (Korosi)** | Frasa *"recall rose with severity: 0.63–0.68 for Fair, 0.80–0.85 for Poor and 0.79–0.84 for Severe"* kurang presisi karena *Severe* setara/sedikit lebih rendah dari *Poor*. | Ubah menjadi: *recall* meningkat tajam dari *Fair* (0,63–0,68) ke *Poor* (0,80–0,85) dan *Severe* (0,79–0,84). |
| **Abstract, 4.2, 5.2, 5.6** | Klaim utama *"blur removed most DeepLabV3+ predictions"* masih bertumpu pada *false-alarm rate* `0.124 → 0.019` yang hanya dihitung pada **seed 42**. | Hitung rata-rata 3 *seed* untuk *false-alarm rate* / *recall* DeepLabV3+ (dan model lain) pada uji *Gaussian blur* multi-tingkat agar selaras dengan standar 3 *seed*. |
| **4.1 vs 4.4 (Beda pipeline & pembulatan)** | `Table 8` menampilkan mIoU *all 791* berbeda dari `Table 4` bukan hanya untuk UNet (`0.415` vs `0.419`) dan YOLO11 (`0.350` vs `0.352`), tetapi juga SegFormer (`0.445` vs `0.444`). Di 4.1 juga tertulis selisih `0.016` (`0.419 − 0.402 = 0.017`), dan di `Table 8` DeepLabV3+ `−0.006` (`0.402 − 0.395 = 0.007`). | Untuk paper audit evaluasi, beda `0.004` antar dua tabel dari data uji yang sama berisiko dicurigai *reviewer*. Samakan pipeline perhitungannya (atau jelaskan akar teknisnya secara spesifik), lalu tambahkan catatan kaki bahwa selisih dihitung sebelum pembulatan. |
| **2.4 vs 5.5 (Ali & Nasir [13])** | Subbab 2.4 menyebut skor Ali & Nasir (`0.410 ± 0.002`) berada di *official validation split*, tetapi Subbab 5.5 mengelompokkan `[9, 10, 13]` sebagai *"other repartitioned studies"* dan menyebut `0.410` *"close to ours"* (`0.444`, selisih 3,4 poin). | Perbaiki 5.5 menjadi *"other recent DACL10k studies"* dan jelaskan singkat bahwa jarak 3,4–5,0 poin mencerminkan perbedaan *split*, resolusi, dan formulasi *loss*. |
| **Ejaan UK vs US** | Masih bercampur antara UK (`labelled`, `artefact`, `colour`, `penalise`, `quantised`, `summarised`, `neighbours`, `data-centre`) dan US (`generalization`, `generalized-mean`). | Seragamkan satu standar (mis. US penuh, atau UK penuh dengan `generalisation`/`generalised-mean`).

 |

## Detail Reproduksibilitas & Cek Akhir Sebelum Upload

Beberapa tambahan singkat (masing-masing 1–2 kalimat) berikut akan membuat Bagian 3 (*Methods*) dan daftar pustaka jauh lebih kebal terhadap pertanyaan *reviewer* teknis:

* **Lengkapi parameter reproduksibilitas di Bagian 3:** Jelaskan apakah mIoU dihitung *dataset-level* (akumulasi TP/FP/FN di 791 citra per kelas) atau *image-level*; apakah *split* 80:10:10 acak murni atau berstrata; daftar lengkap 5 nilai pasti untuk *motion blur*, *Gaussian noise*, *low light*, dan *haze* (seperti yang sudah Anda lakukan untuk *Gaussian blur* dan JPEG); rentang/langkah *grid* penyetelan ambang validasi; apakah *p-value* *bootstrap* dua sisi; penggunaan GPU T4/L4 serta `warmup_bias_lr = 0` untuk YOLO11; serta rincian *warm-up*, `torch.cuda.synchronize()`, dan cakupan *preprocessing* pada pengukuran FPS (3.6).
* **Tambahkan satu catatan batas perangkat keras di 4.5 / 5.6:** Tegaskan bahwa NVIDIA L4 adalah GPU *data-centre* (skenario pemrosesan *ground-station*/*cloud*), sehingga inferensi *onboard* di drone (mis. kelas Jetson) akan lebih lambat meski urutan relatifnya tetap relevan.
* **Perbarui 4 detail referensi & isi *placeholder*:**
* Ref **[7]** (`synth-dacl`) sudah terbit di *DAGM GCPR 2025* (*Springer LNCS 16125*, hlm. 387–402), dan Ref **[11]** (Bouthillier et al.) terbit di *MLSys 2021*—sebaiknya mutakhirkan keduanya dari versi arXiv, serta cek ulang klaim *"about 2 points more mIoU on a perturbed test set"* pada Ref [7].
* Verifikasi teks penuh Ref **[12]** (Rafiei et al.) agar sel `"Not stated"` di Tabel 1 bisa dipastikan, dan cek ulang pembaruan Zenodo / status terbit paper Ref **[13]** (Ali & Nasir) tepat sebelum *submit*.
* Cek presisi angka sensitivitas di 5.4 (`37/40` dan `39/40` adalah `92.5–97.5%`, lebih presisi daripada `93–98%`).
* Lengkapi seluruh *placeholder* (`Author`, `Affiliation`, `CRediT`, `Acknowledgements`, `Funding`, dan tautan repositori pada `Data availability`).
