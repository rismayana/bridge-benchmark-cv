Revisi kedua ini merupakan lompatan terbesar sepanjang perkembangan naskah Anda: naskah ini **tidak lagi terbaca seperti sekadar paper benchmark**, melainkan sudah naik kelas menjadi studi metodologis dan protokol pengambilan keputusan teknis yang sangat cocok dengan selera *Automation in Construction*. Hampir seluruh celah metodologis dari versi sebelumnya sudah terjawab tuntas, sehingga yang tersisa sekarang tinggal **pembersihan inkonsistensi minor dan kepatuhan teknis Elsevier** sebelum *submit*.

## Peningkatan Kunci yang Mengangkat Peluang Lolos Q1

Empat tambahan baru pada `manuscript_AiC_rev2.docx` memberi kontribusi teknik sipil yang sebelumnya belum ada di draf pertama:

* **Gangguan majemuk (*compound corruptions*) dan temuan 34/36 kasus:** Membuktikan bahwa kombinasi gangguan nyata (seperti *motion blur + JPEG* atau *low light + noise*) lebih merusak dibanding komponen terburuknya pada 34 dari 36 kasus—bahkan menekan seluruh model di bawah 0,057 mIoU pada kombinasi tiga gangguan tingkat 3—jauh lebih meyakinkan bagi *reviewer* inspeksi lapangan daripada uji gangguan tunggal.
* **Metrik *missed critical damage* sebagai pembeda operasional:** Temuan bahwa pada *motion blur + JPEG* tingkat 2, UNet-EffNet dan SegFormer **setara dalam mIoU** (0,287 vs 0,283), tetapi UNet-EffNet **melewatkan kerusakan kritis lebih sedikit secara signifikan dan konsisten di ketiga *seed*** (0,626 vs 0,679; melebar menjadi 0,785 vs 0,891 di tingkat 3), adalah argumen paling kuat di seluruh paper ini tentang mengapa mIoU saja tidak cukup untuk keselamatan struktur.
* **Kurva sensitivitas ambang (*Fig. 7*) dan pembuktian *lenient IoU*:** Kurva *grid* 0,05–0,90 langsung menjelaskan secara visual *mengapa* ambang validasi DACL10k gagal berpindah (datar di DACL10k/korosi, tetapi menanjak hingga 0,90 di S2DS), sekaligus mengonfirmasi bahwa hasil seri tiga model di S2DS tidak bergantung pada ambang batas maupun aturan pelabelan tunggal (*lenient IoU* menjaga urutan yang sama).
* **Sintesis praktis (Tabel 10–12) dan penutupan celah revisi sebelumnya:** Profil model (Tabel 10), pemetaan skenario lapangan beserta kesimpulan jujur *"improve capture, not model choice"* pada baris terakhir Tabel 11, serta **protokol penerimaan pra-penerapan 6 langkah (Tabel 12)** mengubah temuan empiris menjadi panduan yang dapat langsung dipakai pemilik aset. Selain itu, *false-alarm rate* DeepLabV3+ saat *blur* kini sudah berbasis rata-rata 3 *seed* (`0,116 → 0,024 → 0,007`), RQ sudah mencakup kecepatan dan ambang, detail reproduksibilitas Bagian 3 sudah rapi, dan Ref [7] sudah diperbarui ke *DAGM GCPR 2025 / Springer LNCS 2026*.



## Audit Akhir: Inkonsistensi Minor yang Masih Perlu Dirapikan

Sembilan hal berikut tergolong cepat dibereskan (sekitar 1–2 jam penyuntingan tanpa *training* ulang), tetapi krusial agar naskah tidak tertahan di pemeriksaan teknis editor atau memancing pertanyaan tajam dari *reviewer*:

| Bagian | Temuan di `manuscript_AiC_rev2.docx` | Perbaikan Singkat |
| --- | --- | --- |
| **Highlights** | **4 dari 5 poin masih melebihi batas keras Elsevier (85 karakter termasuk spasi)**: poin 1 (100), poin 3 (97), poin 4 (92), dan poin 5 (98); hanya poin 2 (81) yang aman. | Pangkas keempat poin tersebut menjadi $\le 85$ karakter (lihat usulan siap pakai di bawah). |
| **Abstract vs Judul** | Kata **Speed** ada di Judul, RQ1, Kontribusi #4, Subbab 4.5, Fig. 8, Tabel 10, dan Tabel 12, tetapi masih **absen di *Abstract***. | Sisipkan satu klausa singkat di *Abstract* (mis. *"All models exceeded 48 FPS on one GPU."*). |
| **3.1 vs 5.4, 5.7 #7, 6** | Subbab 3.1 menyebut *split* dibuat dengan ***iterative multi-label stratification***, tetapi 5.4, 5.7 #7, dan 6 masih menyebutnya ***random split***. | Seragamkan istilah di 5.4, 5.7 #7, dan 6 menjadi *"image-level (non-scene-grouped) split"* atau *"stratified image-level split"*. |
| **2.4 vs 5.5** | Subbab 2.4 masih memuat kalimat lama bahwa skor Ali & Nasir (`0.410 ± 0.002`) ***"is close to ours"***, padahal 5.5 sudah direvisi untuk menjelaskan bahwa jarak 3–5 poin tidak bisa dibandingkan langsung karena beda *split*, resolusi, dan *loss*. | Ganti kalimat di 2.4 menjadi netral: *"Their SegFormer-B2 baseline reached 0.410 ± 0.002 on the official validation split."* |
| **4.4 (Tabel 9)** | Penjelasan selisih `Table 9` vs `Table 4` (*"a separate inference pass in which YOLO11 instances are merged by per-pixel maximum confidence"*) hanya menjelaskan pergeseran YOLO11 (`0.350` vs `0.352`), tetapi **belum menjelaskan mengapa UNet-EffNet bergeser `0.004`** (`0.415` vs `0.419`) dan SegFormer `0.001` (`0.445` vs `0.444`). | Tambahkan alasan teknis singkat penyebab perbedaan pada model PyTorch antar dua *pipeline* inferensi tersebut (mis. perbedaan presisi/AMP, *interpolation*, atau cara baca gambar), atau samakan sumber evaluasinya. |
| **4.3 (*Lenient IoU* & ambang)** | Selisih *lenient IoU* antara UNet-EffNet (`0.452`) dan SegFormer (`0.424`) adalah `0.028`—jauh lebih lebar dari selisih IoU standar (`0.010`)—tetapi tidak dijelaskan apakah selisih ini juga masih **seri secara statistik** di bawah aturan klaim. Selain itu, daftar ambang *tuned* antar *seed* baru mencantumkan SegFormer dan DeepLabV3+, belum UNet-EffNet (`0.40, 0.40, 0.25`) dan YOLO11 (`0.15, 0.15, 0.25`). | Nyatakan secara eksplisit hasil uji statistik untuk *lenient IoU* dan lengkapi daftar ambang UNet-EffNet & YOLO11 (plus pertimbangkan menaruh tabel lengkap ambang *default* di *Supplementary Material*). |
| **4.4 (ketahanan *seed* 42)** | Angka blur UNet-EffNet (`0.356`, `0.305`, `0.323`) disebut tanpa menegaskan bahwa itu berasal dari **uji *blur* satu tingkat (*kernel* 7–11)**, sehingga berisiko membingungkan pembaca yang merujuk ke Tabel 6 (`0.50`). | Tambahkan frasa *"in the single-severity blur test"* pada kalimat tersebut. |
| **Tabel 10 & 12** | Di Tabel 10, baris *"Ranked first under"* untuk YOLO11 menulis *"tied under low light"*—padahal yang seri adalah **retensinya** (`0.96`), bukan mIoU absolutnya. Di bawah Tabel 12 tertulis *"All steps except the last two can be run with the released code"*, padahal skrip audit kebocoran (Step 5) termasuk dalam kode yang dirilis. | Perjelas di Tabel 10 menjadi *"tied in retention under low light"*, dan di bawah Tabel 12 perjelas bahwa Step 5 dapat dijalankan dengan kode audit yang dirilis (kecuali pengelompokan per jembatan yang butuh metadata, dan Step 6 yang bergantung pada perangkat keras target). |
| **Ejaan, Referensi & *Placeholder*** | Tersisa satu ejaan British (`penalise` di 3.1, padahal seluruh naskah sudah US English); Ref [11] (Bouthillier et al.) masih mencantumkan `arXiv` padahal sudah terbit di *MLSys 2021*; dan *placeholder* penulis, afiliasi, CRediT, Acknowledgements, serta tautan repositori belum diisi.

 | Ubah `penalise` → `penalize`, mutakhirkan Ref [11] bila ingin rapi penuh, verifikasi teks penuh Ref [12] (*Not stated* di Tabel 1) dan status terbit Ref [13] tepat sebelum *submit*, serta cek langsung ketajaman dan label bahasa Inggris seluruh 8 gambar pada PDF hasil ekspor Word. |

## Usulan *Highlights* Siap Pakai ($\le 85$ Karakter per Poin)

Kelima poin berikut mempertahankan pesan inti draf Anda dan sudah dihitung tepat di bawah batas 85 karakter termasuk spasi:

* `Four models (three seeds) audited on DACL10k and two independent external datasets` *(82 karakter)*
* `The DACL10k ranking held on corrosion images but became a statistical tie on S2DS` *(81 karakter)*
* `Under motion blur plus JPEG, UNet-EffNet matched SegFormer mIoU with fewer misses` *(81 karakter)*
* `Compound corruptions hurt more than single ones; tuned thresholds did not transfer` *(82 karakter)*
* `A six-step acceptance protocol turns benchmark audits into inspection model choices` *(83 karakter)*

Secara keseluruhan, dari sisi kedalaman eksperimen, kejujuran statistik, dan nilai praktis untuk teknik sipil, naskah ini sudah sangat layak dikirim ke *Automation in Construction* begitu daftar audit minor di atas dibereskan. Apakah Anda juga ingin saya bantu menyusun **draf *Cover Letter* untuk Editor *Automation in Construction*** yang menonjolkan protokol pra-penerapan dan temuan *missed critical damage* ini?