## **Penilaian awal**

Secara substansi, draft ini **sudah memiliki fondasi yang cukup serius untuk diarahkan ke *Automation in Construction* (AiC)**. Naskahnya tidak sekadar membandingkan empat model segmentasi, tetapi mencoba menjawab persoalan yang lebih relevan bagi inspeksi infrastruktur: apakah model yang unggul pada benchmark tetap dapat diandalkan ketika kualitas citra berubah, sumber data berbeda, threshold bergeser, dan terdapat potensi kebocoran data.

Menurut saya, positioning tersebut tepat untuk AiC. Namun, saya belum akan menyebut naskah ini siap dikirim ke jurnal Q1. Ada beberapa persoalan metodologis dan konseptual yang perlu dibereskan. Risiko terbesarnya bukan pada kurangnya jumlah eksperimen, melainkan pada **kekuatan validitas klaim dan kedalaman kontribusi terhadap otomasi inspeksi infrastruktur**.

Judul saat ini, *“Does the Benchmark Ranking Transfer? A Multi-Seed Audit of Robustness, Cross-Dataset Generalization, Speed and Leakage for Bridge Damage Segmentation on DACL10k”*, sudah mengomunikasikan isi penelitian dengan baik. Akan tetapi, untuk AiC, naskah perlu lebih kuat menunjukkan mengapa temuan tersebut penting bagi sistem inspeksi otomatis, bukan hanya bagi komunitas benchmarking computer vision.

## **1. Kesesuaian dengan *Automation in Construction***

[建筑自动化TOP刊，影响因子持续攀高](https://images.openai.com/static-rsc-4/Hxy3DX4X-mi1jwul6MqrgqtCcR0QNHZWXOXAd4qrbzheWo4Tth3hqUY6bLEd0s2duR5Co3k98tIUHL-jFoaOuDP2-84LR8OicX_nLVrxNLpuUxl4OeDTxFHMJLhCkLmC7pQGANsuSTVenF99TUC-7pv5O2c2-J-WYhOxe1-tYqE?purpose=inline)

**Automation in Construction**

Q1

Elsevier · ISSN 0926-5805 · SJR 2025 Q1

[Journal aims and scope](https://www.sciencedirect.com/science/journal/09265805/?utm_source=chatgpt.com) · [SCImago ranking](https://www.scimagojr.com/journalsearch.php?q=24931\&tip=sid\&utm_source=chatgpt.com)

AiC mencakup penggunaan teknologi informasi dalam engineering, konstruksi, inspeksi otomatis, serta pemeliharaan fasilitas dan infrastruktur. Jadi, topik segmentasi kerusakan jembatan jelas berada dalam cakupan jurnal tersebut.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.sciencedirect.com\&sz=32)

ScienceDirect.com by Elsevier+1



Namun, ada perbedaan antara *scope fit* dan *contribution fit*. Naskah ini sudah sesuai dengan scope, tetapi kontribusinya masih perlu diperkuat agar memenuhi ekspektasi jurnal seperti AiC.

Saya melihat perbedaan itu dari artikel-artikel AiC yang terbit pada 2025–2026. Sebagai contoh, penelitian tentang *domain-generalizable point cloud segmentation* tidak berhenti pada evaluasi akurasi, tetapi mengusulkan mekanisme adaptasi domain dan menguji beberapa dataset nyata. Penelitian lain menghubungkan inspeksi visual jembatan dengan interpretasi semantik, atau mengintegrasikan segmentasi kerusakan dengan sistem inspeksi yang dapat ditelusuri.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.sciencedirect.com\&sz=32)

ScienceDirect+3



Artinya, reviewer AiC kemungkinan akan bertanya:

**Apa yang berubah dalam kemampuan otomasi inspeksi jembatan setelah penelitian ini dilakukan?**

Naskah saat ini menjawab bahwa pemilihan model berdasarkan mIoU saja tidak cukup. Itu merupakan temuan yang berguna. Tetapi perlu dibangun lebih kuat menjadi kerangka evaluasi yang dapat membantu pengelola infrastruktur memilih model berdasarkan risiko kegagalan operasional.

## **2. Kekuatan utama manuskrip**

Ada empat hal yang menurut saya paling bernilai.

**Pertama, penelitian ini memiliki pertanyaan ilmiah yang jelas.** Empat RQ mencakup akurasi, robustness, generalisasi lintas dataset, dan reliabilitas klaim. Keempatnya saling berhubungan, bukan sekadar kumpulan eksperimen tambahan.

**Kedua, pengujian multi-seed memberikan nilai tambah.** Empat model dilatih dengan tiga seed, sehingga total ada 12 konfigurasi pelatihan. Temuan bahwa beberapa kesimpulan berubah ketika seed ditambah merupakan bukti yang relevan terhadap persoalan reproducibility. Misalnya, UNet-EffNet yang tampak paling robust terhadap blur pada satu seed tidak mempertahankan posisi tersebut pada seed lainnya. Ini lebih menarik secara ilmiah daripada sekadar menyatakan SegFormer memiliki mIoU tertinggi.&#x20;

manuscript_AiC.docx



**Ketiga, pengujian eksternal merupakan kontribusi penting.** Naskah menggunakan S2DS sebanyak 743 gambar dan dataset corrosion condition-state sebanyak 432 gambar. Hasilnya menunjukkan bahwa ranking model tidak selalu berpindah ke domain lain. Pada S2DS, SegFormer, DeepLabV3+, dan UNet-EffNet tidak berbeda secara statistik, sedangkan pada dataset corrosion SegFormer unggul. Ini memperlihatkan bahwa kinerja benchmark belum tentu menjadi indikator yang cukup untuk pemilihan model.&#x20;

manuscript_AiC.docx



**Keempat, leakage audit merupakan aspek yang cukup tidak biasa dan menarik.** Pendekatan SIFT, vocabulary tree, geometric verification, RANSAC, dan positive controls lebih kuat daripada hanya menggunakan perceptual hash. Hasilnya menemukan 47 dari 791 gambar test memiliki tetangga training dari scene yang sama. Dampak terhadap skor agregat memang relatif kecil, sekitar 0,006–0,007 mIoU, tetapi penelitian berhasil menunjukkan bahwa overlap tersebut memang ada.&#x20;

manuscript_AiC.docx

manuscript_AiC.docx



Empat aspek ini membuat manuskrip memiliki substansi. Saya tidak menyarankan menambah banyak arsitektur hanya untuk memperbanyak eksperimen.

## **3. Persoalan kritis yang perlu diperbaiki**

Berikut penilaian saya dengan perspektif reviewer AiC.

### **A. Validitas pembagian dataset: ini prioritas tertinggi**

Saat ini DACL10k dibagi secara acak pada tingkat gambar menjadi 6.328 training, 791 validation, dan 791 test. Leakage audit kemudian menemukan 47 gambar test yang mempunyai tetangga training dari scene yang sama.

Masalahnya, audit tersebut hanya menjawab apakah ada kemiripan scene yang terdeteksi. Ia belum menjawab apakah gambar dari **jembatan yang sama** tersebar di training dan test.

Dua gambar bisa berasal dari jembatan yang sama tetapi berbeda sudut pengambilan, jarak, atau elemen struktur sehingga tidak lolos sebagai pasangan geometris yang cocok. Meski demikian, karakteristik visual jembatan dan kondisi kerusakannya tetap dapat memberikan informasi yang saling berkorelasi.

Ini penting karena tujuan akhirnya adalah generalisasi ke inspeksi jembatan yang belum pernah dilihat model.

Saya menyarankan melakukan satu eksperimen tambahan:

- Jika metadata memungkinkan, lakukan *bridge-wise group split*.
- Jika tidak memungkinkan, lakukan *scene-wise group split* dengan prosedur pengelompokan yang dapat direproduksi.
- Latih ulang setidaknya model-model utama pada split tersebut.
- Bandingkan ranking dan performanya dengan random split saat ini.

Ada penelitian DACL10k yang terbit pada November 2026, menggunakan pembagian group-disjoint dan lima seed. Ini membuat isu pemisahan data semakin penting untuk dibahas.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

Nature



Menurut saya, ini bukan eksperimen opsional jika targetnya AiC. Hasil leakage audit yang sekarang menarik, tetapi belum cukup untuk menghilangkan keraguan tentang generalisasi lintas jembatan.

### **B. Statistik: bootstrap belum sepenuhnya menangkap variasi eksperimen**

Metode statistik menggunakan paired image-level bootstrap dengan 10.000 resampling, Holm correction, serta syarat arah perbedaan harus konsisten pada ketiga seed. Ini sudah lebih baik daripada hanya melaporkan satu hasil training.

Namun, ada satu batasan: bootstrap pada gambar terutama menangkap ketidakpastian akibat pemilihan sampel gambar. Ia belum otomatis menangkap variasi akibat proses training dan variasi antar-jembatan.

Karena itu, saya menyarankan penulis memisahkan dua sumber ketidakpastian:

1. Variasi antar-seed, yang saat ini ditunjukkan dengan mean ± SD.
2. Variasi antar-sampel inspeksi, yang saat ini ditunjukkan dengan bootstrap CI.

Idealnya, unit bootstrap juga memperhitungkan kelompok scene atau jembatan, bukan hanya gambar individual. Ini penting karena gambar dalam satu scene tidak selalu independen.

Dengan hanya tiga seed, jangan terlalu jauh mengklaim bahwa estimasi variasi training sudah stabil. Gunakan istilah yang lebih hati-hati: hasil konsisten pada tiga seed yang diuji.

### **C. Robustness: perlu membedakan simulasi citra dengan kondisi operasional**

Enam jenis gangguan dengan lima tingkat severity merupakan bagian yang bagus. Hasil JPEG compression, misalnya, memperlihatkan penurunan YOLO11 dari 0,277 pada quality 50 menjadi 0,008 pada quality 7. DeepLabV3+ juga kehilangan banyak prediksi ketika citra mengalami Gaussian blur.&#x20;

manuscript_AiC.docx



Namun, seluruh gangguan dibuat secara sintetis dan diaplikasikan satu per satu setelah resizing. Dalam inspeksi nyata, gangguan sering terjadi bersamaan: motion blur, kompresi video, perubahan pencahayaan, haze, dan occlusion.

Saya menyarankan satu eksperimen *compound corruption*, misalnya:

- Motion blur + JPEG compression.
- Low light + Gaussian noise.
- Motion blur + low light + JPEG compression.

Tidak perlu membuat seluruh kombinasi. Pilih dua atau tiga kombinasi yang relevan dengan akuisisi citra inspeksi jembatan.

Lebih penting lagi, jika tersedia rekaman inspeksi drone atau video lapangan, lakukan validasi kecil. Bahkan jika jumlahnya terbatas, evaluasi tersebut dapat membantu menghubungkan hasil simulasi dengan situasi aktual.

**Catatan:** jangan menyebut nilai JPEG quality tertentu sebagai bukti bahwa model pasti gagal pada drone video. Hasil tersebut menunjukkan sensitivitas terhadap kompresi JPEG sintetis, bukan validasi langsung terhadap pipeline video drone.

### **D. Kontribusi ke otomasi inspeksi masih terlalu implisit**

Ini menurut saya kelemahan konseptual terbesar untuk AiC.

Naskah sudah membahas implikasi praktis, tetapi pembaca masih harus menyimpulkan sendiri bagaimana hasil penelitian diterjemahkan menjadi keputusan sistem inspeksi.

Saya menyarankan menambahkan sebuah kerangka evaluasi yang dapat diberi nama, misalnya:

**Multi-Dimensional Reliability Assessment for Automated Bridge Inspection**

Kerangka ini bukan arsitektur deep learning baru. Ia merupakan kontribusi metodologis yang mengorganisasikan hasil penelitian menjadi empat dimensi:

## **Reliability assessment framework**

**1. Accuracy**

Apakah model mengenali kerusakan dengan tepat?

mIoU, F1, Recall

**2. Robustness**

Apakah performa bertahan ketika citra memburuk?

Corruption retention

**3. Generalization**

Apakah model bekerja pada sumber data baru?

External-domain IoU

**4. Reproducibility**

Apakah kesimpulan bertahan pada eksperimen berbeda?

Seed variance, leakage audit

**Deployment decision**

Pemilihan model berdasarkan karakteristik akuisisi, risiko kesalahan deteksi, domain inspeksi, dan kebutuhan kecepatan.

Kerangka ini perlu dijelaskan sebagai kontribusi evaluasi, bukan diklaim sebagai metode baru jika belum ada formulasi atau validasi tambahan.

Saya juga menyarankan agar bagian diskusi menjelaskan konsekuensi kesalahan model. Dalam inspeksi jembatan, false negative terhadap kerusakan dapat lebih berisiko daripada false positive karena berpotensi membuat kerusakan terlewat dari proses pemeriksaan. Dengan demikian, mIoU saja tidak cukup untuk menilai kelayakan model.

### **E. Pengukuran kecepatan perlu diberi konteks yang lebih tepat**

Pengujian dilakukan pada NVIDIA L4, batch size 1, resolusi 512 × 512, float32, dari input tensor hingga class masks. DeepLabV3+ memperoleh 127 FPS, YOLO11 64 FPS, UNet-EffNet 50 FPS, dan SegFormer 48 FPS.&#x20;

manuscript_AiC.docx

manuscript_AiC.docx



Angka tersebut valid sebagai pengukuran inference pada konfigurasi yang dilaporkan, tetapi belum tentu mewakili throughput sistem inspeksi sesungguhnya.

Perlu dijelaskan apakah pengukuran memasukkan preprocessing, pemindahan data CPU-GPU, decoding citra, resizing, dan seluruh postprocessing. Saat ini pengujian dimulai dari input tensor. Karena itu, klaim bahwa semua model mampu mencapai real-time inspection perlu dibatasi.

## **4. Catatan khusus terhadap struktur dan isi naskah**

Ada beberapa hal yang harus diperbaiki sebelum submission.

| Bagian       | Masalah                                                                 | Tindakan                                          |
| ------------ | ----------------------------------------------------------------------- | ------------------------------------------------- |
| Abstract     | Kontribusi metodologis belum cukup menonjol                             | Tegaskan implikasi bagi pemilihan model inspeksi  |
| Introduction | Research gap masih dominan DACL10k                                      | Perkuat gap pada reliability automated inspection |
| Related work | Perlu pembaruan terhadap riset DACL10k terbaru                          | Bahas studi 2026 dan bedakan kontribusinya        |
| Methods      | Random split dan bootstrap masih menyisakan pertanyaan                  | Tambahkan group-wise analysis                     |
| Results      | Banyak hasil numerik, tetapi implikasi operasional belum cukup terlihat | Tambahkan failure analysis                        |
| Discussion   | Belum cukup menghubungkan hasil ke keputusan inspeksi                   | Tambahkan framework dan risk-based interpretation |
| Conclusion   | Terlalu dekat dengan ringkasan hasil                                    | Nyatakan kontribusi terhadap otomasi inspeksi     |

Ada juga beberapa detail teknis yang perlu diperiksa:

**Pertama**, tabel akurasi pada halaman 13 dan tabel leakage pada halaman 19 memiliki angka yang sedikit berbeda. Naskah sudah memberi penjelasan bahwa pipeline pengujian berbeda, tetapi sebaiknya perbedaan tersebut diperjelas agar pembaca tidak menganggapnya sebagai inkonsistensi data.

**Kedua**, penggunaan istilah *zero-shot* pada pengujian eksternal perlu dijelaskan. Model tidak dilatih ulang, tetapi threshold dituning menggunakan validation DACL10k. Lebih presisi jika disebut *no-retraining cross-dataset evaluation with source-calibrated thresholds*.

**Ketiga**, perbandingan arsitektur tidak sepenuhnya terkontrol karena sumber pretrained weights, loss, dan augmentasi berbeda. Penulis sudah mengakui hal ini pada limitations. Saya menyarankan konsisten menggunakan istilah *model configurations* atau *off-the-shelf model pipelines*, bukan menyimpulkan bahwa satu keluarga arsitektur secara intrinsik lebih unggul.

**Keempat**, hasil S2DS perlu dibahas lebih hati-hati. Dataset ini menggunakan satu label per pixel, sedangkan DACL10k mengizinkan overlap. Penulis sudah mencoba lenient IoU, tetapi perlu menjelaskan bagaimana evaluasi tersebut dihitung, terutama bagaimana prediksi multi-label diperlakukan ketika ground truth hanya satu label.

**Kelima**, pengujian threshold menunjukkan nilai optimum berubah antar-seed dan threshold hasil tuning dapat menurunkan performa di S2DS. Ini menarik, tetapi sebaiknya dilengkapi analisis sensitivitas threshold, bukan hanya membandingkan threshold default dengan threshold optimum.&#x20;

manuscript_AiC.docx

manuscript_AiC.docx



## **5. Perbandingan dengan ekspektasi literatur AiC terbaru**

Saya melihat satu hal yang cukup penting: penelitian DACL10k sudah bergerak menuju evaluasi yang lebih komprehensif.

Artikel *Multi-label bridge damage segmentation with topology supervision and conformal calibration* yang terbit pada November 2026, misalnya, menggunakan lima seed, 17 perturbasi, group-disjoint split, dan pengukuran uncertainty. Artikel tersebut juga membahas evaluasi geometri dan kalibrasi prediksi.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nature.com\&sz=32)

Nature+1



Ini membuat novelty manuskrip perlu diformulasikan secara lebih spesifik. Jangan menyatakan bahwa penelitian ini merupakan studi pertama yang mengevaluasi robustness, multi-seed, atau leakage pada DACL10k. Klaim yang lebih defensible adalah kontribusi pada **integrated audit of benchmark ranking transfer across independently labelled external datasets, image degradation, threshold transfer, and scene-level overlap**.

Itu lebih tepat dan lebih sulit diserang reviewer.

## **6. Rekomendasi revisi sebelum submission**

Saya akan membagi revisi menjadi tiga tingkat prioritas.

**Prioritas 1 — Wajib**

Critical

Lakukan group-wise split jika metadata mendukung, perjelas statistik bootstrap, dan perkuat validitas cross-dataset evaluation. Ini menyentuh fondasi kesimpulan penelitian.

**Prioritas 2 — Sangat disarankan**

High

Tambahkan compound corruption, failure analysis, serta kerangka reliability assessment yang menghubungkan metrik dengan risiko inspeksi.

**Prioritas 3 — Penyempurnaan**

Editorial

Perbaiki positioning, diskusi, visualisasi, konsistensi angka, referensi, dan kelengkapan metadata manuskrip.

Saya tidak menyarankan menambah banyak model baru. Penelitian ini tidak perlu berubah menjadi kompetisi arsitektur. Kekuatan utamanya justru pada audit reliabilitas dan generalisasi.

## **7. Penilaian akhir sebagai calon reviewer AiC**

Berikut penilaian subjektif saya terhadap draft saat ini, bukan skor resmi atau prediksi keputusan editor.

| Aspek                        | Penilaian |
| ---------------------------- | --------- |
| Relevansi dengan AiC         | 8,5/10    |
| Kejelasan research questions | 8/10      |
| Novelty                      | 7/10      |
| Kekuatan eksperimen          | 7,5/10    |
| Validitas metodologi         | 6,5/10    |
| Kedalaman diskusi            | 6,5/10    |
| Kualitas penyajian           | 7,5/10    |

**Verdict saya: Major Revision sebelum submission.**

Naskah ini sudah layak dikembangkan untuk target AiC, tetapi saya belum merekomendasikan langsung mengirimkannya dalam kondisi sekarang. Potensi terbesarnya adalah mengubah penelitian yang saat ini terbaca sebagai *comparative segmentation benchmark* menjadi penelitian tentang **reliability evaluation for automated bridge inspection**.

Saya juga ingin menekankan satu hal: hasil penelitian ini justru tidak perlu dipaksakan menghasilkan satu model pemenang. SegFormer unggul pada akurasi benchmark, UNet-EffNet lebih tahan pada JPEG, DeepLabV3+ unggul pada kecepatan, sementara YOLO11 menunjukkan kelemahan pada beberapa kondisi. Profil seperti ini lebih bermanfaat bagi pengambil keputusan inspeksi daripada sekadar ranking mIoU.

## **8. Satu keputusan strategis yang perlu ditentukan**

Menurut saya, sebelum merevisi manuskrip lebih jauh, kita perlu menentukan arah kontribusi akhirnya.

**Arah utama manuskrip**

**A. Reliability evaluation for automated bridge inspection**

Mempertahankan sebagian besar eksperimen sekarang, tetapi memperkuat framework evaluasi, validitas generalisasi, dan risiko kegagalan inspeksi.

**B. Operational validation of AI-based bridge inspection**

Mengembangkan penelitian lebih jauh dengan video inspeksi nyata, compound corruption, analisis kegagalan, dan kaitan hasil segmentasi dengan proses pemeriksaan jembatan.

Gunakan arah ini untuk revisi

Rekomendasi pribadi saya adalah **A sebagai strategi utama untuk manuskrip ini**, dengan satu validasi operasional tambahan jika datanya tersedia. Dengan begitu, ruang lingkup tetap terkendali, tetapi kontribusinya lebih kuat untuk AiC.