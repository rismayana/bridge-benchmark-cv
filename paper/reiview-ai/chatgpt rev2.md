Saya sudah membaca manuscript_AiC_rev2.docx, termasuk metode, hasil, diskusi, tabel, dan bagian keterbatasannya. Dibandingkan Rev 1, perubahan pada Rev 2 cukup signifikan. Saya melihat penulis tidak hanya menambahkan eksperimen, tetapi mulai membangun argumen yang lebih kuat tentang bagaimana hasil benchmark seharusnya digunakan dalam pemilihan model untuk inspeksi jembatan.

Penilaian saya: Rev 2 jauh lebih kuat dan lebih dekat dengan karakter artikel Automation in Construction. Namun, saya masih merekomendasikan satu putaran revisi substantif sebelum submission. Ada satu persoalan metodologis yang belum benar-benar diselesaikan, yaitu pembagian dataset yang belum group-disjoint berdasarkan scene atau jembatan. Persoalan ini cukup penting karena penelitian mengklaim menguji generalisasi dan reliabilitas model.
1. Perubahan Rev 1 ke Rev 2: arahnya tepat
Perubahan paling penting yang saya temukan:
Aspek	Rev 1	Rev 2	Penilaian
Robustness	Enam gangguan individual	Enam gangguan + tiga compound corruption	Peningkatan besar
Evaluasi kerusakan kritis	Belum menjadi metrik utama	Critical-damage miss rate	Peningkatan besar
Implikasi praktis	Profil model	Skenario inspeksi dan acceptance protocol	Peningkatan besar
External testing	Dua dataset eksternal	Diperjelas dengan threshold transfer	Lebih kuat
Leakage	Audit overlap	Audit dengan positive controls dan pengukuran dampak skor	Lebih kuat
Group-disjoint split	Belum ada	Masih belum ada	Belum selesai
Perubahan tersebut terlihat jelas pada RQ2, kontribusi penelitian, dan bagian 5.6 mengenai practical implications for bridge inspection. 
manuscript_AiC_rev2.docx
manuscript_AiC_rev2.docx

Hal yang paling saya apresiasi adalah penambahan critical-damage miss rate. Ini menggeser penelitian dari sekadar membandingkan kualitas segmentasi menjadi menguji konsekuensi kesalahan model dalam konteks inspeksi.
2. Temuan baru yang paling bernilai
A. Compound corruption: peningkatan substansi eksperimen
Rev 2 menguji tiga kombinasi gangguan:
- Motion blur + JPEG.
- Low light + Gaussian noise.
- Motion blur + low light + JPEG.
Hasilnya, kombinasi gangguan lebih buruk daripada komponen terburuknya pada 34 dari 36 kondisi model–severity yang diuji. Bahkan, pada kombinasi tiga gangguan severity 3, tidak ada model yang mempertahankan mIoU lebih dari 0,057. 
manuscript_AiC_rev2.docx
manuscript_AiC_rev2.docx

Temuan penting
Menurut saya, ini salah satu hasil paling kuat dalam manuskrip. Sebab, inspeksi jembatan menggunakan kamera bergerak tidak selalu menghadapi satu gangguan secara terpisah. Citra dapat sekaligus mengalami blur, pencahayaan rendah, dan kompresi.

Temuan ini menghasilkan implikasi yang lebih penting daripada sekadar ranking model: peningkatan kualitas sistem akuisisi citra dapat lebih menentukan daripada mengganti arsitektur model.

Saya menyarankan menjadikan temuan ini salah satu pesan utama dalam abstract dan conclusion.
B. Critical-damage miss rate: kontribusi yang memperkuat relevansi AiC
Metrik ini menghitung seberapa sering pasangan gambar-kelas kerusakan kritis tidak mendapat satu pun piksel prediksi yang overlap dengan ground truth. Empat kelas yang diuji adalah crack, alligator crack, exposed rebars, dan spalling.

Pada citra bersih, hasilnya:
Persentase pasangan gambar-kelas kerusakan kritis yang terlewat; lebih rendah lebih baik.

0%15%30%45%60%SegFormerUNet-EffNetDeepLabV3+YOLO11













SegFormer paling rendah dalam kondisi bersih. Namun, hasil menarik muncul pada motion blur + JPEG severity 2: SegFormer dan UNet-EffNet memiliki mIoU yang hampir sama, tetapi UNet-EffNet melewatkan lebih sedikit kerusakan kritis (0,626 dibanding 0,679). 
manuscript_AiC_rev2.docx

Ini sangat bagus untuk argumentasi ilmiah. Dua model dengan kualitas segmentasi agregat hampir sama belum tentu mempunyai risiko inspeksi yang sama.

Tetapi ada satu catatan metodologis penting: definisi missed saat ini sangat longgar. Satu piksel overlap saja sudah dianggap berhasil menemukan kerusakan. Itu berarti model yang hanya memprediksi satu piksel dari area retak yang luas tetap dihitung sebagai berhasil.

Penulis sendiri sudah menyebutnya sebagai lower bound. Saya menyarankan tetap mempertahankan metrik ini, tetapi jangan menyebutnya sebagai ukuran lengkap risiko kerusakan terlewat. Beri nama yang lebih spesifik, misalnya complete object-level miss rate atau zero-overlap damage miss rate, dan jelaskan bahwa metrik tersebut belum menilai cakupan area atau kontinuitas retakan.
C. Acceptance protocol: jembatan antara penelitian dan penerapan
Bagian 5.6 dan Table 12 adalah salah satu penambahan paling strategis di Rev 2. Naskah sekarang mengusulkan enam langkah sebelum model digunakan:
1. Shortlist berdasarkan benchmark dengan minimal tiga seed.
2. Uji terhadap gangguan pada capture chain yang direncanakan.
3. Periksa silent failure melalui false alarm dan missed damage.
4. Kalibrasi threshold dengan sampel lokal berlabel.
5. Audit scene overlap dan pembagian dataset.
6. Ukur throughput pada perangkat target.
manuscript_AiC_rev2.docx
manuscript_AiC_rev2.docx
Ini membuat naskah lebih relevan bagi pembaca AiC, terutama asset owner, inspection contractor, dan peneliti yang mengembangkan sistem inspeksi otomatis.

Namun, ada satu hal yang perlu diperhatikan: protocol tersebut masih merupakan proposed pre-deployment acceptance protocol, belum merupakan protokol yang tervalidasi melalui penerapan lapangan. Naskah sudah mengakui hal itu, dan sebaiknya konsisten mempertahankan batas klaim tersebut. Jangan menyebutnya sebagai framework deployment yang sudah terbukti.
3. Masalah terbesar yang masih tersisa
A. Random split belum menjawab generalisasi lintas jembatan
Ini masih menjadi keberatan metodologis utama saya.

DACL10k dibagi menjadi training, validation, dan test dengan iterative multi-label stratification pada tingkat gambar. Audit kemudian menemukan 47 dari 791 gambar test memiliki tetangga training dari scene yang sama.

Ketika 47 gambar tersebut dikeluarkan, mIoU turun sekitar 0,006–0,007. Secara agregat memang kecil dan ranking tidak berubah. Akan tetapi, hasil itu tidak membuktikan bahwa model dapat melakukan generalisasi ke jembatan yang belum pernah dilihat. 
manuscript_AiC_rev2.docx
manuscript_AiC_rev2.docx

Bayangkan satu jembatan memiliki 100 foto dari berbagai sudut. Foto-foto tersebut dapat tersebar di training dan test tanpa memiliki kemiripan geometris yang cukup untuk lolos SIFT/RANSAC. Model tetap dapat mempelajari karakteristik visual jembatan tersebut.

Ada tiga level evaluasi yang sebaiknya dibedakan:
Level evaluasi	Pertanyaan yang dijawab
Random image split	Apakah model bekerja pada gambar lain dari distribusi dataset yang sama?
Scene-disjoint split	Apakah model bekerja pada scene yang tidak pernah dilihat?
Bridge-disjoint split	Apakah model bekerja pada jembatan yang sama sekali belum pernah dilihat?
Untuk penelitian ini, saya paling menyarankan bridge-disjoint split jika metadata DACL10k memungkinkan. Jika tidak, gunakan scene-disjoint sebagai alternatif dan jelaskan keterbatasannya.

Saya memahami bahwa melakukan training ulang 12 konfigurasi mungkin membutuhkan waktu. Jika sumber daya terbatas, lakukan eksperimen tambahan yang terfokus pada SegFormer, UNet-EffNet, dan DeepLabV3+ dengan satu protokol group-disjoint yang konsisten. Namun, hasil tersebut harus diposisikan sebagai analisis tambahan, bukan pengganti evaluasi multi-seed utama.

Jika eksperimen ini tidak memungkinkan, pertahankan hasil sekarang, tetapi turunkan klaim tentang generalisasi. Jangan menyamakan cross-dataset transfer dengan unseen-bridge generalization.
B. Klaim tentang independensi dataset eksternal perlu sedikit dilunakkan
Naskah menyebut tidak ada gambar S2DS yang berasal dari DACL10k. Pemeriksaan menemukan maksimal empat SIFT inliers pada pasangan gambar S2DS, sedangkan positive controls berhasil ditemukan pada 37 dari 40 kasus.

Ini bukti yang baik bahwa prosedur pencarian memiliki sensitivitas terhadap overlap yang diuji. Namun, metode tersebut tidak dapat membuktikan tidak adanya hubungan sumber data dalam seluruh kemungkinan transformasi gambar.

Saya menyarankan mengganti pernyataan:
No S2DS image was derived from DACL10k.

Menjadi:
No geometric overlap between S2DS and DACL10k was detected under the proposed retrieval and verification procedure.

Perubahan kecil, tetapi lebih tepat secara ilmiah.
C. Statistik: klaim masih perlu dibatasi pada unit observasi
Naskah sudah cukup transparan bahwa bootstrap dilakukan pada tingkat gambar, sedangkan variasi antar-jembatan tidak ditangkap. Ini bagus.

Tetapi, pada S2DS, 743 gambar merupakan patch yang dipotong dari foto yang lebih besar. Artinya, beberapa gambar bisa berkorelasi karena berasal dari sumber foto yang sama. Bootstrap pada tingkat patch dapat menghasilkan interval kepercayaan yang terlalu sempit.

Saya sarankan mencari metadata sumber foto S2DS. Jika tersedia, lakukan bootstrap berdasarkan foto induk atau kelompok sumber. Jika tidak, limitation yang sudah ditulis perlu dipertahankan dan dibahas lebih jelas.

Selain itu, penggunaan tiga seed merupakan peningkatan dari satu seed, tetapi tetap belum cukup untuk mengestimasi distribusi variasi training secara presisi. Penulis sudah menggunakan aturan konservatif: signifikan setelah Holm correction dan arah perbedaan sama pada ketiga seed. Itu pendekatan yang dapat dipertahankan, asalkan klaimnya tidak digeneralisasi melebihi tiga seed tersebut.
4. Ada beberapa hal yang perlu diperiksa ulang pada hasil dan narasi
Saya menemukan beberapa hal yang perlu dibereskan sebelum naskah dikirim.

Pertama, konsistensi angka mIoU. Table 4 menampilkan SegFormer 0,444, sedangkan Table 9 menampilkan 0,445. Naskah menjelaskan bahwa keduanya berasal dari pipeline inferensi berbeda. Penjelasan itu dapat diterima, tetapi sebaiknya beri catatan yang lebih terlihat pada caption atau catatan kaki tabel. Jangan sampai pembaca mengira angka tersebut merupakan kesalahan pembulatan.

Kedua, istilah zero-shot. Rev 2 lebih tepat menggunakan istilah without retraining, tetapi masih perlu membedakan penggunaan threshold yang ditentukan dari validation DACL10k dengan threshold default. Saya menyarankan istilah konsisten: no-retraining external evaluation with source-calibrated thresholds.

Ketiga, perbandingan speed. Pengukuran sudah lebih jelas: NVIDIA L4, batch size 1, float32, input tensor sampai class masks, dengan decoding dan resizing dikecualikan. Karena itu, 127 FPS DeepLabV3+ bukan throughput sistem inspeksi lengkap. Jangan mengubahnya menjadi klaim real-time deployment tanpa pengukuran tambahan pada capture pipeline. 
manuscript_AiC_rev2.docx

Keempat, compound corruption. Klaim bahwa kombinasi gangguan lebih buruk pada 34 dari 36 kondisi perlu disertai penjelasan apakah semua perbandingan dilakukan pada severity dan urutan aplikasi yang sama. Metode sudah menyebut urutannya, tetapi pembaca perlu memahami bahwa hasil tersebut berasal dari simulasi sintetis, bukan video lapangan.

Kelima, perbandingan model. Karena pretrained weights, loss, dan augmentasi berbeda, hasilnya merupakan perbandingan off-the-shelf model configurations, bukan eksperimen yang mengisolasi efek arsitektur. Rev 2 sudah mengakui hal ini. Pertahankan batas tersebut di abstract, discussion, dan conclusion.
5. Apakah Rev 2 sudah cukup kuat untuk AiC?
Menurut saya, kekuatan Rev 2 sekarang bukan lagi sekadar:

"Empat model segmentasi dibandingkan pada DACL10k."

Melainkan:

"Benchmark accuracy alone is insufficient for selecting reliable bridge damage segmentation models because model rankings can change under image degradation, compound capture conditions, and independently labeled external datasets."

Ini merupakan argumen yang jauh lebih kuat.

Saya juga menyukai keputusan untuk tidak menambahkan arsitektur baru. Empat model yang dipilih sudah cukup untuk menunjukkan bahwa akurasi, robustness, critical-damage detection, generalisasi, dan kecepatan tidak selalu berjalan searah.

Ada satu hal yang menurut saya masih dapat diperkuat dalam diskusi: hubungan antara kesalahan segmentasi dan keputusan inspeksi teknik. Misalnya, crack yang tidak terdeteksi bukan hanya kesalahan pixel classification, tetapi dapat menyebabkan indikasi kerusakan tidak masuk ke tahap pemeriksaan lanjutan. Sebaliknya, false positive dapat meningkatkan beban pemeriksaan manual. Naskah sudah mulai membahas hal ini, tetapi masih bisa lebih tajam.
6. Penilaian saya terhadap Rev 2
Ini penilaian editorial-subjektif saya, bukan skor resmi AiC atau prediksi keputusan editor.
Aspek	Rev 1	Rev 2
Relevansi dengan AiC	8,5	8,5
Research gap	7,0	8,0
Novelty	7,0	7,8
Kekuatan eksperimen	7,5	8,8
Validitas metodologi	6,5	7,0
Kedalaman diskusi	6,5	8,0
Implikasi praktis	6,5	8,5
Kualitas penyajian	7,5	8,0
Rekomendasi: Major revision sebelum submission
Rev 2 menunjukkan peningkatan substansial. Secara konten, sudah layak dipersiapkan sebagai kandidat artikel AiC. Namun, validitas pembagian dataset masih menjadi titik lemah yang dapat menjadi alasan reviewer mempertanyakan kesimpulan utama.

7. Pekerjaan yang masih harus diselesaikan
Selain revisi ilmiah, saya menemukan beberapa placeholder yang tidak boleh tertinggal saat submission:
- CRediT authorship contribution statement masih berupa instruksi untuk diisi.
- Repository link pada Data Availability masih [repository link, to add].
- Acknowledgements masih berupa placeholder.
- Identitas penulis, afiliasi, dan corresponding author masih placeholder.
- Deklarasi penggunaan AI menyebut Claude untuk drafting dan analisis kode. Pastikan deklarasi akhir mencerminkan penggunaan alat yang sebenarnya dan mengikuti kebijakan penerbit.
- Referensi dan seluruh sitasi perlu diperiksa kembali, khususnya status publikasi referensi terbaru serta kecocokan klaim dengan sumber aslinya.
Bagian-bagian ini terlihat pada halaman 30–31 manuskrip. 
manuscript_AiC_rev2.docx

Urutan prioritas yang saya rekomendasikan:
1. Selesaikan atau tegaskan keterbatasan group-disjoint split.
2. Perjelas definisi critical-damage miss rate dan batas interpretasinya.
3. Perkuat pembahasan implikasi terhadap keputusan inspeksi.
4. Periksa konsistensi seluruh angka, caption, dan klaim statistik.
5. Finalisasi repository, metadata penulis, deklarasi, dan referensi.
Saya tidak menyarankan menambah banyak eksperimen baru di luar prioritas pertama. Rev 2 sudah memiliki cukup banyak eksperimen; sekarang yang dibutuhkan adalah memastikan semua hasil tersebut membentuk satu argumen ilmiah yang konsisten.
Kesimpulan saya
Saya lebih optimistis terhadap Rev 2 dibandingkan Rev 1. Penambahan compound corruption, critical-damage miss rate, dan acceptance protocol membuat kontribusi penelitian lebih jelas dan lebih relevan untuk Automation in Construction.

Ada satu pesan ilmiah yang menurut saya harus menjadi pusat manuskrip ini:

The best segmentation model is not necessarily the most reliable model for automated bridge inspection.

SegFormer unggul dalam akurasi umum, UNet-EffNet dapat lebih baik dalam skenario tertentu yang berisiko, DeepLabV3+ menawarkan throughput tinggi tetapi rentan terhadap blur, dan YOLO11 menunjukkan keterbatasan pada kompresi. Temuan ini memberikan alasan kuat mengapa pemilihan model harus didasarkan pada profil risiko inspeksi, bukan satu angka mIoU.

Saran saya: jangan buru-buru submission. Selesaikan persoalan split terlebih dahulu jika data memungkinkan. Itu akan meningkatkan kredibilitas seluruh kesimpulan, bukan hanya satu bagian eksperimen.

Langkah berikutnya yang paling bernilai adalah melakukan reviewer-style audit khusus terhadap Rev 2: memeriksa setiap klaim di abstract, introduction, results, dan discussion terhadap tabel, angka eksperimen, serta referensi, agar tidak ada klaim yang lebih kuat daripada bukti yang mendukungnya.