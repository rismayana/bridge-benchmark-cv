# Apakah Peringkat Benchmark Bertahan? Audit Multi-Seed atas Ketahanan, Generalisasi Lintas Dataset, dan Kebocoran Data pada Segmentasi Kerusakan Jembatan DACL10k

## Abstrak

Model segmentasi kerusakan jembatan biasanya diperingkat berdasarkan akurasi benchmark, padahal inspeksi membutuhkan keandalan saat kualitas pengambilan gambar menurun dan saat menghadapi data baru. Empat model siap pakai (SegFormer-B2, UNet-EfficientNet-B4, DeepLabV3+, YOLO11-seg) masing-masing dilatih dengan tiga seed pada DACL10k, diuji dengan enam gangguan tunggal dan tiga gangguan gabungan sintetis, dinilai dari kerusakan kritis yang sama sekali terlewat, dan tanpa pelatihan ulang diuji pada dua dataset yang dilabeli secara independen. Perbedaan hanya diklaim bila signifikan setelah koreksi Holm dan konsisten di semua seed. SegFormer unggul pada DACL10k (mean IoU 0,444) dan citra korosi, tetapi tidak pada S2DS. Ketahanan tidak mengikuti akurasi: pada gabungan motion blur dan JPEG, UNet-EfficientNet setara dengan SegFormer dalam mean IoU tetapi melewatkan lebih sedikit kerusakan kritis, sedangkan blur menghilangkan sebagian besar prediksi DeepLabV3+. Gangguan gabungan lebih merusak daripada komponen terburuknya; dengan ketiga gangguan pada tingkat 2–3, tidak ada model yang menemukan sepertiga kerusakan kritis. Ambang yang disetel tidak dapat dipindahkan ke data lain, dan satu seed membalik dua kesimpulan. Hasilnya membentuk usulan protokol penerimaan sebelum penerapan.

## Sorotan

- Empat model segmentasi, masing-masing tiga seed, diuji pada DACL10k dan dua dataset berlabel independen
- Peringkat DACL10k bertahan pada citra korosi, tetapi keunggulan SegFormer hilang pada S2DS
- Pada motion blur dan JPEG, UNet-EffNet setara SegFormer dalam mIoU tetapi lebih sedikit melewatkan kerusakan kritis
- Gangguan gabungan lebih merusak daripada gangguan tunggal mana pun; dengan ketiganya pada tingkat 2–3, tak ada model yang menemukan sepertiga kerusakan kritis
- Usulan protokol penerimaan sebelum penerapan mengubah hasil benchmark menjadi pilihan model

## Kata kunci

Inspeksi jembatan; Segmentasi semantik; Ketahanan; Pergeseran domain; Kebocoran data; Benchmarking; Pembelajaran mendalam

## 1. Pendahuluan

Inspeksi visual adalah sumber utama data kondisi jembatan beton [@koch2015; @spencer2019], dan segmentasi citra dapat mengubah foto inspeksi serta video drone menjadi peta kerusakan [@hoskere2020; @rahman2026]. DACL10k membuat tugas ini dapat diukur: 9.920 citra inspeksi dari lebih dari 100 jembatan, dilabeli dengan 19 kelas yang dapat saling tumpang tindih [@flotzinger2024]. Sejak dirilis, penelitian pada DACL10k sebagian besar berupaya menaikkan satu angka mIoU uji, melalui ensemble [@flotzinger2024w], data sintetis [@synthdacl2025], backbone besar hasil prapelatihan [@khan2026], dan modul baru [@chai2026; @ma2026].

Skor benchmark yang lebih tinggi tidak memberi tahu pemilik aset model mana yang sebaiknya dipakai. Ada tiga pertanyaan yang penting di lapangan. Apakah peringkat bertahan terhadap blur, noise, kompresi, dan pencahayaan buruk? Apakah peringkat bertahan pada citra yang dilabeli tim lain? Apakah perbedaan dua model itu nyata, atau hanya artefak satu kali pelatihan [@bouthillier2021]? Penelitian DACL10k terkini mulai melaporkan seed, kalibrasi, dan uji gangguan [@ma2026; @rafiei2026; @ali2026], tetapi belum ada yang menguji model terlatih pada data eksternal berlabel independen, dan belum ada yang memeriksa apakah citra uji eksternal berasal dari sumber data latih.

Penelitian ini mengaudit empat keluarga model siap pakai yang dapat dilatih praktisi dengan satu GPU. Kami mengajukan empat pertanyaan:

- **RQ1 (akurasi).** Bagaimana perbandingan satu Transformer, dua encoder–decoder CNN, dan satu model segmentasi instans pada segmentasi multi-label 19 kelas, terutama pada kelas kecil dan langka, dan berapa kecepatan inferensinya?
- **RQ2 (ketahanan).** Apakah peringkat akurasi bertahan di bawah enam gangguan citra umum dengan tingkat keparahan yang meningkat, baik tunggal maupun gabungan, dan seberapa banyak kerusakan kritis yang terlewat?
- **RQ3 (generalisasi lintas dataset).** Apakah peringkat DACL10k bertahan pada dataset berlabel independen tanpa pelatihan ulang, seberapa peka akurasi terhadap ambang keputusan, dan apakah ambang yang disetel pada DACL10k dapat dipindahkan?
- **RQ4 (keandalan klaim).** Kesimpulan satu seed mana yang bertahan dengan tiga seed, dan seberapa besar tumpang tindih adegan latih–uji menggelembungkan skor?

Kontribusi penelitian ini adalah:

1. Benchmark multi-label terkendali atas empat keluarga model dengan tiga seed, diuji di bawah enam gangguan pada lima tingkat keparahan dan tiga gangguan gabungan, dengan bootstrap berpasangan tingkat citra dan koreksi Holm, serta aturan klaim yang juga mensyaratkan arah yang sama di setiap seed.
2. Uji tanpa pelatihan ulang pada dua dataset berlabel independen, S2DS dan dataset kondisi korosi: peringkat DACL10k hanya sebagian bertahan, dan ambang yang disetel tidak dapat dipindahkan.
3. Audit kebocoran dengan pencarian fitur lokal dan verifikasi geometris disertai kontrol positif, diterapkan antardataset dan di dalam pembagian DACL10k, dengan dampak tumpang tindih terhadap mIoU dikuantifikasi.
4. Throughput model diukur untuk semua model pada satu GPU, dari tensor masukan sampai mask kelas.
5. Laju luput tanpa tumpang tindih (zero-overlap miss rate) untuk kerusakan kritis (retak, tulangan terbuka, spalling) di samping mIoU, serta usulan protokol penerimaan sebelum penerapan yang menerjemahkan hasil menjadi pilihan model untuk berbagai skenario inspeksi, dengan kode evaluasi dirilis untuk dipakai ulang.

Kami tidak mengusulkan arsitektur baru dan tidak bersaing dengan ensemble pemenang kompetisi. Seed, uji gangguan, dan pemeriksaan kebocoran masing-masing sudah pernah dipakai pada DACL10k [@ma2026; @rafiei2026; @ali2026]; kontribusi di sini adalah menggabungkannya dengan uji eksternal dalam satu audit tentang apakah peringkat benchmark bertahan, lalu menerjemahkan hasilnya menjadi profil model, panduan skenario, dan usulan protokol penerimaan yang dapat diterapkan tim inspeksi pada model dan citra mereka sendiri (Subbab 5.6). Evaluasi dilakukan pada tiga tingkat: pembagian uji DACL10k mengukur akurasi di dalam distribusi sumber, gangguan citra mengukur kepekaan terhadap kualitas pengambilan gambar, dan dua dataset eksternal, yang berasal dari jembatan, kamera, dan pelabel lain, menguji perpindahan ke data baru. Pembagian DACL10k yang memisahkan jembatan, yang akan berada di antara tingkat pertama dan ketiga, tidak dapat dilakukan karena dataset ini tidak mencantumkan identitas jembatan.

## 2. Kajian pustaka

### 2.1 Pengenalan kerusakan jembatan berbasis visi

Visi komputer untuk inspeksi infrastruktur sipil telah dikaji oleh Koch dkk. [@koch2015] dan Spencer dkk. [@spencer2019]. Penelitian pembelajaran mendalam awal mengklasifikasikan potongan citra sebagai retak atau utuh [@cha2017; @dorafshan2018], kemudian jaringan konvolusional penuh menghasilkan peta retak tingkat piksel [@dung2019; @zhang2019; @liu2019]. Penelitian berikutnya menyegmentasi beberapa jenis kerusakan dan material dalam satu model [@rubio2019; @hoskere2020] serta mengklasifikasikan beberapa cacat yang muncul bersamaan pada jembatan beton bertulang [@huthwohl2019; @mundt2019]. Bianchi dan Hebdon [@bianchi2022] mensurvei dataset inspeksi publik di balik kemajuan ini dan mencatat ukurannya yang kecil serta definisi label yang berbeda-beda. Penelitian terkini di jurnal ini menanamkan segmentasi ke dalam alur kerja inspeksi yang utuh: jaringan retak ringan untuk beberapa material jembatan [@mohammed2026], penilaian kondisi tingkat elemen berbasis drone [@rahman2026], pengukuran retak dari citra drone [@zhang2026], interpretasi bebas citra inspeksi [@wang2026], dan perangkat inspeksi realitas campuran [@pantoja2025]. Pengumpulan data dengan drone di sekitar jembatan juga merupakan topik yang aktif [@kang2018]. Sistem-sistem ini mewarisi keandalan model segmentasi di dalamnya, sehingga model tersebut perlu diuji melampaui benchmark tempat ia dilatih.

### 2.2 DACL10k dan dorongan menaikkan mIoU

DACL10k [@flotzinger2024] mendefinisikan 19 kelas (13 kerusakan, 6 objek) yang mask-nya dapat tumpang tindih, dan baseline terbaiknya mencapai 0,42 mIoU pada set uji resmi. dacl-challenge di WACV 2024 [@flotzinger2024w] menaikkan skor terbaik menjadi sekitar 0,51 pada set uji tersembunyi, sebagian besar dengan ensemble. synth-dacl [@synthdacl2025] menambahkan citra latih yang dibangun dari tekstur beton sintetis dan melaporkan kenaikan mIoU 2% pada 15 set uji terganggu. Khan dan Kromanis [@khan2026] membandingkan paradigma prapelatihan pada sepuluh konfigurasi dengan empat GPU A100 dan menemukan bahwa prapelatihan lebih menentukan daripada arsitektur: DINOv2-L mencapai 49,16% mIoU validasi dan ensemble tiga model 51,08%.

### 2.3 Modul multi-label dan pembagian ulang data

Karena label uji resmi disembunyikan, penelitian jurnal terkini membagi ulang citra latih dan validasi resmi. DKG-Net [@chai2026] menambahkan penalaran keberadaan kelas berbasis pengetahuan pada SegFormer MiT-B2 dan melaporkan 41,25% mIoU uji dibanding 39,41% untuk SegFormer biasa, dari satu kali pelatihan per model. Ma dkk. [@ma2026] mengusulkan modul penghalusan yang mempertahankan tumpang tindih dan, tidak seperti kebanyakan penelitian, melaporkan tiga seed dengan interval bootstrap: peningkatan terhadap SegFormer sebesar +0,06 poin dengan CI 95% yang memuat nol. Hasil mereka menjadi peringatan bahwa peningkatan satu atau dua poin dari satu kali pelatihan pada DACL10k mungkin tidak nyata.

### 2.4 Studi keandalan pada DACL10k

Dua penelitian terkini melangkah melampaui akurasi. Rafiei dkk. [@rafiei2026] menggabungkan adapter ViT-S dengan kalibrasi konformal, lima seed, dan 17 perturbasi, serta menyatakan bahwa perpindahan ke domain eksternal belum divalidasi. Ali dan Nasir [@ali2026] merilis kode untuk manuskrip tentang ketidakpastian terkalibrasi, penjelasan, dan ketahanan, dengan tiga seed, empat gangguan pada tiga tingkat keparahan, dan penyaring citra hampir-duplikat berbasis perceptual hashing. Baseline SegFormer-B2 mereka mencapai 0,410 ± 0,002 pada pembagian validasi resmi.

### 2.5 Ketahanan, pergeseran dataset, dan praktik evaluasi

Degradasi citra menurunkan akurasi jaringan dalam: blur dan noise lebih merugikan pengklasifikasi citra daripada perubahan kontras [@dodge2016], dan benchmark gangguan standar kini menguji klasifikasi [@hendrycks2019] dan segmentasi semantik [@kamann2020] pada beberapa tingkat keparahan. Dalam inspeksi, motion blur dari pemindai yang bergerak terbukti menurunkan kinerja deteksi retak [@lee2025]. Risiko kedua adalah pergeseran dataset. Setiap dataset membawa bias pengambilan gambar dan pelabelannya sendiri, sehingga model yang dilatih pada satu dataset sering kehilangan akurasi pada dataset lain [@torralba2011], dan akurasi dapat turun bahkan pada set uji yang direplikasi dengan cermat [@recht2019]. Karena itu, generalisasi domain menjadi tujuan eksplisit dalam penelitian segmentasi retak dan komponen jembatan terkini [@tao2024; @xu2026].

Risiko ketiga terletak pada evaluasi itu sendiri. Peringkat metode analisis citra dapat berubah karena sampel uji, metrik, dan cara agregasi [@maierhein2018], dan pemilihan metrik harus mengikuti tugasnya [@maierhein2024]. Variasi pelatihan akibat seed dan urutan data dapat melebihi peningkatan yang dilaporkan dalam makalah [@bouthillier2021]. Citra hampir-duplikat yang ada di set latih dan set uji menggelembungkan skor [@barz2020], dan kebocoran semacam ini merupakan penyebab umum hasil yang tidak dapat direproduksi dalam sains berbasis pembelajaran mesin [@kapoor2023].

### 2.6 Posisi penelitian ini

Tabel 1 merangkum cara penelitian DACL10k terbaru mengevaluasi modelnya.

Table: Tabel 1. Praktik evaluasi pada penelitian DACL10k terkini.

| Penelitian | Seed dan uji | Gangguan | Dataset eksternal | Pemeriksaan kebocoran | Kecepatan pada satu GPU |
| --- | --- | --- | --- | --- | --- |
| DACL10k [@flotzinger2024] | 1 kali | Tidak | Tidak | Tidak | Tidak |
| Khan dan Kromanis [@khan2026] | Tidak dilaporkan | Tidak dilaporkan | Tidak | Tidak | Tidak |
| DKG-Net [@chai2026] | 1 kali | Tidak | Tidak | Tidak | Ya (RTX 4070 Ti S) |
| Ma dkk. [@ma2026] | 3 seed, CI bootstrap | Tidak | Tidak | Tidak | Tidak (parameter, GFLOPs) |
| Rafiei dkk. [@rafiei2026] | 5 seed | 17 jenis | Tidak | Pembagian terpisah per kelompok | Tidak disebutkan |
| Ali dan Nasir [@ali2026] | 3 seed, bootstrap + Holm | 4 jenis, 3 tingkat | Tidak | Perceptual hash | Tidak disebutkan |
| Penelitian ini | 3 seed, bootstrap + Holm + aturan konsistensi seed | 6 jenis, 5 tingkat; 3 gabungan | S2DS, korosi | Verifikasi geometris dengan kontrol positif | Ya (L4, sampai mask) |

Celah yang diisi penelitian ini adalah uji eksternal. Tidak ada penelitian DACL10k yang kami temukan yang mengevaluasi model terlatih pada data berlabel independen, dan tidak ada yang mengaudit apakah citra eksternal tumpang tindih dengan sumber data latih. Uji gangguan kami mencakup lebih sedikit jenis daripada [@rafiei2026] tetapi lebih banyak tingkat keparahan daripada [@ali2026], serta menambahkan kompresi dan kabut, yang penting untuk rekaman drone, ditambah gangguan gabungan dan laju luput tanpa tumpang tindih untuk kerusakan kritis.

## 3. Metode

Gambar 1 merangkum rancangan penelitian.

![Gambar 1. Rancangan penelitian. Empat keluarga model masing-masing dilatih dengan tiga seed pada pembagian DACL10k yang tetap dan dievaluasi pada citra yang sama di setiap uji; perbedaan hanya diklaim dengan aturan konsistensi seed.](figures/fig1_workflow.png)

### 3.1 Data

**DACL10k.** Kami memakai 19 kelas resmi: 13 kelas kerusakan (crack, alligator crack, efflorescence, rust, exposed rebars, spalling, rockpocket, washouts/concrete corrosion, hollowareas, wetspot, weathering, graffiti, cavity) dan 6 objek (bearing, expansion joint, drainage, protective equipment, joint tape, restformwork). Label uji resmi tidak dipublikasikan, sehingga 7.910 citra latih dan validasi berlabel dibagi 80:10:10 dengan stratifikasi multi-label iteratif (seed 42) menjadi 6.328 citra latih, 791 citra validasi, dan 791 citra uji. Pembagian ini dikunci dalam berkas manifest yang dipakai bersama oleh semua model.

Sekitar 20% piksel berlabel memiliki dua kelas atau lebih, misalnya karat pada tulangan terbuka. Mask satu label akan menghilangkan sekitar 66% piksel tulangan terbuka, sehingga setiap citra memiliki 19 kanal target biner.

**S2DS** [@benz2022]. 743 citra dengan satu label per piksel. Empat kelas cocok dengan DACL10k: retak (crack dan alligator crack digabung), spalling, karat, dan efflorescence. Karena S2DS tidak dapat menandai tumpang tindih, kami juga melaporkan IoU longgar (lenient IoU): untuk setiap kelas, piksel prediksi yang label S2DS-nya adalah kelas padanan lain tidak dihitung sebagai positif palsu, sedangkan positif palsu pada piksel tanpa label tetap dihitung.

**Kondisi korosi** [@bianchi2021]. 440 citra, 8 di antaranya dikeluarkan karena mask-nya tidak sejajar, sehingga tersisa 432. Label Fair, Poor, dan Severe semuanya dipetakan ke karat, dan recall dilaporkan per tingkat keparahan. Karat ringan tidak dilabeli dalam dataset ini, sehingga sebagian positif palsu mungkin sebenarnya karat.

### 3.2 Model

Tabel 2 memuat keempat model yang dibandingkan.

Table: Tabel 2. Model yang dibandingkan.

| Model | Backbone | Prapelatihan pada | Parameter |
| --- | --- | --- | --- |
| SegFormer [@xie2021] | MiT-B2 | ADE20K (segmentasi) [@zhou2017] | 27,4 M |
| DeepLabV3+ [@chen2018] | ResNet-50 [@he2016] | ImageNet (klasifikasi) [@deng2009] | 26,7 M |
| UNet [@ronneberger2015] | EfficientNet-B4 [@tan2019] | ImageNet (klasifikasi) | 20,2 M |
| YOLO11m-seg [@jocher2024] | YOLO11m | COCO (segmentasi instans) [@lin2014] | 22,4 M |

Keempat model mencakup satu Transformer, dua encoder–decoder CNN, dan satu model segmentasi instans, semuanya cukup kecil untuk satu GPU konsumen. Setiap model memakai bobot prapelatihan standarnya, sebagaimana praktisi akan memakainya; kami memperlakukan sumber prapelatihan sebagai bagian dari setiap paket siap pakai (lihat Subbab 5.7).

### 3.3 Pelatihan

Tabel 3 memuat pengaturan pelatihan.

Table: Tabel 3. Pengaturan pelatihan.

| Pengaturan | Nilai |
| --- | --- |
| Ukuran masukan | 512 × 512 |
| Ukuran batch | 8 |
| Epoch | maksimal 50; berhenti dini setelah 10 epoch tanpa perbaikan |
| Optimizer | AdamW [@loshchilov2019], laju pembelajaran 1e-4, 3 epoch pemanasan |
| Jadwal | kosinus (model PyTorch); linear sampai 0,01 (YOLO11) |
| Loss | 0,5 BCE + 0,5 Dice [@milletari2016], sigmoid per kelas (model PyTorch); bawaan Ultralytics (YOLO11) |
| Presisi | campuran (AMP) |
| Seed | 42, 123, 456 |

Model PyTorch memakai Albumentations [@buslaev2020] dengan pembalikan, rotasi 90°, kecerahan dan kontras (±0,3), color jitter, serta noise Gaussian/ISO (*p* = 0,2), tanpa blur. YOLO11 memakai augmentasi bawaan Ultralytics (mosaic, HSV, translasi, penskalaan, pembalikan) tanpa noise. Mask YOLO11 dilatih dengan overlap_mask = False agar instans yang tumpang tindih tetap dipertahankan; saat pengujian, instans dari kelas yang sama digabung menjadi satu mask kelas. Model dengan mIoU validasi terbaik yang disimpan. Pelatihan dijalankan pada satu GPU NVIDIA T4 atau L4 di Google Colab.

### 3.4 Evaluasi

**Akurasi.** IoU, F1, presisi, dan recall per kelas, dihitung dari positif benar, positif palsu, dan negatif palsu yang diakumulasikan atas seluruh piksel uji (tingkat dataset) lalu dirata-ratakan atas 19 kelas, serta laju alarm palsu: proporsi piksel tanpa label yang diprediksi sebagai kelas apa pun. Ambang bawaan adalah 0,5 (PyTorch) dan confidence 0,25 (YOLO11).

**Ketahanan.** Mengikuti benchmark gangguan untuk klasifikasi dan segmentasi [@hendrycks2019; @kamann2020], citra uji didegradasi dengan enam gangguan pada lima tingkat keparahan masing-masing, dipilih untuk meniru pengambilan gambar di lapangan (Gambar 2): Gaussian blur (*σ* = 1, 2, 3, 4, 6 px; tidak fokus), motion blur (kernel garis 5, 9, 15, 21, 31 px pada sudut acak; gerakan kamera atau drone), noise Gaussian (*σ* = 8, 12, 18, 26, 38 pada skala 0–255; noise sensor), cahaya rendah (intensitas dikalikan 0,65, 0,50, 0,38, 0,28, 0,20; bayangan di bawah lantai jembatan), kompresi JPEG (kualitas 50, 30, 20, 12, 7; pendekatan untuk kompresi video dan transmisi), dan kabut (transmisi 0,8, 0,65, 0,5, 0,4, 0,3 dengan gradien vertikal). Gangguan diterapkan setelah citra diubah ukurannya menjadi 512 px. Bagian acak setiap gangguan (pola noise, sudut gerak, arah kabut) ditetapkan per citra berdasarkan isi citra, sehingga setiap model menerima masukan yang identik dan keparahan meningkat secara monoton. Setiap gangguan diringkas dengan rata-rata mIoU atas lima tingkat keparahannya dan dengan retensi, yaitu rata-rata atas tingkat keparahan dari mIoU dibagi mIoU bersih. Uji satu tingkat yang dilakukan lebih awal (kernel blur 7–11, varians noise 80–150, kecerahan ±0,5 dengan kontras ±0,4) dilaporkan sebagai pemeriksaan konsistensi.

**Gangguan gabungan.** Citra lapangan sering mengalami beberapa degradasi sekaligus. Tiga kombinasi diuji pada tingkat keparahan 1–3: motion blur + JPEG (kamera bergerak dengan video terkompresi), cahaya rendah + noise Gaussian (bayangan di bawah lantai jembatan, saat sensor menaikkan penguatan), dan motion blur + cahaya rendah + JPEG. Komponen diterapkan dengan urutan tersebut, masing-masing pada tingkat keparahan yang sama dan dengan pola acak yang sama seperti pada uji gangguan tunggal, sehingga hasil gabungan dapat dibandingkan langsung dengan komponen terburuknya yang diterapkan sendiri.

**Laju luput tanpa tumpang tindih.** mIoU merata-ratakan 19 kelas, termasuk objek seperti drainase yang jika terlewat berisiko kecil, dan menghargai tumpang tindih piksel, bukan ditemukannya setiap kerusakan. Karena itu kami juga mengukur seberapa sering kerusakan yang menandakan retak atau hilangnya penampang beton sama sekali terlewat. Untuk crack, alligator crack, exposed rebars, dan spalling, setiap pasangan citra–kelas yang ada di label uji (696 pasangan pada 791 citra: 198, 37, 87, dan 374) dihitung terlewat jika tidak ada piksel prediksi kelas tersebut yang tumpang tindih dengannya, dan laju luput tanpa tumpang tindih adalah proporsi pasangan yang terlewat. Karena satu piksel yang tumpang tindih sudah dihitung ditemukan, laju ini adalah batas bawah dari apa yang oleh inspektur akan disebut terlewat; ukuran ini tidak menilai cakupan, kontinuitas retak, atau lebar retak. Sebagai pemeriksaan yang lebih ketat, suatu pasangan juga dihitung terlewat jika kurang dari 10% atau 25% piksel labelnya terprediksi. Laju ini dihitung pada citra bersih, pada tingkat keparahan 3 setiap gangguan tunggal, dan pada setiap tingkat gangguan gabungan, dengan bootstrap dan aturan klaim yang sama seperti mIoU.

![Gambar 2. Enam gangguan pada lima tingkat keparahan, diterapkan pada satu citra uji DACL10k setelah diubah ukurannya menjadi 512 px.](figures/fig2_corruptions.png)

**Uji eksternal.** Model diterapkan tanpa pelatihan ulang. Satu ambang global per kali pelatihan (ambang yang disetel) dipilih pada pembagian validasi DACL10k dari grid 0,05 sampai 0,90 dengan langkah 0,05 dan menjadi pengaturan utama; ambang bawaan dilaporkan sebagai analisis sensitivitas. Untuk melihat seberapa peka setiap hasil terhadap pilihan ini, IoU juga dihitung pada setiap ambang di grid pada pembagian uji DACL10k, S2DS, dan data korosi. Ambang terbaik pada suatu set uji memakai labelnya sendiri, sehingga ambang ini merupakan acuan optimistis, bukan pengaturan yang dapat dipakai.

**Statistik.** Skor model adalah rata-rata atas tiga seed. Pasangan model dibandingkan dengan bootstrap berpasangan atas citra [@efron1993] (10.000 pengambilan ulang, dengan citra hasil pengambilan ulang yang sama untuk semua seed dan model), dan nilai p dua sisi dikoreksi dengan metode Holm [@holm1979]. Suatu perbedaan hanya diklaim jika signifikan setelah koreksi dan memiliki tanda yang sama di ketiga seed. Simpangan baku antar-seed menggambarkan variasi pelatihan, dan interval bootstrap menggambarkan variasi atas citra uji; keduanya tidak menangkap variasi antarjembatan. Uji dan aturan yang sama diterapkan pada setiap tingkat keparahan gangguan serta pada rata-rata mIoU dan retensi per gangguan.

### 3.5 Audit kebocoran

Kami memeriksa dua jenis tumpang tindih: citra S2DS yang dipotong dari foto DACL10k, dan citra uji DACL10k yang menampilkan adegan yang sama dengan citra latih. Setiap citra kueri dibandingkan dengan setiap citra kandidat dalam tiga tahap:

1. **Pencarian.** Fitur SIFT [@lowe2004] (2.000 per citra) dikuantisasi dengan pohon kosakata dua tingkat [@nister2006] (16 ribu kata). Kandidat adalah gabungan 50 citra teratas menurut tiga skor: kosinus tf-idf atas ubin citra pada grid 1×1, 2×2, dan 3×3, proporsi kata kueri berbobot idf yang ditemukan pada kandidat, dan embedding ResNet-18 [@he2016] dengan generalized-mean (GeM) pooling [@radenovic2019] per ubin.
2. **Verifikasi geometris.** Pasangan SIFT tetangga terdekat timbal balik (rasio 0,8) dicocokkan dengan transformasi similaritas RANSAC [@fischler1981] (4 px), seperti pada pencarian objek skala besar [@philbin2007]. Suatu pasangan dianggap tumpang tindih pada 10 inlier unik atau lebih dengan skala (0,05–5) dan sebaran yang masuk akal.
3. **Kontrol positif.** Potongan acak bertekstur dari citra latih dicerahkan dan dikompresi JPEG (kualitas 75) lalu dimasukkan sebagai kueri. Proporsi kontrol yang sumbernya ditemukan menjadi perkiraan sensitivitas audit.

Ambang 10 inlier ditetapkan dari sebaran pasangan yang tidak mungkin cocok (maksimal 4 inlier, kecuali foto berurutan dari adegan yang sama). Untuk pemeriksaan di dalam DACL10k, mIoU dihitung ulang pada citra uji tanpa tetangga di data latih, dengan interval bootstrap untuk selisih antara citra bertetangga dan citra bersih.

### 3.6 Kecepatan

Keempat model diukur waktunya pada satu GPU NVIDIA L4 dengan ukuran batch 1, 512 × 512, float32, dari tensor masukan sampai mask kelas (YOLO11 termasuk non-maximum suppression). Delapan citra uji yang sama dipakai, dengan 30 kali pemanasan dan lima putaran 200 inferensi per model, model diukur bergantian, dengan sinkronisasi CUDA; nilai median yang dilaporkan. Dekode citra, perubahan ukuran, dan transfer dari host ke perangkat tidak dihitung, sehingga angkanya adalah throughput model, bukan throughput sistem secara keseluruhan.

## 4. Hasil

### 4.1 Akurasi pada DACL10k (RQ1)

SegFormer adalah model paling akurat, dan keenam perbedaan berpasangan signifikan dengan tanda yang sama di setiap seed (Tabel 4).

Table: Tabel 4. Akurasi pada pembagian uji DACL10k (791 citra, rata-rata tiga seed, ambang bawaan). Nilai terbaik per kolom dicetak tebal.

| Model | mIoU (rata-rata ± SD) | F1 | Presisi | Recall | Alarm palsu | FPS (L4) |
| --- | --- | --- | --- | --- | --- | --- |
| SegFormer | **0,444 ± 0,003** | **0,586** | **0,630** | **0,555** | **0,098** | 48 |
| UNet-EffNet | 0,419 ± 0,004 | 0,561 | 0,599 | 0,543 | 0,113 | 50 |
| DeepLabV3+ | 0,402 ± 0,005 | 0,547 | 0,588 | 0,526 | 0,116 | **127** |
| YOLO11 | 0,352 ± 0,016 | 0,490 | 0,551 | 0,467 | 0,160 | 64 |

Selisih UNet-EffNet dan DeepLabV3+ kecil (0,017) tetapi konsisten; dengan satu seed selisih ini tidak signifikan. SegFormer terbaik pada 13 dari 19 kelas, UNet-EffNet pada 4 kelas (bearing, drainage, expansion joint, dan cavity), dan DeepLabV3+ pada 2 kelas (rockpocket dan washouts) (Tabel 5). Kelas kecil atau langka sulit bagi semua model: washouts/concrete corrosion (0,07–0,11), cavity (0,07–0,15), rockpocket (0,08–0,17), dan crack (0,21–0,28). YOLO11 paling bervariasi antar-seed (0,336–0,368). Gambar 3 menunjukkan prediksi pada empat citra uji pertama.

[[TABLE_PER_CLASS]]

![Gambar 3. Prediksi keempat model (seed 42, ambang bawaan) pada empat citra uji DACL10k pertama, tidak dipilih oleh penulis. Warna mengikuti legenda; jika kelas tumpang tindih, hanya satu warna yang ditampilkan.](figures/fig3_qualitative.png)

### 4.2 Ketahanan (RQ2)

Ketahanan tidak mengikuti akurasi, dan peringkatnya bergantung pada jenis gangguan (Tabel 6, Gambar 4). SegFormer memiliki rata-rata mIoU tertinggi pada Gaussian blur, noise, cahaya rendah, dan kabut serta retensi tertinggi pada noise dan kabut, tetapi UNet-EffNet mempertahankan akurasi lebih baik pada kompresi JPEG dan setara dengannya pada motion blur.

Table: Tabel 6. Retensi per gangguan: rata-rata atas tingkat keparahan 1–5 dari mIoU dibagi mIoU bersih, rata-rata tiga seed, interval bootstrap 95% dalam kurung siku. Nilai terbaik per baris dicetak tebal.

| Gangguan | SegFormer | UNet-EffNet | DeepLabV3+ | YOLO11 |
| --- | --- | --- | --- | --- |
| mIoU bersih | **0,444** | 0,419 | 0,402 | 0,352 |
| Gaussian blur | **0,54** [0,52, 0,57] | 0,50 [0,48, 0,52] | 0,26 [0,24, 0,27] | 0,36 [0,34, 0,38] |
| Motion blur | 0,49 [0,47, 0,51] | **0,54** [0,52, 0,56] | 0,30 [0,29, 0,32] | 0,32 [0,30, 0,34] |
| Noise Gaussian | **0,87** [0,85, 0,89] | 0,84 [0,82, 0,86] | 0,68 [0,66, 0,70] | 0,34 [0,31, 0,36]† |
| Cahaya rendah | **0,97** [0,96, 0,98] | 0,95 [0,94, 0,96] | 0,86 [0,84, 0,88] | 0,96 [0,94, 0,98] |
| Kompresi JPEG | 0,68 [0,66, 0,71] | **0,77** [0,75, 0,79] | 0,61 [0,59, 0,63] | 0,32 [0,30, 0,34] |
| Kabut | **0,97** [0,96, 0,98] | 0,94 [0,93, 0,95] | 0,87 [0,84, 0,89] | 0,85 [0,82, 0,88] |

† YOLO11 dilatih tanpa augmentasi noise.

![Gambar 4. mIoU terhadap tingkat keparahan gangguan (rata-rata tiga seed; pita menunjukkan interval bootstrap 95% atas citra).](figures/fig4_robustness_curves.png)

Tiga hasil memenuhi aturan klaim dan mengubah cara membaca peringkat pada citra bersih. Pertama, pada kompresi JPEG UNet-EffNet mempertahankan 0,77 dari mIoU bersihnya dibanding 0,68 untuk SegFormer (selisih 0,088, CI 95% 0,069–0,105), dan rata-rata mIoU-nya atas tingkat keparahan lebih tinggi (0,323 vs 0,303); pada kualitas 7 selisihnya 0,193 vs 0,132. Kedua, YOLO11 runtuh pada kompresi, dari 0,277 mIoU pada kualitas 50 menjadi 0,008 pada kualitas 7; hal ini tidak dapat dijelaskan oleh tidak adanya augmentasi noise. Ketiga, DeepLabV3+, yang ketiga dalam akurasi bersih, memiliki retensi terendah pada Gaussian blur (0,26, di bawah YOLO11 dengan 0,36) dan sudah kehilangan 69% mIoU-nya pada *σ* = 2.

Perbedaan lain tidak memenuhi aturan. Pada motion blur, SegFormer dan UNet-EffNet seri (selisih rata-rata mIoU −0,007, CI 95% −0,015 sampai 0,001). Retensi keduanya pada kedua jenis blur berbeda pada uji gabungan seed tetapi berganti tanda antar-seed, sehingga tidak ada klaim yang dibuat. Pada cahaya rendah, retensi YOLO11 setara dengan SegFormer dan UNet-EffNet, sedangkan DeepLabV3+ kehilangan paling banyak.

Penurunan pada blur adalah hilangnya keluaran. Dirata-ratakan atas tiga seed, laju alarm palsu DeepLabV3+ turun dari 0,116 pada citra bersih menjadi 0,024 pada *σ* = 2 dan 0,007 pada *σ* = 3, sementara SegFormer dan UNet-EffNet tetap di antara 0,07 dan 0,11: DeepLabV3+ hampir berhenti memprediksi kerusakan, bukan memprediksinya secara keliru. Uji satu tingkat sebelumnya sejalan (kernel blur 7–11: DeepLabV3+ dari 0,402 menjadi 0,165). Penurunan besar YOLO11 pada noise dikacaukan oleh augmentasi pelatihan, karena hanya model PyTorch yang melihat noise selama pelatihan, sehingga kami tidak membandingkan ketahanan terhadap noise antara kedua kelompok.

**Gangguan gabungan.** Gangguan gabungan lebih buruk daripada komponen terburuknya yang diterapkan sendiri pada 34 dari 36 kasus model–kondisi (Gambar 5). Pada cahaya rendah + noise tingkat 3, SegFormer turun menjadi 0,247 mIoU, sedangkan komponen terburuknya saja menyisakan 0,408; dengan ketiga gangguan pada tingkat 3, tidak ada model yang mempertahankan lebih dari 0,057. Dua pengecualian adalah DeepLabV3+ pada motion blur + JPEG tingkat 1–2, ketika blur saja sudah menghilangkan sebagian besar prediksinya. SegFormer dan UNet-EffNet tetap unggul atas DeepLabV3+ dan YOLO11 pada setiap kondisi gabungan. Di antara keduanya, SegFormer lebih tinggi pada cahaya rendah + noise (0,040 pada tingkat 2, CI 95% 0,028–0,052), sedangkan pada dua kombinasi yang memuat motion blur keduanya seri (selisih paling besar 0,019 dan tidak konsisten antar-seed). YOLO11 sudah kehilangan separuh mIoU-nya pada cahaya rendah + noise tingkat 1 (0,175), yang kembali mencerminkan tidak adanya augmentasi noise.

![Gambar 5. Gangguan gabungan. Atas: mIoU (garis penuh) dan mIoU komponen terburuk yang diterapkan sendiri pada tingkat keparahan yang sama (garis titik). Bawah: laju luput tanpa tumpang tindih untuk kerusakan kritis (crack, alligator crack, exposed rebars, spalling). Rata-rata tiga seed; pita menunjukkan interval bootstrap 95% atas citra.](figures/fig5_compound.png)

**Laju luput tanpa tumpang tindih.** Bahkan pada citra bersih, sebagian besar kerusakan kritis tidak tersentuh oleh prediksi apa pun (Tabel 7). SegFormer melewatkan 0,299 dari pasangan citra–kelas (CI 95% 0,268–0,332), lebih sedikit daripada semua model lain menurut aturan klaim, dibanding 0,354 untuk UNet-EffNet, 0,372 untuk DeepLabV3+, dan 0,542 untuk YOLO11. Retak dan spalling paling sering terlewat (0,33–0,43 untuk ketiga model PyTorch) dan tulangan terbuka paling jarang (0,15–0,18), sedangkan YOLO11 melewatkan 0,63 citra tulangan terbuka. Cahaya rendah dan kabut menaikkan laju luput paling banyak 0,07, tetapi blur menaikkannya tajam: pada Gaussian blur tingkat 3, DeepLabV3+ melewatkan 0,93 pasangan. Dengan kriteria yang lebih ketat, laju luput naik (SegFormer pada citra bersih 0,38 pada cakupan 10% dan 0,45 pada 25%), dan SegFormer tetap melewatkan lebih sedikit pasangan daripada semua model lain menurut aturan klaim.

Table: Tabel 7. Laju luput tanpa tumpang tindih: proporsi pasangan citra–kelas kerusakan kritis yang tidak tersentuh prediksi apa pun (lebih rendah lebih baik), pada citra bersih dan pada tingkat keparahan 3 setiap gangguan. Rata-rata tiga seed; nilai terbaik per baris dicetak tebal.

| Kondisi | SegFormer | UNet-EffNet | DeepLabV3+ | YOLO11 |
| --- | --- | --- | --- | --- |
| Bersih | **0,30** | 0,35 | 0,37 | 0,54 |
| Gaussian blur (*σ* = 3 px) | **0,73** | 0,76 | 0,93 | 0,96 |
| Motion blur (15 px) | 0,79 | **0,73** | 0,92 | 0,99 |
| Noise Gaussian (*σ* = 18) | **0,37** | 0,41 | 0,48 | 0,76† |
| Cahaya rendah (× 0,38) | **0,31** | 0,36 | 0,42 | 0,57 |
| JPEG (kualitas 20) | 0,50 | **0,46** | 0,53 | 0,94 |
| Kabut (*t* = 0,5) | **0,32** | 0,37 | 0,44 | 0,60 |

† YOLO11 dilatih tanpa augmentasi noise.

Laju luput membedakan model yang tidak dibedakan oleh mIoU. Pada motion blur + JPEG tingkat 2, SegFormer dan UNet-EffNet memiliki mIoU yang sama (0,283 dan 0,287; selisih −0,005, CI 95% −0,017 sampai 0,009), tetapi UNet-EffNet melewatkan lebih sedikit pasangan kritis (0,626 vs 0,679; selisih 0,053, CI 95% 0,030–0,076, tanda sama di semua seed walaupun kecil pada satu seed). Pada tingkat 3 selisihnya membesar menjadi 0,106 (0,785 vs 0,891). Motion blur dan JPEG tunggal menunjukkan arah yang sama (0,058 dan 0,043 pada tingkat 3), tetapi tidak konsisten antar-seed. Keunggulan ini terutama terletak pada menemukan cacat sama sekali, bukan pada menutupinya: dengan kriteria cakupan 10%, keunggulan tetap signifikan pada tingkat 2 (0,707 vs 0,735) tetapi berbalik pada satu seed, dan memenuhi aturan klaim hanya pada tingkat 3 (0,855 vs 0,923); dengan kriteria 25%, keunggulan signifikan pada tingkat 2 dan 3 tetapi tidak konsisten antar-seed. Pada cahaya rendah + noise urutannya terbalik: SegFormer melewatkan lebih sedikit pasangan daripada UNet-EffNet pada tingkat 1 dan 2 (0,324 vs 0,389, 0,402 vs 0,462), dan hal ini bertahan pada kedua kriteria yang lebih ketat.

### 4.3 Generalisasi lintas dataset (RQ3)

Peringkat DACL10k bertahan pada dataset korosi tetapi tidak pada S2DS (Tabel 8, Gambar 6).

Table: Tabel 8. IoU pada kelas padanan, dengan ambang yang disetel pada pembagian validasi DACL10k (rata-rata tiga seed). Nilai terbaik per kolom dicetak tebal.

| Model | DACL10k, 4 kelas | S2DS, 4 kelas | DACL10k, karat | Korosi, karat |
| --- | --- | --- | --- | --- |
| SegFormer | **0,450** | 0,383 | **0,516** | **0,612** |
| DeepLabV3+ | 0,412 | 0,384 | 0,482 | 0,567 |
| UNet-EffNet | 0,402 | **0,393** | 0,478 | 0,568 |
| YOLO11 | 0,344 | 0,334 | 0,411 | 0,564 |

![Gambar 6. IoU pada DACL10k dan dataset eksternal untuk kelas padanan (ambang yang disetel, rata-rata tiga seed, interval bootstrap 95%).](figures/fig6_external.png)

Pada S2DS, SegFormer, DeepLabV3+, dan UNet-EffNet seri secara statistik, dan hanya YOLO11 yang lebih rendah secara signifikan, pada kedua pengaturan ambang. Pada data korosi, SegFormer lebih baik secara signifikan daripada ketiga model lain pada kedua pengaturan. Penurunan SegFormer dari DACL10k ke S2DS (0,067) signifikan dengan ambang yang disetel; dengan ambang bawaan penurunannya 0,048 (CI 95% −0,000 sampai 0,094). Pada S2DS semua model memprediksi kerusakan lebih banyak daripada yang dilabeli: recall 0,88–0,91 tetapi presisi 0,36–0,42 (ambang yang disetel). Dengan IoU longgar urutannya sama seperti IoU standar (UNet-EffNet 0,452, DeepLabV3+ 0,433, SegFormer 0,424, YOLO11 0,375), tetapi selisihnya melebar: dengan ambang yang disetel UNet-EffNet unggul atas SegFormer (0,028, CI 95% 0,011–0,046) dan atas DeepLabV3+ (0,019, CI 95% 0,004–0,034) menurut aturan klaim, sedangkan dengan ambang bawaan tidak ada selisih di antara ketiganya yang memenuhinya. Dengan demikian keunggulan SegFormer pada DACL10k tidak muncul kembali pada penilaian S2DS mana pun. IoU antardataset tidak dapat dibandingkan langsung karena prevalensi kerusakan berbeda: karat menutupi 25% piksel pada citra korosi tetapi 2% pada DACL10k, yang sebagian menjelaskan IoU korosi yang lebih tinggi.

Ambang yang disetel tidak dapat dipindahkan. Nilainya berubah antar-seed (SegFormer 0,30, 0,15, dan 0,25; DeepLabV3+ 0,35, 0,45, dan 0,30; UNet-EffNet 0,40, 0,40, dan 0,25; YOLO11 0,15, 0,15, dan 0,25) walaupun mIoU validasi hampir datar di sekitar optimum, dan ambang ini menurunkan IoU S2DS (SegFormer 0,383 dengan ambang yang disetel vs 0,404 dengan ambang bawaan). Pada data korosi, recall naik tajam dari Fair (0,63–0,68) ke Poor (0,80–0,85) dan bertahan pada tingkat itu untuk Severe (0,79–0,84).

**Sensitivitas ambang.** Pada DACL10k dan data korosi, IoU ketiga model PyTorch hanya sedikit berubah terhadap ambang (Gambar 7): ambang bawaan 0,5 kehilangan paling banyak 0,002 IoU pada DACL10k dan 0,008 pada data korosi dibanding ambang terbaik yang dipilih dengan label uji. YOLO11 mencapai puncak pada confidence yang lebih rendah pada kedua dataset ini (0,05–0,20) dan kehilangan 0,010 pada DACL10k dan 0,035 pada data korosi pada ambang bawaannya 0,25. Pada S2DS kurva model PyTorch naik terus sampai 0,90, ujung grid: IoU 0,422–0,436 pada 0,90 dibanding 0,394–0,404 pada 0,5, dan ambang yang disetel pada DACL10k kehilangan 0,033–0,053. Hanya piksel dengan keyakinan sangat tinggi yang cocok dengan label S2DS, cocok dengan prediksi berlebih yang dicatat di atas. Ketiga model tetap berselisih paling banyak 0,025 pada setiap ambang, sehingga hasil seri pada IoU standar S2DS tidak bergantung pada ambang.

![Gambar 7. IoU terhadap ambang keputusan pada DACL10k, S2DS, dan data korosi (rata-rata tiga seed; pita menunjukkan rentang antar-seed).](figures/fig7_thresholds.png)

### 4.4 Keandalan klaim (RQ4)

Dua kesimpulan dari seed 42 saja dibalik oleh seed tambahan. Pada uji blur satu tingkat, UNet-EffNet tampak paling tahan terhadap blur (0,356), tetapi seed lainnya memberi 0,305 dan 0,323, sehingga berada di bawah SegFormer. SegFormer terbaik atau seri pada 17 kelas dengan seed 42 tetapi pada 13 kelas dengan tiga seed. Sebaliknya, selisih kecil UNet-EffNet dan DeepLabV3+ baru menjadi perbedaan yang konsisten dengan tiga seed.

**Audit kebocoran.** Tidak ada tumpang tindih geometris antara S2DS dan DACL10k yang terdeteksi dengan prosedur kami. Kecocokan terbaik dari 743 citra S2DS memiliki 4 inlier (median 3), sedangkan 37 dari 40 kontrol positif ditemukan (inlier sumber 17–400). Di dalam DACL10k, 47 dari 791 citra uji (5,9%) memiliki tetangga dari adegan yang sama di data latih (11–582 inlier, median 99), dan 39 dari 40 kontrol ditemukan (Tabel 9).

Table: Tabel 9. Dampak tumpang tindih adegan latih–uji terhadap mIoU uji DACL10k (ambang bawaan).

| Model | mIoU, semua 791 | mIoU, 744 bersih | mIoU, 47 bertetangga | Perubahan jika hanya bersih |
| --- | --- | --- | --- | --- |
| SegFormer | 0,444 | 0,437 | 0,592 | −0,007 |
| UNet-EffNet | 0,419 | 0,413 | 0,554 | −0,006 |
| DeepLabV3+ | 0,402 | 0,395 | 0,537 | −0,006 |
| YOLO11 | 0,352 | 0,346 | 0,478 | −0,006 |

Citra yang memiliki tetangga di data latih mendapat skor 0,13–0,15 mIoU lebih tinggi (CI 95% tidak memuat nol), sehingga kebocoran memang ada, tetapi hanya menaikkan skor keseluruhan sebesar 0,006–0,007, hampir sama untuk semua model, dan peringkat tidak berubah. Perubahan dihitung sebelum pembulatan; ambang yang disetel memberi kesimpulan yang sama.

### 4.5 Kecepatan

Semua model melampaui 30 frame per detik throughput model pada satu GPU L4: DeepLabV3+ 127 (7,9 ms), YOLO11 64 (15,7 ms), UNet-EffNet 50 (19,9 ms), dan SegFormer 48 (20,7 ms) (Gambar 8). Setiap putaran berada dalam 3% dari median. L4 adalah GPU pusat data, sesuai untuk pemrosesan di stasiun darat atau di cloud; pemrosesan di atas wahana dengan perangkat tertanam akan lebih lambat, walaupun urutan relatifnya mungkin tetap informatif.

![Gambar 8. Akurasi terhadap kecepatan. Batang galat menunjukkan simpangan baku atas tiga seed; garis putus-putus menandai 30 frame per detik.](figures/fig8_accuracy_speed.png)

## 5. Pembahasan

### 5.1 Apa yang disampaikan dan tidak disampaikan skor benchmark kepada pengguna

Pada DACL10k peringkatnya jelas dan stabil, tetapi hanya bertahan penuh pada satu dari dua dataset eksternal. Pada S2DS, keunggulan SegFormer sebesar 0,04–0,05 atas dua CNN pada empat kelas yang sama hilang, dan dengan penilaian longgar dan ambang yang disetel UNet-EffNet justru unggul. Salah satu penjelasan yang masuk akal adalah konvensi pelabelan: S2DS memberi satu kelas per piksel dan menggambar batas retak secara berbeda, sehingga sebagian dari apa yang dihargai DACL10k mungkin adalah kesesuaian dengan pelabelnya sendiri, bukan pengenalan kerusakan yang lebih baik, suatu bentuk bias dataset [@torralba2011]. Korosi adalah satu kelas yang khas secara visual dan pelabelannya lebih dekat dengan karat DACL10k, dan di sana peringkat bertahan.

Makna praktisnya, benchmark dapat mengenali model yang jelas lebih lemah (di sini YOLO11), tetapi tidak dapat membedakan model-model yang lebih kuat secara andal begitu sumber data berubah. Hasil DACL10k menggambarkan akurasi di dalam satu distribusi data; hanya uji eksternal yang berbicara tentang jembatan, kamera, dan pelabel baru, dan dua dataset adalah sampel kecil dari semua itu. Hasil ini sesuai dengan pengamatan bahwa perbedaan peringkat yang kecil rapuh terhadap pilihan data uji [@maierhein2018; @recht2019]. Pengguna sebaiknya menguji model-model kandidat pada sampel citra mereka sendiri.

### 5.2 Ketahanan adalah sifat tersendiri

Ketahanan bukan satu sifat tunggal, dan peringkatnya tidak sama dengan akurasi, sama dengan temuan benchmark gangguan pada segmentasi umum [@kamann2020]. DeepLabV3+ adalah model tercepat dan ketiga dalam akurasi, tetapi pada blur prediksinya hampir hilang. Kegagalan itu berupa hilangnya recall, bukan naiknya alarm palsu, sehingga penerapan yang hanya memantau positif palsu tidak akan mendeteksinya. Studi kualitas citra sudah menunjukkan bahwa blur dan kompresi merugikan jaringan dalam [@dodge2016; @lee2025]; hasil kami menambahkan bahwa kerugian itu sangat berbeda antara model dengan akurasi bersih yang mirip. Kompresi sama pentingnya untuk inspeksi drone, karena video selalu terkompresi dan rekaman yang dialirkan atau diarsipkan sering dikompresi kuat. Uji kami memakai JPEG citra diam, sehingga menunjukkan kepekaan terhadap kompresi, bukan kinerja pada codec video atau alur kerja drone tertentu. Pada JPEG, urutan SegFormer dan UNet-EffNet pada citra bersih terbalik, dan YOLO11, yang hanya 0,09 mIoU di bawah SegFormer pada citra bersih, menjadi tidak dapat dipakai pada kualitas rendah. Satu skor ketahanan akan menyembunyikan kedua hasil ini, sehingga model perlu diperiksa terhadap degradasi pada rantai pengambilan gambar dan transmisi yang direncanakan.

Dua hasil lain menunjukkan bahwa mIoU pada gangguan tunggal meremehkan risiko di lapangan. Pertama, gangguan dapat bergabung: hampir pada setiap kasus gabungan lebih buruk daripada komponen terburuknya, sehingga model yang lolos setiap uji secara terpisah masih dapat gagal pada rekaman yang gelap, bernoise, dan terkompresi sekaligus. Kedua, mIoU dan kerusakan yang terlewat dapat tidak sejalan. Pada motion blur dengan kompresi, SegFormer dan UNet-EffNet memiliki mIoU yang sama, tetapi UNet-EffNet membiarkan lebih sedikit retak, tulangan, dan spalling tidak tersentuh; selisihnya mengecil dan kurang konsisten begitu cakupan sebagian disyaratkan. Kedua jenis kesalahan memiliki biaya yang berbeda dalam inspeksi. Cacat yang terlewat tidak masuk daftar tindak lanjut dan dapat tetap tidak diperbaiki sampai siklus berikutnya, sedangkan alarm palsu menambah waktu pemeriksaan manual. mIoU mencampur keduanya dan ikut menimbang ketepatan batas, sehingga laju luput untuk kelas yang dipedulikan pemilik aset sebaiknya dilaporkan di sampingnya, bersama laju alarm palsu sebagai perkiraan beban pemeriksaan.

### 5.3 Ambang dan seed

Penyetelan ambang pada pembagian validasi sumber adalah praktik umum, tetapi di sini optimumnya bergeser hingga 0,15 antar-seed dari model yang sama sementara mIoU validasi tetap datar, dan nilai yang disetel merugikan S2DS. Kurva ambang menjelaskan hal ini: pada data sumber IoU datar dalam rentang yang lebar, sehingga optimum hasil penyetelan sulit ditentukan, sedangkan pada S2DS ambang terbaik berada di ujung grid, jauh dari semua nilai yang disetel. Ambang adalah sifat data sebesar sifat model. Karena itu kami menyarankan agar hasil dilaporkan pada ambang bawaan di samping ambang yang disetel, dan ambang ditetapkan pada sampel berlabel dari citra target, bukan dibawa dari data sumber.

Tiga seed sudah cukup untuk membalik dua kesimpulan dan mengonfirmasi satu perbedaan kecil. Ma dkk. [@ma2026] menemukan pola yang sama untuk modul yang diusulkan, dan Bouthillier dkk. [@bouthillier2021] menunjukkan bahwa variasi seed semacam ini umum pada benchmark pembelajaran mesin. Pada DACL10k, selisih satu atau dua poin mIoU dari satu kali pelatihan belum cukup untuk memeringkat dua model.

### 5.4 Kebocoran

Tumpang tindih hampir-duplikat antara set latih dan set uji merupakan sumber penggelembungan skor yang dikenal [@barz2020; @kapoor2023]. Tumpang tindih tingkat adegan di dalam DACL10k memang ada tetapi kecil untuk pembagian tingkat citra yang terstratifikasi, dan menggelembungkan semua model dengan besaran yang hampir sama. Perceptual hash, seperti yang dipakai pada [@ali2026], mendeteksi citra yang hampir identik; pemeriksaan geometris kami juga menemukan potongan dan sudut pandang berbeda dari adegan yang sama, dan kontrol positifnya memberi sensitivitas terukur (92,5–97,5%). Audit ini hanya menemukan sudut pandang yang tumpang tindih; citra dari jembatan yang sama yang menampilkan elemen berbeda masih dapat jatuh di kedua sisi pembagian. Kami menyarankan agar pembagian DACL10k di masa depan mengelompokkan citra per adegan dan, jika metadatanya tersedia, per jembatan.

### 5.5 Perbandingan dengan skor yang dipublikasikan

Skor SegFormer kami (0,444) tidak dapat dibandingkan langsung dengan baseline resmi (0,42) [@flotzinger2024], pemenang kompetisi (0,51) [@flotzinger2024w], atau DINOv2-L (49,16%) [@khan2026], karena citra uji, resolusi, dan formulasi labelnya berbeda. Hasil SegFormer-B2 dari penelitian DACL10k terkini lainnya berada di antara 0,394 dan 0,410 [@chai2026; @ma2026; @ali2026]; hasil ini berasal dari pembagian ulang atau pembagian validasi resmi, resolusi, dan loss yang berbeda, sehingga selisih 3–5 poin terhadap skor kami tidak boleh dibaca sebagai peningkatan.

### 5.6 Implikasi praktis untuk inspeksi jembatan

Pengujian ini memberi setiap model sebuah profil, bukan peringkat (Tabel 10). Tidak ada model yang terbaik pada semua dimensi, dan setiap bentuk kegagalan menunjuk pada risiko yang berbeda di lapangan.

Table: Tabel 10. Profil keempat model pada dimensi evaluasi (rata-rata tiga seed; klaim mengikuti aturan konsistensi seed).

| Dimensi | SegFormer | UNet-EffNet | DeepLabV3+ | YOLO11 |
| --- | --- | --- | --- | --- |
| Akurasi, mIoU DACL10k | 0,444 (terbaik) | 0,419 | 0,402 | 0,352 (terendah) |
| Laju luput tanpa tumpang tindih, bersih | 0,30 (paling sedikit) | 0,35 | 0,37 | 0,54 |
| Gangguan terlemah (retensi) | Motion blur (0,49) | Gaussian blur (0,50) | Gaussian blur (0,26) | JPEG dan motion blur (0,32) |
| Peringkat pertama pada | Gaussian blur, noise, cahaya rendah, kabut; cahaya rendah + noise | JPEG; luput paling sedikit pada motion blur + JPEG | Tidak ada | Tidak ada; retensi setara pada cahaya rendah |
| Eksternal, S2DS | Seri dengan tiga teratas | Seri dengan tiga teratas; unggul pada IoU longgar (ambang disetel) | Seri dengan tiga teratas | Lebih rendah |
| Eksternal, korosi | Terbaik | Di bawah SegFormer | Di bawah SegFormer | Di bawah SegFormer |
| Sensitivitas ambang | Rendah pada sumber; tinggi antardataset | Rendah pada sumber; tinggi antardataset | Rendah pada sumber; tinggi antardataset | Tinggi |
| Sebaran mIoU antar-seed (SD) | 0,003 | 0,004 | 0,005 | 0,016 |
| Kecepatan, L4 (FPS) | 48 | 50 | 127 | 64 |
| Risiko utama | Lebih banyak luput daripada UNet-EffNet pada blur dan kompresi | Akurasi bersih lebih rendah | Kerusakan terlewat pada citra blur | Runtuh pada kompresi; pelatihan tidak stabil |

Tabel 11 menerjemahkan profil tersebut ke skenario inspeksi yang umum. Setiap skenario dipasangkan dengan kondisi uji yang paling mewakili degradasi yang diperkirakan, pada tingkat keparahan 2 (motion blur 9 px, kualitas JPEG 30, intensitas × 0,5, noise *σ* = 12). Pemetaan ini adalah asumsi: tingkat keparahan sebenarnya bergantung pada kamera, wahana, dan rantai transmisi, dan perlu diukur untuk setiap proyek.

Table: Tabel 11. Skenario inspeksi, kondisi uji yang mewakilinya, dan hasilnya (rata-rata tiga seed). Model yang diunggulkan: laju luput tanpa tumpang tindih terendah atau mIoU tertinggi menurut aturan klaim.

| Skenario | Degradasi yang diperkirakan | Kondisi uji | mIoU (SF / UNet / DLV / YOLO) | Kerusakan kritis terlewat (SF / UNet / DLV / YOLO) | Model yang diunggulkan |
| --- | --- | --- | --- | --- | --- |
| Foto diam jarak dekat dengan cahaya cukup | Sedikit | Bersih | 0,44 / 0,42 / 0,40 / 0,35 | 0,30 / 0,35 / 0,37 / 0,54 | SegFormer |
| Kamera drone atau tiang di bawah lantai jembatan | Bayangan, noise sensor | Cahaya rendah + noise | 0,38 / 0,34 / 0,27 / 0,06† | 0,40 / 0,46 / 0,52 / 0,82† | SegFormer |
| Kamera kendaraan atau drone bergerak, video dialirkan | Motion blur, kompresi | Motion blur + JPEG | 0,28 / 0,29 / 0,17 / 0,09 | 0,68 / 0,63 / 0,76 / 0,95 | UNet-EffNet, lemah (mIoU sama, luput lebih sedikit; tidak konsisten pada kriteria cakupan) |
| Video drone bergerak di bawah lantai jembatan | Motion blur, bayangan, kompresi | Motion blur + cahaya rendah + JPEG | 0,21 / 0,19 / 0,11 / 0,05 | 0,76 / 0,73 / 0,83 / 0,97 | Tidak ada yang memadai; SegFormer dan UNet-EffNet seri; perbaiki pengambilan gambar |

SF = SegFormer, UNet = UNet-EffNet, DLV = DeepLabV3+, YOLO = YOLO11. † YOLO11 dilatih tanpa augmentasi noise.

Baris terakhir paling penting untuk praktik: ketika motion blur, cahaya rendah, dan kompresi bergabung pada tingkat 2 atau 3, tidak ada model dalam penelitian ini yang menemukan bahkan sepertiga kerusakan kritis, sehingga solusinya terletak pada pengambilan gambar (penerbangan lebih lambat, pencahayaan, kompresi lebih rendah), bukan pada pilihan model.

Tabel 12 meringkas penelitian ini menjadi usulan protokol yang dapat diterapkan pemilik aset atau kontraktor inspeksi sebelum menerapkan model segmentasi apa pun, termasuk model yang tidak diuji di sini. Protokol ini menetapkan apa yang diukur dan bagaimana memutuskan; batas toleransi, seperti laju luput yang dapat diterima, ditetapkan oleh pemilik aset, karena bergantung pada tujuan inspeksi dan biaya cacat yang terlewat.

Table: Tabel 12. Usulan protokol penerimaan model segmentasi kerusakan sebelum penerapan, dengan bukti dari penelitian ini untuk setiap langkah.

| Langkah | Yang diukur | Keputusan | Bukti dalam penelitian ini |
| --- | --- | --- | --- |
| 1. Daftar pendek | Akurasi benchmark dengan sedikitnya tiga seed; bootstrap berpasangan dengan aturan konsistensi seed | Keluarkan model yang jelas lebih rendah; anggap selisih kecil sebagai seri | YOLO11 lebih rendah pada DACL10k dan S2DS; tiga model teratas seri pada S2DS |
| 2. Uji tekanan rantai pengambilan gambar | mIoU dan laju luput kerusakan kritis pada gangguan yang diperkirakan di lapangan, digabung, pada tingkat keparahan terukur | Tolak model yang laju luputnya melebihi toleransi pemilik; utamakan luput lebih sedikit daripada mIoU lebih tinggi | Gabungan lebih buruk daripada komponen mana pun; SegFormer dan UNet-EffNet bertukar urutan antar-skenario |
| 3. Pemeriksaan kegagalan senyap | Laju alarm palsu bersama laju luput pada kondisi terdegradasi | Laju alarm palsu yang turun disertai luput yang naik menandakan model berhenti memprediksi | DeepLabV3+ pada blur: alarm palsu 0,116 menjadi 0,007, luput 0,37 menjadi 0,93 |
| 4. Kalibrasi ambang lokal | IoU terhadap ambang pada sampel berlabel dari citra milik pemilik | Tetapkan ambang pada sampel lokal; jangan membawanya dari data sumber | Optimum S2DS berada pada 0,90; ambang yang disetel pada DACL10k kehilangan 0,033–0,053 |
| 5. Audit pembagian dan kebocoran | Pembagian per adegan atau per jembatan; pemeriksaan tumpang tindih geometris dengan kontrol positif | Laporkan skor pada citra yang tidak tumpang tindih | 5,9% citra uji memiliki tetangga di data latih; penggelembungan di bawah 0,01 |
| 6. Throughput pada perangkat target | Laju frame menyeluruh pada perangkat penerapan | Harus memenuhi laju pengambilan gambar | Semua model melampaui 48 FPS pada L4; perangkat tertanam belum diuji |

Semua langkah dapat dijalankan dengan kode yang dirilis pada citra milik pemilik aset, dengan sampel berlabel yang kecil; pengelompokan pembagian per jembatan pada langkah 5 memerlukan metadata jembatan, dan langkah 6 harus dijalankan pada perangkat penerapan. Protokol ini diturunkan dari, dan diilustrasikan dengan, empat model dalam penelitian ini; protokol ini belum divalidasi dalam penerapan di lapangan.

### 5.7 Keterbatasan

1. Tiga seed per model; aturan klaimnya konservatif tetapi variasi seed diperkirakan dari tiga nilai, dan hasilnya tidak boleh digeneralisasi ke seed atau anggaran pelatihan lain.
2. Prapelatihan berbeda antarmodel (ADE20K, ImageNet, COCO). Khan dan Kromanis [@khan2026] menunjukkan bahwa prapelatihan sangat memengaruhi hasil DACL10k, sehingga hasil ini menggambarkan konfigurasi model sebagaimana dikemas, bukan keluarga arsitektur secara terpisah.
3. YOLO11 memakai loss dan augmentasi Ultralytics dan dilatih sebagai segmentasi instans; augmentasi noise hanya dipakai untuk model PyTorch.
4. Gangguan bersifat sintetis dan diterapkan setelah perubahan ukuran. Tiga kombinasi diuji, tetapi rekaman nyata mencampur degradasi dengan tingkat keparahan yang berubah selama penerbangan, dan codec video berbeda dari JPEG citra diam. Pemetaan skenario ke kondisi uji pada Tabel 11 adalah asumsi.
5. Citra S2DS adalah potongan dari foto yang lebih besar dan mungkin saling berkorelasi, sehingga intervalnya mungkin terlalu sempit; nama berkas yang dirilis tidak mencantumkan foto induknya, sehingga bootstrap per klaster tidak dapat dilakukan.
6. Konvensi label berbeda antardataset (satu label pada S2DS, tidak ada karat ringan pada data korosi).
7. Pembagian tingkat citra yang terstratifikasi menyisakan 5,9% citra uji dengan tetangga di data latih; Subbab 4.4 mengkuantifikasi dampaknya. Pembagian tidak dikelompokkan per jembatan, karena DACL10k tidak mencantumkan identitas jembatan, sehingga hasil DACL10k tidak mengukur kinerja pada jembatan yang belum pernah dilihat, dan bootstrap memperlakukan citra sebagai independen.
8. Laju luput tanpa tumpang tindih menghitung tumpang tindih sekecil apa pun sebagai ditemukan dan memberi bobot sama pada keempat kelas; kriteria cakupan hanyalah pemeriksaan parsial, dan tidak ada ukuran yang menilai kontinuitas retak, lebar retak, atau luas kerusakan, yang diperlukan untuk penilaian kondisi.
9. Tidak ada video lapangan yang dievaluasi, dan protokol penerimaan belum diuji dalam penerapan.

## 6. Kesimpulan

Empat model siap pakai masing-masing dilatih tiga kali pada DACL10k dan diuji pada citra terganggu serta dua dataset berlabel independen. Peringkat DACL10k stabil di dalam benchmark tetapi hanya sebagian bertahan di luar: SegFormer tetap terbaik pada data korosi tetapi seri dengan dua CNN pada S2DS. Ketahanan tidak mengikuti akurasi: pada kompresi JPEG UNet-EffNet mengungguli SegFormer dan YOLO11 gagal, sedangkan pada blur DeepLabV3+ kehilangan sebagian besar keluarannya. Gangguan gabungan lebih buruk daripada gangguan tunggal mana pun, dan ketika motion blur, cahaya rendah, dan kompresi bergabung pada tingkat 2 atau 3, tidak ada model yang menemukan bahkan sepertiga kerusakan kritis, sehingga solusinya di situ adalah pengambilan gambar yang lebih baik, bukan model lain. Pada motion blur dengan kompresi, mIoU UNet-EffNet dan SegFormer sama, tetapi UNet-EffNet membiarkan lebih sedikit kerusakan kritis tidak tersentuh. Ambang yang disetel tidak dapat dipindahkan, karena akurasi datar terhadap ambang pada data sumber dan mencapai puncak di tempat lain pada S2DS, dan satu seed sudah cukup untuk menghasilkan dua kesimpulan yang keliru. Tumpang tindih adegan di dalam pembagian DACL10k tingkat citra yang terstratifikasi menggelembungkan skor kurang dari 0,01 mIoU tanpa mengubah peringkat. Untuk inspeksi jembatan, kami mengusulkan protokol penerimaan pada Tabel 12: saring model pada benchmark dengan sedikitnya tiga seed, uji model pada degradasi gabungan dari rantai pengambilan gambar yang direncanakan dengan laju luput kerusakan kritis sebagai ukuran utama, tetapkan ambang pada sampel lokal berlabel, dan audit pembagian data terhadap tumpang tindih adegan.

## Kontribusi penulis (CRediT)

**Aris Haris Rismayana:** Konseptualisasi, Metodologi, Perangkat lunak, Investigasi, Analisis formal, Penulisan – draf awal. **Ari Sudrajat:** Validasi, Penulisan – tinjauan dan penyuntingan. **Ade Yuliana:** Kurasi data, Visualisasi. **Novita Lestari Anggreini:** Supervisi, Penulisan – tinjauan dan penyuntingan.

## Pernyataan konflik kepentingan

Para penulis menyatakan tidak memiliki kepentingan finansial atau hubungan pribadi yang dapat dianggap memengaruhi penelitian yang dilaporkan dalam makalah ini.

## Pendanaan

Penelitian ini tidak menerima hibah khusus dari lembaga pendanaan di sektor publik, komersial, maupun nirlaba.

## Ketersediaan data

Kode (termasuk skrip gangguan gabungan, kerusakan kritis yang terlewat, dan kurva ambang yang diperlukan untuk menjalankan protokol penerimaan), manifest pembagian data, metrik model terlatih, dan keluaran audit kebocoran tersedia di https://github.com/rismayana/bridge-benchmark-cv. DACL10k dan dataset kondisi korosi tersedia untuk umum dari penulisnya. S2DS tersedia dari penulisnya untuk penggunaan akademik dan tidak didistribusikan ulang.

## Pernyataan penggunaan AI generatif dan teknologi berbantuan AI dalam penyusunan naskah

Selama penyusunan karya ini, para penulis menggunakan Claude (Anthropic) untuk menyusun draf dan menyunting teks serta kode analisis. Setelah menggunakan alat ini, para penulis meninjau dan menyunting isi sesuai kebutuhan dan bertanggung jawab penuh atas isi artikel yang diterbitkan.

## Ucapan terima kasih

*Diisi: kolaborator yang menjalankan sesi pelatihan, jika tidak tercantum sebagai penulis.*

## Daftar pustaka

<!-- generated from references.json by build_docx.py -->
