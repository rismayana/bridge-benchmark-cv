Saya akan menjawab secara kritis: **kalau penelitian Anda hanya membandingkan enam arsitektur deep learning pada dataset DACL10k, kontribusi ilmiahnya masih terbatas.** Itu merupakan evaluasi empiris, tetapi belum tentu menghasilkan pengetahuan baru yang signifikan.

Namun, penelitian tersebut bisa memiliki kontribusi ilmiah yang kuat apabila diarahkan untuk menjawab pertanyaan yang lebih mendasar:

**Apakah model deep learning yang memiliki performa terbaik pada benchmark kerusakan jembatan benar-benar merupakan model yang paling dapat diandalkan untuk inspeksi infrastruktur di dunia nyata?**

Ini mengubah penelitian dari sekadar kompetisi model menjadi penelitian tentang reliabilitas AI dalam inspeksi infrastruktur.

## **1. Apa sebenarnya masalah ilmiah yang ingin diselesaikan?**

Bayangkan seorang inspektur jembatan menggunakan kamera untuk memeriksa kerusakan beton.

[„Totalschaden“ über der Spree: Die Brücke mit dem 25-Meter-Riss](https://images.openai.com/static-rsc-4/ovR2yotHL67ncrw5B9JIHbm7ooNKfkJn_867Q5IoPkzqi7LutDHAC56jLaeucErNZRfvZTl9iYN0F4Fw9I8fJWUHe2HS_ANS-uzXaFzyB8Pc4m-FMGxiVrSmo-sjEjwMMRfJlxMku_dicq9eD5x7-gfW-RrWy-wIXXFO0kSlmCo?purpose=inline)

[Bridge Preservation: The What, Why & How Behind Smarter Bridge Inspections](https://images.openai.com/static-rsc-4/615nszcP8PdyEgQyxTwKhlVdFUndP9243ZaR63wmOXZ7gMQU8jzHwzEizAfoN6wNyQaHxiLOrHGdsXH61Larlkzyc2U-myl67VexJ8FxAnahn_RKIF8RKwq1unXaE4AWjzsQc7mGlYhvWYqhd5Syy5biies8WS03W7pGTrLhrB4?purpose=inline)

[JKCI - Journal of the Korea Concrete Institute](https://images.openai.com/static-rsc-4/8vC8QcTR08eS29929w4EP8z34btXQ9w_ztwyp1P92mgV11GtNXAvZvaDzCcV1Ll4pxx9LehGFyd7o4C7alHWEDXCme4ld7recpHfcS9lIgZaiAf1Cjkw2mjduT14ImzWkFsG4bsi-nHskEtIWsLp92SLeGexdfcMvde8yLe6jK4?purpose=inline)

10

Ada beberapa jenis kerusakan yang harus dikenali, misalnya retak (*crack*), pengelupasan beton (*spalling*), korosi, dan kerusakan permukaan lainnya.

Masalahnya, setiap jenis kerusakan memiliki karakteristik visual berbeda.

Crack cenderung berbentuk garis tipis dan memanjang. Spalling memiliki area yang lebih besar dan tidak beraturan. Sementara kerusakan tertentu bisa sulit dibedakan dari noda, bayangan, atau tekstur permukaan.

Model yang memperoleh mIoU tertinggi belum tentu paling baik untuk semua kategori kerusakan.

Di sinilah masalah ilmiahnya:

- Apakah arsitektur transformer lebih baik daripada CNN untuk kerusakan yang bentuknya tidak beraturan?
- Apakah model yang unggul pada kerusakan besar juga unggul pada retakan kecil?
- Apakah performa model tetap stabil ketika kondisi pencahayaan berubah?
- Apakah model yang akurat juga efisien untuk implementasi inspeksi menggunakan perangkat edge?

Pertanyaan-pertanyaan tersebut dapat menghasilkan pengetahuan yang lebih bermanfaat daripada sekadar menyatakan model A lebih baik daripada model B.

## **2. Kontribusi ilmiah yang sebenarnya bisa dihasilkan**

Saya melihat setidaknya empat kontribusi pengetahuan yang bisa digali dari DACL10k.

### **A. Pengetahuan tentang karakteristik kerusakan dan kemampuan model**

DACL10k bukan dataset biasa. Dataset ini berisi 9.920 citra hasil inspeksi jembatan nyata, dengan 13 kelas kerusakan dan 6 kelas komponen jembatan. Dataset ini dikembangkan oleh Flotzinger dkk. dan dipublikasikan pada WACV 2024.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



[dacl10k: Benchmark for Semantic Bridge Damage Segmentation | DeepAI](https://images.openai.com/static-rsc-4/aCv9dLNE_LrNiRbTprBjXdt1m4McOfo4YE1gY8PGvqygnGyse0Tvnquw9oGJaV49zsusKEIoL0GHUwoFl6d6bnhiueisBQjHEe2Tyr3ilSNa0mWUXEU7XIyPbw5ESEbkbM8o1bIcpLpwx_bm8Vz2t1Rf9iKXDQadsgLDrA3kJr4?purpose=inline)

[深度学习框架yolov8模型训练 建筑类智慧化桥梁病害数据集（锈蚀剥落风化裂缝 白霜防护设备 空洞 排水 ） 桥梁部件和缺陷多标签分割与检测数据集的训练及应用_桥梁缺陷数据集-CSDN博客](https://images.openai.com/static-rsc-4/i1X-Nd6E0CjIaEBXGZ6o6ZLhiDQzpmNQ7GIgNqmAEszxRtjQLDyca65zyx8hCnl6QYlrIi_nhCi587n8ZdX4VHOiW2wQ1d6421UrvMR6BUTAwtJNJr3cNMRWv6dc19lHQbiowBq9zoU35RbmuZyIWp_jBAvm4l3O8GpAQqidOpM?purpose=inline)

Kontribusi yang bisa Anda hasilkan adalah menjelaskan hubungan antara karakteristik visual kerusakan dengan kemampuan arsitektur deep learning.

Contohnya:

| Karakteristik kerusakan | Pertanyaan penelitian                                               |
| ----------------------- | ------------------------------------------------------------------- |
| Crack                   | Apakah model mampu mengenali objek tipis dan memanjang?             |
| Spalling                | Apakah model mampu mengenali area kerusakan tidak beraturan?        |
| Rust                    | Bagaimana model membedakan korosi dari noda permukaan?              |
| Wetspot                 | Apakah model mampu membedakan kelembapan dan weathering?            |
| Exposed Rebars          | Bagaimana model menangani kerusakan yang beririsan dengan spalling? |

Dengan demikian, penelitian Anda menghasilkan pengetahuan tentang *class-specific segmentation behavior*.

Ini lebih bermanfaat daripada hanya melaporkan bahwa SegFormer memiliki mIoU tertinggi.

### **B. Pengetahuan tentang keunggulan CNN dibandingkan Transformer**

Ini bisa menjadi kontribusi metodologis yang menarik.

Anda membandingkan enam arsitektur, termasuk SegFormer-B2, DeepLabV3+, UNet, dan YOLO segmentation.

Tetapi pertanyaan ilmiahnya bukan:

"Mana yang memiliki akurasi paling tinggi?"

Melainkan:

**"Pada karakteristik kerusakan jembatan seperti apa CNN dan Transformer menunjukkan keunggulan masing-masing?"**

Contohnya, Anda mungkin menemukan bahwa:

- Transformer lebih baik dalam mengenali kerusakan dengan konteks visual luas.
- CNN lebih baik dalam mempertahankan detail lokal tertentu.
- Model ringan lebih efisien, tetapi kehilangan detail pada kerusakan kecil.
- Model dengan receptive field lebih luas lebih baik pada objek kerusakan yang tersebar.

Ini masih hipotesis, bukan hasil yang boleh diklaim sebelum eksperimen.

Jika hasilnya didukung analisis per kelas dan pengujian statistik, Anda menghasilkan pengetahuan tentang hubungan antara arsitektur model dan karakteristik visual kerusakan infrastruktur.

### **C. Pengetahuan tentang robustness model dalam kondisi inspeksi nyata**

Ini menurut saya merupakan kontribusi paling penting.

Dataset DACL10k sendiri memiliki variasi kamera, sudut pengambilan gambar, pencahayaan, dan resolusi. Paper aslinya juga mengidentifikasi ketidakseimbangan kelas serta kesulitan membedakan kelas kerusakan yang secara visual mirip.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://openaccess.thecvf.com\&sz=32)

CVPR+1



[Brückenprüfung – eine Frage der Sicherheit - Lindschulte](https://images.openai.com/static-rsc-4/aEcn87ldXOfV_yuYy5Kl6A7CXhzGWR4y0Ut7Te7XbK34GFjUqpFM0GXIRtvUd8UcoVObGf0Crko0gcEQttJpy2slTY1qMpuWvsUtiMBPy4P4hcPeSPAFqP3d699EAvDZWFFLaIz7jgEjw98PxnMyadyLqDCfRPpdnn_Bpmsz0g0?purpose=inline)

[Lewis River Bridge - Spalling concrete (42223630094) - PICRYL - Public Domain Media Search Engine Public Domain Search](https://images.openai.com/static-rsc-4/tQWGatNQV9KAUJwXvQVp_GQm_BWI-hCSKr2WKcs9YwOniy285gAuN9emAABVUaT9N_KpEodj_6W-QaxVRsSP1xO9A8dtEMIYMhGIop-qQKIhqly28Vd2xnx6kts3o6JTf-f08kgi_SKzHQlaePuMyblxYEpFOqsu7YM5rgoFMcM?purpose=inline)

[橋梁の漏水調査](https://images.openai.com/static-rsc-4/pG7YyFrpp59FggQiT7T8pG2tNGtT5ut51JgehgitN79f4sa3KllvZLTbGLUwdM8do_Fckxijonrhy48xrO9uYQH6vRot6FOhBTUTYDgp8sMWfZJ59qfU16DzYECfc5Y_vozU6ZZQu70b0t4ZZatm3Zid_XQ2cbKOY_XEdr_b554?purpose=inline)

17

Anda bisa melakukan eksperimen untuk menjawab:

Apakah model tetap dapat mengenali kerusakan ketika kualitas citra berubah?

Misalnya dengan menguji:

- Perubahan brightness dan contrast.
- Motion blur dan defocus blur.
- Noise pada citra.
- Perubahan resolusi.
- Occlusion sebagian.

Hasilnya dapat menunjukkan model mana yang lebih tahan terhadap kondisi inspeksi yang tidak ideal.

Ini menghasilkan kontribusi yang relevan bagi penerapan computer vision dalam inspeksi infrastruktur.

### **D. Pengetahuan tentang trade-off akurasi dan efisiensi komputasi**

Ada satu hal yang sering terlupakan dalam penelitian computer vision untuk infrastruktur.

Model dengan performa tertinggi belum tentu model yang paling tepat untuk digunakan di lapangan.

Misalnya, model A memiliki mIoU lebih tinggi, tetapi membutuhkan GPU besar dan latency tinggi. Model B sedikit lebih rendah akurasinya, tetapi dapat berjalan secara real-time pada perangkat edge.

[AI橋梁診断支援システム Dr.Bridge｜定期点検を新技術で効率化](https://images.openai.com/static-rsc-4/zQrVYiyPF6GKMO88YOQc_6NERyGorSE1aix5TO_-LRXk8FpKCVraqvb6IfdcC7Y9VnVMoQZbvqd8eqGPULg75OzahL3Ks0P0tupO3ql2QkfgswvnK3fqhTixejQXYX1zhA2RJVurpZb1wu6jzxqIskLatTE31BzZHMF-3x6SWmo?purpose=inline)

[Advanced bridge visual inspection using real-time machine learning in edge devices | Advances in Bridge Engineering | Springer Nature Link](https://images.openai.com/static-rsc-4/Opv8Tz1uxayKiI9Ok79PIWuoMGNumcQkt966MFj1jcPi0iQC6dQvdf2OoYgEw8nlfQGvwbZ5YcHAcHKLLfLgqv-jBqgVeb7q9co_TigQSTtGwyTul-wYlPirQc5dmVZqHVIQQK00W3PiOdfN-4hVi7kWc0GBYd3cQMkmD9PibPE?purpose=inline)

[Advanced bridge visual inspection using real-time machine learning in edge devices | Advances in Bridge Engineering | Springer Nature Link](https://images.openai.com/static-rsc-4/Hg5YT-fVTlr_P-Rq_WMj0jjDjFymY8y8M4TyJqRvniL4Doj9GuHKo1Mx0oEr_UPaDAudvxxrMkE8O_bqspcuuNkaMb9cPCk7NK6AUC0aSFz3q9QO3cltY4g6Hu_03QkjMUd-Rh-w9dSn4CtdvNAi0j1SjVpDjlS28e3FyTdGeVA?purpose=inline)

12

Anda bisa menghasilkan analisis trade-off antara:

- mIoU dan Dice.
- Parameter model dan FLOPs.
- Inference latency.
- Memory consumption.
- FPS.
- Kebutuhan GPU atau CPU.

Kontribusinya adalah menghasilkan dasar pemilihan arsitektur untuk sistem inspeksi jembatan otomatis.

## **3. Tetapi ada masalah: DACL10k sudah memiliki paper benchmark**

Ini perlu Anda pahami.

Peneliti Flotzinger dkk. sudah menerbitkan paper *dacl10k: Benchmark for Semantic Bridge Damage Segmentation* pada WACV 2024.

Mereka bukan hanya memperkenalkan dataset, tetapi juga mengevaluasi beberapa baseline model. Mereka melaporkan performa terbaik sekitar 0,42 mIoU pada pengujian awal.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



Artinya, Anda tidak bisa mengklaim bahwa kontribusi penelitian adalah:

- Memperkenalkan benchmark DACL10k.
- Pertama kali melakukan semantic segmentation pada DACL10k.
- Pertama kali membandingkan CNN dan Transformer pada dataset tersebut.

Semua itu berisiko bertentangan dengan penelitian sebelumnya.

Bahkan, paper asli sudah mengidentifikasi beberapa masalah, seperti ketidakseimbangan kelas, kemiripan visual antarkelas, dan keterbatasan detail anotasi crack.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://openaccess.thecvf.com\&sz=32)

CVPR



**Justru keterbatasan penelitian terdahulu itulah yang bisa menjadi research gap Anda.**

## **4. Jika saya yang mengembangkan penelitian Anda**

Saya akan mengubah fokus penelitian menjadi:

Rekomendasi arah penelitian

# **Beyond Accuracy: Understanding Robustness, Class-Wise Performance, and Computational Efficiency of Deep Learning Models for Bridge Damage Segmentation**

Penelitian komparatif untuk memahami bagaimana arsitektur deep learning berperilaku terhadap karakteristik kerusakan jembatan, perubahan kondisi citra, dan keterbatasan komputasi.

Saya akan menetapkan empat pertanyaan penelitian (*Research Questions*):

| RQ  | Pertanyaan                                                                                                |
| --- | --------------------------------------------------------------------------------------------------------- |
| RQ1 | Bagaimana perbedaan performa enam arsitektur pada masing-masing kelas kerusakan?                          |
| RQ2 | Bagaimana karakteristik arsitektur memengaruhi kemampuan mendeteksi kerusakan kecil, tipis, dan kompleks? |
| RQ3 | Seberapa robust masing-masing model terhadap degradasi kualitas citra inspeksi?                           |
| RQ4 | Bagaimana trade-off akurasi, robustness, dan efisiensi komputasi?                                         |

Kemudian, saya akan menyusun eksperimen seperti ini:

**Experimental design**

1. **Baseline comparison**

   Enam arsitektur yang sudah Anda implementasikan. Samakan protokol training, preprocessing, dan evaluasi sejauh memungkinkan.
2. **Class-wise analysis**

   Evaluasi IoU, Dice, precision, recall, dan distribusi kesalahan per kelas.
3. **Robustness evaluation**

   Uji brightness, blur, noise, resolusi, dan occlusion secara terkontrol.
4. **Computational evaluation**

   Ukur parameter, FLOPs, latency, FPS, dan penggunaan memori.
5. **Statistical analysis**

   Uji apakah perbedaan performa antarmodel konsisten dan signifikan, bukan sekadar variasi satu kali training.
6. **Practical implications**

   Rumuskan rekomendasi pemilihan model berdasarkan jenis kerusakan dan kebutuhan inspeksi.

Ada dua pengamanan metodologis yang tidak boleh dilewatkan. Pertama, jika metadata memungkinkan, pisahkan data berdasarkan jembatan atau lokasi inspeksi, bukan hanya random image split, untuk mengurangi risiko kebocoran citra yang berasal dari lokasi yang sama. Kedua, uji degradasi citra harus dilaporkan sebagai eksperimen robustness sintetis, bukan diklaim sebagai validasi lapangan. Generalisasi ke jembatan lain tetap membutuhkan dataset eksternal.

## **5. Seberapa besar kontribusi ilmiahnya?**

Saya akan membedakan tiga tingkatan berikut.

| Tingkatan penelitian | Kontribusi                                                                                                                         |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Level 1              | Membandingkan enam model dan menentukan model terbaik.                                                                             |
| Level 2              | Menjelaskan keunggulan model berdasarkan karakteristik kelas kerusakan dan kondisi citra.                                          |
| Level 3              | Menghasilkan kerangka evaluasi yang menghubungkan akurasi, robustness, dan efisiensi untuk pemilihan model inspeksi infrastruktur. |

Menurut saya, Anda harus mengejar Level 3.

Level 1 saja lebih menyerupai laporan eksperimen. Level 2 sudah memberikan pengetahuan empiris. Level 3 berpotensi memberikan kontribusi metodologis yang dapat digunakan peneliti lain.

Target jurnal Q1 seperti Automation in Construction menjadi lebih masuk akal jika kontribusi tersebut benar-benar terbukti. Namun, Q1 tetap kompetitif dan tidak bisa dijamin hanya dengan menambah eksperimen.

## **6. Kesimpulan saya**

Saya ingin menekankan satu hal: **penelitian yang baik bukan selalu penelitian yang menemukan algoritma baru. Penelitian juga bisa menghasilkan pengetahuan baru dengan mengungkap mengapa, kapan, dan dalam kondisi apa suatu metode bekerja atau gagal.**

Untuk DACL10k, kontribusi yang paling menarik menurut saya adalah memahami reliabilitas model segmentasi kerusakan jembatan, bukan mencari model dengan angka mIoU tertinggi.

Dan ada satu pertanyaan yang ingin saya ajukan sebelum kita menentukan arah final:

**Apakah eksperimen enam arsitektur yang Anda lakukan saat ini hanya menghasilkan perbandingan mIoU, Dice, Precision, Recall, dan visualisasi hasil segmentasi, atau Anda juga sudah melakukan analisis per kelas kerusakan?**

Jawaban ini akan menentukan apakah manuskrip cukup dikembangkan melalui analisis tambahan atau perlu perubahan desain eksperimen yang lebih mendasar.