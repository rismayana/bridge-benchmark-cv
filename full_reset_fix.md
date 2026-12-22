# Task: Full Reset & Fix — bridge-benchmark-cv

## Konteks

Sebelum training 6 model dimulai ulang dari nol, ada beberapa bug/isu yang
harus diperbaiki di codebase terlebih dahulu. Training sebelumnya
(SegFormer, UNet-EfficientNetB4, UNet-ResNet101) akan **di-reset total**
dan dimulai ulang setelah fix ini diterapkan, supaya keenam model punya
protokol training + data split yang benar-benar identik (fair benchmark).

**Konteks kolaborasi**: training dikerjakan oleh 4 orang secara paralel,
masing-masing punya notebook `.ipynb` sendiri (segformer, deeplabv3,
unet_effnet, unet_resnet — YOLOv8/v11-seg menyusul), semua mount ke Google
Drive folder proyek yang sama milik 1 akun master. Karena itu, TAHAP 4 di
bawah khusus mengaudit potensi file yang ditulis bersamaan oleh beberapa
notebook/akun sekaligus, supaya tidak ada race condition atau file saling
menimpa.

Kerjakan dalam urutan berikut — jangan lompat urutan karena tahap-tahap
berikutnya tergantung pada hasil tahap sebelumnya.

---

## TAHAP 1 — Fix `train/trainer.py`

### 1a. Fix WandB run id (root cause: run terpisah tiap resume)

`wandb.init()` saat ini dipanggil dengan `resume="allow"` tapi TANPA `id`
eksplisit, sehingga `resume` tidak pernah benar-benar aktif dan tiap
resume menghasilkan run WandB baru.

Tambahkan method baru di class `Trainer`:

```python
def _get_or_create_wandb_run_id(self) -> str:
    run_id_path = self.out_dir / "wandb_run_id.txt"
    if run_id_path.exists():
        return run_id_path.read_text().strip()
    run_id = wandb.util.generate_id()
    run_id_path.write_text(run_id)
    return run_id
```

Ubah blok WandB init di `__init__`:

```python
if self._wandb_on:
    run_id = self._get_or_create_wandb_run_id()
    wandb.init(
        project = self.config["wandb_project"],
        entity  = self.config.get("wandb_entity"),
        name    = self.config["model_name"],
        id      = run_id,          # <- WAJIB ditambahkan
        config  = self.config,
        resume  = "allow",
        dir     = str(self.out_dir),
    )
    print(f"[WandB] Dashboard: {wandb.run.url}")
```

### 1b. Fix checkpoint — simpan & restore `scheduler` dan `scaler` state

`_save_checkpoint()` saat ini hanya menyimpan `model_state` dan
`optim_state`. Scheduler dan GradScaler (AMP) tidak pernah disimpan,
menyebabkan LR offset dan instabilitas transien tiap kali resume.

Ubah `_save_checkpoint()`:

```python
def _save_checkpoint(self, epoch: int, miou: float, is_best: bool):
    state = {
        "epoch"          : epoch,
        "model_name"     : self.config["model_name"],
        "model_state"    : self.model.state_dict(),
        "optim_state"    : self.optimizer.state_dict(),
        "scheduler_state": self.scheduler.state_dict(),
        "scaler_state"   : self.scaler.state_dict(),
        "best_miou"      : miou,
        "config"         : self.config,
    }
    torch.save(state, self.out_dir / "last_checkpoint.pth")
    if is_best:
        torch.save(state, self.out_dir / "best_model.pth")
        print(f"  Best model saved! mIoU={miou:.4f}")
```

Ubah `load_checkpoint()`:

```python
def load_checkpoint(self, path: str):
    ckpt = torch.load(path, map_location=self.device)
    self.model.load_state_dict(ckpt["model_state"])
    self.optimizer.load_state_dict(ckpt["optim_state"])

    if "scheduler_state" in ckpt:
        self.scheduler.load_state_dict(ckpt["scheduler_state"])
    else:
        print("  [WARNING] Checkpoint tanpa scheduler_state — "
              "scheduler mulai dari posisi awal.")

    if "scaler_state" in ckpt:
        self.scaler.load_state_dict(ckpt["scaler_state"])
    else:
        print("  [WARNING] Checkpoint tanpa scaler_state — "
              "AMP scale factor direset ke default.")

    self.best_miou = ckpt.get("best_miou", 0.0)
    start_epoch    = ckpt.get("epoch", 0) + 1
    print(f"Checkpoint loaded: epoch={ckpt['epoch']}, mIoU={self.best_miou:.4f}")
    return start_epoch
```

### 1c. Hapus workaround "scheduler fast-forward" manual

Cari di keempat notebook (`segformer.ipynb`, `deeplabv3.ipynb`,
`unet_effnet.ipynb`, `unet_resnet.ipynb`) kode yang melakukan loop manual
`trainer.scheduler.step()` berulang setelah load checkpoint (sumber
warning `lr_scheduler.step() before optimizer.step()` dan log "Scheduler
fast-forward ke epoch N OK"). **Hapus workaround ini sepenuhnya** —
dengan fix 1b, scheduler otomatis pulih lewat `load_checkpoint()`.

---

## TAHAP 2 — Resplit Dataset (80:10:10, stratified multi-label)

### Konteks

Official test split DACL10k (`data/dacl10k/test/`, 2.010 gambar) ternyata
**tidak berlabel** (`"objects": []` di semua file JSON-nya) — split ini
didesain untuk submission ke leaderboard kompetisi, bukan evaluasi lokal.
Akibatnya evaluasi test set di semua model menghasilkan mIoU/F1 = 0.0000
(bukan bug training, murni karena tidak ada ground truth).

### Yang harus dilakukan

1. **Gabungkan** `data/dacl10k/train/` (6.935 gambar) dan
   `data/dacl10k/val/` (975 gambar) menjadi satu pool (total 7.910 gambar).
   **Jangan** ikutkan `data/dacl10k/test/` (official, tanpa label) ke
   dalam pool ini.

2. **Analisis distribusi kelas** dari anotasi JSON tiap gambar — untuk
   segmentasi ini multi-label per gambar (satu foto bisa mengandung
   beberapa dari 19 kelas sekaligus). Hitung kelas apa saja yang muncul
   di tiap gambar.

3. **Stratified split multi-label** dengan rasio **train:val:test =
   80:10:10** dari total pool (7.910 gambar):
   - Target: train ≈ 6.328, val ≈ 791, test ≈ 791.
   - Gunakan pendekatan iterative stratification untuk multi-label
     (misal library `iterstrat` / `iterative-stratification` kalau
     tersedia; cek dulu apakah bisa
     `pip install iterative-stratification --break-system-packages`).

     **Jika instalasi gagal, gunakan fallback manual berikut (bukan
     random split biasa) — algoritma greedy per-kelas:**
     1. Hitung jumlah kemunculan tiap kelas di seluruh pool (7.910
        gambar), urutkan kelas dari yang **paling langka** ke paling
        umum (kemungkinan urutan: `washouts`, `cavity`, `hollowareas`,
        `rockpocket`, `joint_tape`, `wetspot`, ... dst — verifikasi
        urutan sebenarnya dari hasil hitung, jangan asumsikan).
     2. Proses kelas dari yang paling langka dulu. Untuk tiap kelas:
        ambil semua gambar yang mengandung kelas itu dan **belum**
        di-assign ke split manapun, acak urutannya (dengan seed tetap),
        lalu alokasikan berurutan ke val (10%), test (10%), sisanya
        train (80%) dari subset gambar kelas itu — pastikan minimal 1
        gambar masuk ke val dan 1 ke test kalau jumlah total kemunculan
        kelas itu sangat sedikit (kurang dari 10 gambar), supaya kelas
        langka tidak hilang sama sekali dari salah satu split.
     3. Setelah semua kelas langka diproses, gambar yang tersisa (belum
        ter-assign, biasanya gambar dengan kelas-kelas umum saja)
        dialokasikan dengan random split biasa 80:10:10 dengan seed yang
        sama.
     4. Setelah seluruh alokasi selesai, hitung ulang distribusi kelas
        final di tiap split dan bandingkan dengan target rasio — laporkan
        deviasi signifikan (kelas yang representasinya di val/test jauh
        di bawah 10% porsi total) di `split_report.csv` sebagai catatan
        eksplisit, bukan disembunyikan.

   - Prioritaskan supaya kelas-kelas minoritas (berdasarkan observasi
     training sebelumnya: `washouts`, `wetspot`, `cavity`, `hollowareas`,
     `joint_tape`, `rockpocket` — kelas yang IoU-nya masih 0 di awal
     training) tetap punya representasi proporsional di ketiga split,
     bukan cuma random split biasa yang bisa bikin kelas langka hilang
     sama sekali dari val/test.
   - **WAJIB gunakan random seed tetap** (`random_state=42` atau
     konstanta serupa yang di-hardcode dan dicatat jelas di kode/README)
     supaya proses split ini deterministic dan bisa direproduksi persis
     sama kalau suatu saat perlu di-generate ulang atau diverifikasi
     oleh anggota tim lain.
   - **Proses split ini hanya dijalankan SEKALI oleh akun master**,
     bukan oleh masing-masing dari 4 notebook. Setelah split selesai dan
     `split_report.csv` + file manifest dihasilkan, anggap manifest
     tersebut sebagai read-only — notebook milik 3 kolaborator lain
     cukup LOAD manifest yang sudah jadi, tidak menjalankan ulang proses
     splitting.

4. **JANGAN reorganisasi fisik file gambar/JSON.** Karena folder
   `data/dacl10k/` disinkronkan live oleh Google Drive Desktop ke akun
   kolaborator lain, memindah/menyalin ~7.900 file gambar+JSON secara
   fisik berisiko memicu sync storm dan konflik di 3 akun lain yang
   sedang mount folder yang sama.

   Sebagai gantinya, **buat split berbasis manifest**: hasil split cukup
   berupa daftar `image_id` per split, disimpan sebagai file manifest
   terpisah:
   - `data/dacl10k/manifest_train.csv`
   - `data/dacl10k/manifest_val.csv`
   - `data/dacl10k/manifest_test.csv`

   masing-masing berisi minimal kolom `image_id` (dan boleh tambahan
   kolom kelas yang muncul di gambar itu, untuk memudahkan audit).

   Update `datasets/dacl10k_loader.py` supaya bisa membaca manifest ini
   dan mengambil file gambar/JSON langsung dari lokasi fisik aslinya
   (gabungan folder `train/` + `val/` lama), tanpa perlu memindah file
   apapun secara fisik di disk. Ini juga membuat proses split lebih
   mudah direproduksi/diaudit (tinggal baca 3 file CSV kecil, bukan
   bongkar struktur folder).

5. **Simpan laporan distribusi kelas** per split (jumlah gambar yang
   mengandung tiap kelas, di train/val/test) sebagai file
   `data/dacl10k/split_report.csv` atau `.json` — ini akan dipakai untuk
   bagian metodologi paper nanti, jadi harus akurat dan bisa diaudit.

6. **Official test set DACL10k (tanpa label) tetap disimpan apa adanya**
   di lokasi terpisah (misal `data/dacl10k_official_test/` — jangan
   dihapus, jangan dicampur ke split baru), untuk keperluan visualisasi
   kualitatif prediksi di paper nanti (bukan evaluasi kuantitatif).

7. **Cek dulu bagaimana config sebenarnya dikelola** sebelum mengubah
   apapun — jangan asumsikan `configs/*.yaml` dipakai. Periksa apakah
   keempat notebook (`segformer.ipynb`, `deeplabv3.ipynb`,
   `unet_effnet.ipynb`, `unet_resnet.ipynb`) benar-benar meng-import/load
   file dari `configs/`, atau apakah config (path dataset, hyperparameter,
   dll) di-hardcode langsung sebagai cell/dict Python inline di tiap
   notebook (dugaan awal: kemungkinan besar yang kedua, karena pola yang
   sama ditemukan di `eval/*.py` — file kosong tidak terpakai). Sesuaikan
   langkah update path dataset dengan kondisi nyata yang ditemukan:
   - Jika config memang di-load dari `configs/*.yaml` → update path
     dataset di file yaml tersebut.
   - Jika config di-hardcode inline di notebook (lebih mungkin) → update
     variabel path dataset langsung di cell config masing-masing dari
     keempat notebook, dan catat temuan ini di README supaya tidak
     terulang asumsi keliru di iterasi berikutnya.

---

## TAHAP 3 — Full Reset Output & Checkpoint

Setelah TAHAP 1 dan TAHAP 2 selesai dan diverifikasi, bersihkan semua
hasil training sebelumnya supaya keenam model benar-benar mulai dari nol
dengan kondisi yang identik:

1. **Pindahkan (bukan hapus langsung)** isi folder
   `outputs/<model_name>/` untuk SEMUA model (`segformer`, `deeplabv3`,
   `unet_effnet`, `unet_resnet`, `yolov8seg`, `yolov11seg` — sesuaikan
   nama persis dengan yang dipakai di `configs/`) ke folder arsip
   `outputs_archive/<model_name>_<timestamp>/`, mencakup:
   - `last_checkpoint.pth`
   - `best_model.pth`
   - `training_log.csv`
   - `wandb_run_id.txt` (kalau sudah sempat dibuat sebelumnya — harus
     digenerate ulang karena ini training baru, bukan resume dari yang
     lama)
   - file/folder lain hasil training sebelumnya (log, figure sementara,
     dll.)

   Alasan tidak dihapus langsung: checkpoint berukuran besar dan proses
   training makan waktu lama (jam/hari), jadi arsip ini jadi jaring
   pengaman kalau ternyata perlu dibandingkan atau di-recover, meskipun
   Google Drive punya trash/version history sendiri. Setelah training
   ulang keenam model selesai dan hasilnya diverifikasi valid, folder
   `outputs_archive/` boleh dihapus manual oleh master.
2. **Jangan hapus** folder `outputs/` itu sendiri, cukup kosongkan
   isinya (atau hapus lalu buat ulang foldernya) — pastikan
   `Trainer.__init__` tetap bisa `mkdir(parents=True, exist_ok=True)`
   tanpa error.
3. Konfirmasi di WandB dashboard: run-run lama (termasuk 3 run
   `segformer` yang fragmented dan run `unet_resnet`/`unet_effnet` yang
   crashed) **dibiarkan ada di WandB sebagai histori** (tidak perlu
   dihapus dari WandB, cukup diberi tag/note manual seperti
   "deprecated — pre-fix run" kalau memungkinkan lewat API), karena
   `wandb_run_id.txt` yang baru akan otomatis membuat run WandB baru
   yang bersih untuk training ulang ini.

---

## TAHAP 4 — Audit Shared-Write Files (khusus untuk kolaborasi 4 akun)

### Konteks

Karena 4 notebook (`segformer.ipynb`, `deeplabv3.ipynb`,
`unet_effnet.ipynb`, `unet_resnet.ipynb` — YOLOv8/v11-seg menyusul di
notebook terpisah) dijalankan oleh 4 akun berbeda secara paralel, mount ke
Google Drive folder proyek yang sama, perlu dipastikan tidak ada file yang
ditulis (write/append/overwrite) oleh lebih dari satu notebook di waktu
yang berdekatan — ini bisa menyebabkan file saling menimpa, corrupt, atau
race condition.

Per-model file (`outputs/<model_name>/last_checkpoint.pth`,
`best_model.pth`, `training_log.csv`, `wandb_run_id.txt`) **sudah aman**
karena masing-masing di folder terpisah per model — tidak perlu diubah.

**PENTING — sudah dikonfirmasi lewat pemeriksaan langsung ke repo:**
`eval/compare_models.py`, `eval/robustness.py`, dan `eval/visualize.py`
adalah **file kosong** dan **tidak pernah di-import** oleh notebook
manapun. Bug race-condition yang sebenarnya bukan di file-file ini.

**Sumber bug yang sebenarnya**: masing-masing dari keempat `.ipynb`
memiliki **cell pandas inline** (bukan memanggil script `eval/*.py`) yang
menulis ke file gabungan `benchmark_complete.csv` secara langsung. Karena
keempat notebook berjalan paralel dari 4 akun berbeda, cell ini berisiko
saling menimpa satu sama lain saat write ke file yang sama secara
bersamaan.

### Yang harus diperiksa dan diperbaiki

1. **Buka keempat notebook** (`segformer.ipynb`, `deeplabv3.ipynb`,
   `unet_effnet.ipynb`, `unet_resnet.ipynb`) dan cari cell yang menulis
   ke `benchmark_complete.csv` (biasanya lewat `pandas`, misal
   `df.to_csv(...)` dengan mode append, atau baca-modifikasi-tulis ulang
   file yang sama). Cell semacam ini kemungkinan ada di bagian akhir
   notebook, setelah evaluasi model selesai.

2. **Ganti cell tersebut di keempat notebook** supaya masing-masing
   HANYA menulis ke file ringkasan milik model itu sendiri:
   `outputs/<model_name>/final_summary.json` (atau `.csv`), berisi
   metrik akhir (best val mIoU, per-class IoU, waktu training, jumlah
   epoch, config yang dipakai, dll). **Hapus** logic apapun di keempat
   notebook yang menulis langsung ke `benchmark_complete.csv` atau file
   gabungan lintas model lainnya.

3. **Cek juga** apakah ada cell serupa yang menulis ke file gabungan lain
   selain `benchmark_complete.csv` (misal untuk robustness test atau
   visualisasi prediksi) — telusuri seluruh isi keempat notebook, jangan
   hanya cari 1 pola nama file spesifik.

4. **Buat script baru**: `eval/merge_results.py` (isi file kosong yang
   sudah ada, atau buat baru jika lebih sesuai) — dijalankan **manual,
   satu kali, oleh akun master saja**, setelah SEMUA model selesai
   training + evaluasi. Script ini membaca seluruh
   `outputs/<model_name>/final_summary.json` dari keenam folder model,
   lalu menggabungkannya menjadi satu tabel final
   (`outputs/results/benchmark_summary.csv`) untuk keperluan paper. Tidak
   ada notebook individual yang boleh memanggil script ini secara
   otomatis di akhir eksekusinya sendiri.

5. **Cek config inline di keempat notebook** — sama seperti temuan bahwa
   `eval/*.py` ternyata file kosong tak terpakai, **jangan asumsikan**
   `configs/base.yaml` benar-benar di-load oleh notebook manapun.
   Verifikasi dulu: apakah ada notebook yang benar-benar meng-import
   `configs/*.yaml`, atau apakah hyperparameter/path (`lr`, `batch_size`,
   `epochs`, path dataset, dll) di-hardcode langsung sebagai dict/variabel
   Python di cell config masing-masing notebook.
   - Jika ternyata config di-hardcode inline (dugaan awal berdasarkan pola
     yang sama di `eval/*.py`): pastikan tidak ada 2 notebook yang secara
     tidak sengaja membaca-menulis file config bersama yang sama saat
     runtime (misal kalau ada 1 file `.py`/`.json` config yang di-`import`
     beberapa notebook dan salah satu sempat menimpanya). Jika memang
     murni inline dict per notebook tanpa file bersama, poin ini otomatis
     aman — cukup dicatat sebagai temuan verifikasi, tidak perlu
     perubahan kode.
   - Jika ternyata `configs/*.yaml` memang dipakai: pastikan tidak ada
     notebook yang memodifikasinya langsung saat runtime; arahkan supaya
     tiap model pakai file yaml spesifik miliknya sendiri
     (`configs/segformer.yaml`, dst), bukan edit `base.yaml` bersama.

6. **Dataset manifest** (`manifest_train.csv`, `manifest_val.csv`,
   `manifest_test.csv` hasil TAHAP 2) — pastikan tidak ada cell di
   notebook manapun (selain proses split awal yang dijalankan master)
   yang menulis ulang ke file-file ini. Notebook kolaborator hanya
   membaca (read-only) dari sini.

### Catatan tambahan (bukan untuk dieksekusi Claude Code, sekadar dicatat di README)

- Setiap notebook sebaiknya disimpan sebagai file `.ipynb` terpisah milik
  masing-masing kolaborator (sudah dilakukan), bukan 1 file yang diedit
  bersama — supaya autosave Colab tidak konflik dengan Google Drive
  Desktop sync maupun dengan sesama kolaborator.
- Satu model = satu penanggung jawab dari awal sampai selesai (termasuk
  semua sesi resume-nya), supaya `wandb_run_id.txt` dan resume checkpoint
  tidak diakses/dilanjutkan oleh akun WandB yang berbeda-beda untuk model
  yang sama.

---

## Verifikasi Akhir (Definition of Done)

- [ ] `trainer.py`: WandB `id` + `resume="allow"` berfungsi, tervalidasi
      dengan test resume singkat (2-3 epoch, restart, resume) — training
      lanjut di run WandB yang SAMA, tanpa warning scheduler.
- [ ] `trainer.py`: checkpoint menyimpan & me-restore `scheduler_state`
      dan `scaler_state`; LR setelah resume melanjutkan smooth tanpa
      loncatan.
- [ ] Workaround manual scheduler fast-forward sudah dihapus dari kedua
      notebook.
- [ ] Dataset sudah displit ulang 80:10:10 dari gabungan train+val lama
      (total 7.910 gambar), stratified multi-label, seed tetap
      (`random_state=42`), dituangkan sebagai manifest
      (`manifest_train.csv`, `manifest_val.csv`, `manifest_test.csv`) —
      TANPA reorganisasi fisik file gambar/JSON.
- [ ] `split_report.csv` dihasilkan dan bisa diaudit (distribusi kelas
      per split). Jika fallback manual (greedy per-kelas) yang dipakai
      karena `iterative-stratification` gagal diinstall, laporkan juga
      deviasi representasi kelas langka di val/test dibanding target
      proporsional.
- [ ] Official DACL10k test set (tanpa label) tetap tersimpan terpisah,
      tidak tercampur ke manifest baru.
- [ ] `datasets/dacl10k_loader.py` sudah bisa membaca manifest baru dan
      mengambil file dari lokasi fisik aslinya tanpa perlu file
      dipindah.
- [ ] Folder `outputs/<model_name>/` untuk keenam model sudah
      dipindahkan ke `outputs_archive/<model_name>_<timestamp>/`
      (bukan dihapus), lalu folder `outputs/<model_name>/` dikosongkan
      untuk training baru.
- [ ] Cell pandas inline di keempat notebook (`segformer.ipynb`,
      `deeplabv3.ipynb`, `unet_effnet.ipynb`, `unet_resnet.ipynb`) yang
      menulis ke `benchmark_complete.csv` sudah diganti — masing-masing
      hanya menulis `outputs/<model_name>/final_summary.json` sendiri.
- [ ] Script `eval/merge_results.py` sudah diisi/dibuat, tervalidasi bisa
      membaca seluruh `final_summary.json` per model dan menggabungkan
      jadi satu `outputs/results/benchmark_summary.csv` saat dijalankan
      manual oleh master.
- [ ] Dipastikan tidak ada notebook yang menulis langsung ke file
      manifest split atau `benchmark_complete.csv` — semua write
      bersifat per-model/per-file terisolasi.
- [ ] Cara config sebenarnya dikelola (yaml vs hardcode inline di
      notebook) sudah diverifikasi langsung ke source, bukan diasumsikan
      — perubahan path dataset disesuaikan dengan temuan nyata tersebut.
- [ ] Jalankan smoke test 1-2 epoch untuk 1 model (misal `deeplabv3`)
      end-to-end dengan manifest baru untuk memastikan tidak ada error
      sebelum training penuh 50 epoch dimulai untuk keenam model.