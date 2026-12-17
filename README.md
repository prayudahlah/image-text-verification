# image-text-verification (VeritasID)

Sistem klasifikasi keselarasan gambar dan takarir berita berbahasa Indonesia berbasis pembelajaran multimodal. Diberi satu gambar dan satu caption, model mengklasifikasikannya ke dalam tiga kelas:

* **`true`** — gambar dan caption asli dari artikel yang sama; keselarasan semantik merupakan asumsi konstruksi label.
* **`out-of-context`** — gambar dan caption masing-masing asli, tetapi dipasangkan dari berita/konteks yang berbeda.
* **`miscaptioned`** — gambar asli dengan entitas caption yang dimanipulasi; ketidaksesuaian visual merupakan tujuan konstruksi.

---

## Ringkasan Hasil Eksperimen

Evaluasi dilakukan pada set uji terpisah sebanyak **700 pasangan dari 278 artikel** (nol kebocoran foto, caption, maupun artikel antara data latih dan uji).

| Model / Tahap | Deskripsi | Macro-F1 | Pairwise (True vs MC) |
|---|---|---:|---:|
| **B0** (Majority Baseline) | Prediksi kelas mayoritas | 0,1961 | - |
| **A2** (CLIP, gambar saja — tuned) | Unimodal gambar, 3 seed di test 700 | 0,3581 | 0,0301 |
| **A1** (IndoBERT, teks saja — tuned) | Unimodal teks, 3 seed di test 700 | 0,5232 | 0,8241 |
| **OOF 5-Fold Multimodal** | IndoBERT + CLIP, cross-attention satu arah | 0,7086 ± 0,0127 | 0,8374 ± 0,0271 |
| **Final 3-Seed Multimodal** | Rata-rata 3 seed (727–729) di test 700 | 0,7204 ± 0,0037 | - |
| **Ensemble 3-Seed Multimodal** | Gabungan 3 seed di test 700 | **0,7376** | **0,8542** |
| **Artefak Deployment (1 Seed)** | IndoBERT + CLIP, x-attn 1 arah, 7 epoch, seed 727 | **0,7300** (Acc 0,7257) | **0,8403** |

Detail eksperimen tersedia pada [notebook pemodelan](notebooks/02_modelling.ipynb). B0 adalah skor validasi fold 0; hasil test dan OOF tidak boleh dianggap berasal dari split yang sama. Artefak deployment merupakan model satu seed yang dilatih terpisah dari ensemble.

## Struktur repositori

| Lokasi | Isi |
|---|---|
| [notebooks/01_data_collection.ipynb](notebooks/01_data_collection.ipynb) | Pengumpulan data, konstruksi label, split, audit historis |
| [notebooks/02_modelling.ipynb](notebooks/02_modelling.ipynb) | EDA, pemodelan, tuning, OOF, evaluasi final |
| [data/](data/) | Metadata dan dataset final |
| [src/lib/](src/lib/) | Modul Python pendukung skrip dan deployment; notebook pemodelan mandiri |
| [src/scripts/](src/scripts/) | Utilitas cache, eksperimen tambahan, visualisasi, artefak |
| [results/](results/) | Ledger, konfigurasi terpilih, audit, hasil pilot |
| [reports/figures/](reports/figures/) | Diagram, visualisasi EDA, eksperimen, dan audit |
| [deployment/](deployment/) | Aplikasi web dan inferensi model |

## Dataset

Dataset terdiri dari **13.674 pasangan** dari **5.689 artikel** berita berbahasa Indonesia:
* **`true`:** 5.689 pasangan
* **`out-of-context`:** 5.689 pasangan
* **`miscaptioned`:** 2.296 pasangan

Artikel dengan foto yang sama dideduplikasi berdasarkan path foto (`/data/photo/...`), bukan URL penuh. Pembagian data dilakukan per kelompok artikel dan caption identik disatukan, dengan pasangan `out-of-context` dibentuk di dalam masing-masing fold sehingga **nol kebocoran** gambar maupun caption antara data latih dan uji. Set uji berisi 700 pasangan dari 278 artikel, sedangkan sisanya dibagi menjadi 5 fold.

| Berkas | Isi |
|---|---|
| `data/01_urls.json` | Daftar URL sumber yang dibekukan |
| `data/02_articles_raw.jsonl` | Hasil parsing mentah (dipakai sebagai cache) |
| `data/03_articles.jsonl` | Korpus artikel bersih setelah penyaringan & deduplikasi |
| `data/03b_articles_en.jsonl` | Artikel yang disisihkan karena caption berbahasa Inggris |
| `data/04_images.jsonl` | Manifest unduhan gambar (URL, nama berkas, dimensi, status) |
| `data/images/` | Berkas gambar pasangan *(tidak di-commit ke Git)* |
| `data/05_mc_raw.jsonl` | Respons mentah LLM untuk pembuatan caption `miscaptioned` |
| `data/06_pairs_no_folds.jsonl` | Dataset 3 kelas sebelum pembagian fold |
| `data/07_pairs.jsonl` | Dataset final dengan kolom `split` dan `fold` |

---

## Panduan penggunaan

### 1. Meninjau hasil penelitian (disarankan)

Buka notebook pemodelan di GitHub atau Jupyter. Seluruh output penelitian telah disimpan. Tidak perlu mengunduh gambar, memasang model, atau melakukan training untuk membaca hasil yang tersimpan.

Output notebook yang disimpan adalah hasil penelitian asli. Gunakan salinan notebook jika ingin menjalankan Run All tanpa mengganti output yang terlihat. Artefak training ulang berada di folder terpisah `results_reproduction/`, bukan `results/` atau `reports/figures/`.

### 2. Menyiapkan dataset final

Unduh paket [VeritasID-Dataset.zip](https://drive.google.com/file/d/14BrQrOHd5sfsRAQ-FsRSIqBzZIE5joRs/view?usp=sharing) melalui Google Drive. Ekstrak ZIP di folder yang memuat notebook pemodelan, atau root repo:

```text
image-text-verification/
├── data/
│   ├── 04_images.jsonl
│   ├── 05_mc_raw.jsonl
│   ├── 07_pairs.jsonl
│   └── images/
├── notebooks/
│   └── 02_modelling.ipynb
├── DATASET_README.md
└── SHA256SUMS
```

Notebook juga dapat diletakkan langsung di samping folder `data/`. Verifikasi dataset pada Linux dari folder hasil ekstraksi:

```sh
sha256sum -c SHA256SUMS
```

Tidak perlu menjalankan notebook pengumpulan data, memakai API key, atau mengunduh ledger, prediksi NPZ, dan checkpoint lama. Dataset final memiliki SHA-256 `f9a2f709c0e405e5c2cc9ec4af1c263e86ea8ed55ac4a8e2ee14705dc6416a62`.

### 3. Menyiapkan environment pemodelan

Contoh instalasi menggunakan uv dan Python 3.12:

```sh
uv venv --python 3.12 .venv-train
uv pip install --python .venv-train/bin/python jupyterlab ipykernel torch torchvision transformers timm numpy pandas scikit-learn matplotlib pillow
.venv-train/bin/python -m jupyter lab
```

Pastikan PyTorch dan torchvision sesuai dengan perangkat serta versi CUDA jika memakai GPU. Pilih kernel dari environment tersebut. `requirements-train.txt` mencatat snapshot environment penelitian (termasuk paket spesifik CUDA) sebagai referensi versi; instalasi snapshot belum diuji pada perangkat lain. Internet diperlukan untuk mengunduh model dan tokenizer pretrained pada run pertama.

### 4. Menjalankan notebook pemodelan

Buka `notebooks/02_modelling.ipynb` dan pilih Run All. Default menjalankan seluruh tahap training dari dataset: cache gambar, baseline, tuning unimodal, pilot, ablasi fusion, grid encoder, tuning, OOF, training tiga seed, dan evaluasi ensemble. Semua kode yang diperlukan sudah ada dalam notebook.

- Hasil baru, termasuk cache, ledger, grafik, dan NPZ, disimpan ke `results_reproduction/`. Tidak membutuhkan hasil penelitian lama.
- Run yang selesai dengan konfigurasi sama dan file prediksi tersedia akan dilewati ketika notebook dilanjutkan. Untuk training baru dari nol, pindahkan folder reproduksi sebelumnya terlebih dahulu. Simpan salinan notebook agar output historis terjaga.
- Opsional: jalankan Jupyter dengan `SMOKE=1` untuk subset dan epoch kecil, output ke `results_reproduction_smoke/`. Hasil smoke bukan hasil penelitian. Gunakan `SAVE_WEIGHTS=1` sebelum training jika ingin menyimpan checkpoint model (memerlukan ruang disk tambahan).
- GPU CUDA disarankan. Training penuh lama dan hasilnya dapat berbeda dari angka eksperimen asli. Alur training ulang belum diuji end-to-end.

Notebook pengumpulan data mendokumentasikan pipeline asli. Menjalankannya ulang dapat mengubah dataset serta membutuhkan jaringan atau API; tidak diperlukan apabila paket dataset final tersedia.

### 5. Deployment

Lihat [panduan deployment](deployment/how_to_deploy.md) untuk bobot model, backend, frontend, serta konfigurasi inferensi.

## Catatan interpretasi

- F2 (gated) memperoleh macro-F1 ablasi tertinggi; F3 dipilih dengan aturan tie-break praktis 0,02.
- OOF dilakukan setelah pemilihan konfigurasi pada fold 0, bukan nested cross-validation.
- Pairwise text-only yang tinggi menunjukkan potensi bias konstruksi MC; metrik tersebut bukan bukti tunggal penggunaan informasi visual.
- Audit manusia menggunakan populasi historis 6.624 pasangan true, bukan populasi final 5.689. Hasil audit tidak boleh dianggap estimasi langsung kualitas label final; provenance masih perlu diperiksa.

## Lisensi dan Sumber Data

Korpus diambil dari portal berita publik berbahasa Indonesia untuk keperluan penelitian akademik. Hak cipta teks dan gambar tetap pada pemilik asal. Repo menyimpan metadata dan takarir; berkas gambar tidak dilacak Git. Paket dataset terpisah ditujukan untuk evaluasi akademik sesuai izin yang berlaku, bukan distribusi publik tanpa izin.
