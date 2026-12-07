# Panduan Lengkap Struktur Repositori & Penjelasan Per File

Dokumen ini memetakan seluruh folder dan setiap berkas di repositori **`image-text-verification` (VeritasID)** beserta peran dan sisinya dalam alur penelitian (data, pemodelan, evaluasi, laporan, maupun deployment).

---

## Ringkasan Peta Folder Utama

| Folder / Area | Sisi / Peran Utama | Ringkasan Isi |
|---|---|---|
| **Root (`/`)** | Konfigurasi Repo & Entry Point | Dokumentasi utama (`README.md`), aturan Git (`.gitignore`), serta daftar dependensi umum & training |
| **`data/`** | Sisi Data (Dataset Pipeline) | Seluruh keluaran bertahap penyusunan dataset (`01` s.d. `07`) hingga korpus final ber-fold |
| **`notebooks/`** | Sisi Eksperimen Interaktif | Seluruh notebook utama yang tersusun urut `01`–`04` (data, pilot v1, eksperimen v2, audit manusia) |
| **`src/`** | Sisi Kode Python (Core & Automation) | Modul library reusable (`src/lib/`) dan skrip otomatisasi training, artefak, & visualisasi (`src/scripts/`) |
| **`results/`** | Sisi Output & Log Eksperimen | Data mentah hasil eksperimen (CSV/JSON): ledger metrik, kurva, pemenang, audit, dan arsip v1 |
| **`reports/`** | Sisi Laporan & Visualisasi | Dokumen ringkasan hasil (`docs/`) dan seluruh gambar/grafik terkelompok urut `01`–`05` (`figures/`) |
| **`deployment/`** | Sisi Aplikasi Produksi (VeritasID) | Artefak model inferensi (`model/`), API FastAPI + scraper (`backend/`), dan antarmuka React (`frontend/`) |

---

## 1. Berkas di Root Repositori (`/`)

| Berkas | Sisi / Peran | Penjelasan |
|---|---|---|
| `README.md` | Dokumentasi Utama | Ringkasan proyek, hasil utama model, peta folder, tabel requirements, dan panduan menjalankan tiap tahap |
| `.gitignore` | Konfigurasi Git | Daftar berkas/folder besar atau sementara yang tidak ikut di-commit (`data/images/`, `*.pt`, `.venv*`, `node_modules/`, output smoke test, dll.) |
| `requirements.txt` | Dependensi Dasar | Paket Python umum untuk menjalankan pipeline dataset dan notebook dasar |
| `requirements-train.txt` | Dependensi Training | Pin versi lengkap lingkungan latih `.venv-train` (PyTorch + CUDA, Transformers, `timm`, `jupytext`, `nbclient`, `gdown`, dll.) |

---

## 2. Folder `data/` — Sisi Dataset & Korpus

Seluruh file di folder ini dihasilkan berurutan oleh `notebooks/01_data_pipeline.ipynb` dan sebagian dibaca juga oleh backend deployment untuk sampel terkurasi.

| Berkas | Sisi / Peran | Penjelasan |
|---|---|---|
| `data/01_urls.json` | Tahap 1 — Daftar URL | Daftar URL artikel Kompas yang dibekukan agar pipeline bersifat deterministik dan dapat direproduksi |
| `data/02_articles_raw.jsonl` | Tahap 2 — Parsing Mentah | Hasil scraping mentah (judul, gambar, caption, kategori) yang berfungsi sebagai cache parsing |
| `data/03_articles.jsonl` | Tahap 3 — Korpus Bersih | Artikel valid setelah penyaringan field kosong, deduplikasi path foto, dan penyisihan bahasa asing (juga dibaca backend untuk `/api/samples`) |
| `data/03b_articles_en.jsonl` | Tahap 3b — Log Filter | Daftar artikel yang dibuang karena caption berbahasa Inggris (disimpan untuk transparansi filter) |
| `data/04_images.jsonl` | Tahap 4 — Manifest Gambar | Catatan hasil unduhan gambar: URL asal, nama file hash SHA-1, dimensi, ukuran byte, dan status unduhan |
| `data/05_mc_raw.jsonl` | Tahap 5 — Generasi MC | Respons mentah LLM untuk penulisan ulang caption `miscaptioned` (juga dibaca backend untuk sampel terkurasi) |
| `data/06_pairs_no_folds.jsonl` | Tahap 6 — Pasangan 3 Kelas | Gabungan pasangan `true`, `out-of-context`, dan `miscaptioned` sebelum pembagian test set dan 5-fold |
| `data/07_pairs.jsonl` | Tahap 7 — Dataset Final | Dataset utama berisi **13.674 pasangan** dari 5.689 artikel lengkap dengan kolom `split` (`pool`/`test`) dan `fold` (0–4) tanpa kebocoran data |

---

## 3. Folder `notebooks/` — Sisi Riset & Eksperimen Interaktif

Semua notebook disatukan di satu tempat dan diberi nomor urut sesuai alur riset.

| Berkas | Sisi / Peran | Penjelasan |
|---|---|---|
| `notebooks/01_data_pipeline.ipynb` | Sisi Data Collection | Pipeline lengkap pengumpulan URL, scraping artikel, filter & dedup, pembuatan pasangan OOC & MC (LLM), pembagian fold, hingga unduh gambar |
| `notebooks/02_fusion_experiment_v1.py` | Sisi Modeling (Pilot v1 — Jupytext) | Sumber teks Python (format percent) untuk eksperimen fusion v1 yang dipakai sebagai pilot pemilihan protokol latih |
| `notebooks/02_fusion_experiment_v1.ipynb` | Sisi Modeling (Pilot v1 — Notebook) | Versi notebook hasil eksekusi dari `02_fusion_experiment_v1.py` beserta output tabel & grafiknya |
| `notebooks/03_fusion_experiment_v2.py` | Sisi Modeling (Utama v2 — Jupytext) | Sumber utama eksperimen v2 (Bab 1–13): EDA, ablasi modalitas & fusion, grid encoder, tuning, 5-fold OOF, 3-seed test 700, error analysis, dan tuning unimodal |
| `notebooks/03_fusion_experiment_v2.ipynb` | Sisi Modeling (Utama v2 — Notebook) | Versi notebook tereksekusi dari `03_fusion_experiment_v2.py` yang menyimpan seluruh output tabel, log epoch, dan grafik inline |
| `notebooks/04_audit_analysis.ipynb` | Sisi Audit Kualitas Data | Analisis audit manusia terhadap label `true` per strata (A/B/C), selang kepercayaan Clopper–Pearson, serta reliabilitas antar-penilai (Cohen's Kappa & Gwet's AC1) |

---

## 4. Folder `src/` — Sisi Kode Python Modular & Skrip Otomatisasi

Kode Python dipisahkan dari hasil eksperimen agar bersih, mudah dirawat, dan dapat di-import lintas notebook/skrip.

### 4.1 `src/lib/` — Library Inti (Core Modules)

| Berkas | Sisi / Peran | Penjelasan |
|---|---|---|
| `src/__init__.py` | Package Marker | Menandai `src/` sebagai package Python agar `from src.lib...` dan `python -m src.scripts...` berjalan |
| `src/lib/__init__.py` | Package Marker | Menandai `src/lib/` sebagai sub-package Python |
| `src/lib/data.py` | Data Loader & Preprocessing | Definisi label (`true`, `out-of-context`, `miscaptioned`), pembersihan caption, transformasi `letterbox` gambar, pembuatan cache 256px, dan PyTorch `PairDataset` |
| `src/lib/images.py` | Manajemen Arsip Gambar | Utilitas pengecekan kelengkapan gambar lokal, checksum SHA-256, serta fungsi idempoten `ensure_images()` untuk mengunduh & mengekstrak arsip gambar dari Google Drive |
| `src/lib/metrics.py` | Evaluasi & Ledger | Perhitungan metrik (`acc`, `bal_acc`, `f1_macro`, F1 per kelas, confusion matrix) serta pembacaan/penulisan `ledger.csv` dan fungsi `top2_gap` |
| `src/lib/models.py` | Arsitektur Model | Implementasi `TextEncoder` (IndoBERT/mBERT), `ImageEncoder` (CLIP/DINOv2), `CrossAttentionModel` (1 arah & 2 arah), `TextOnly`, `ImageOnly`, dan factory `build_model()` |
| `src/lib/plots.py` | Helper Visualisasi | Fungsi plotting standar (`barh`, `per_class`, `heatmap`, `band_bar`, `confusion`, `curves`) dengan palet warna seragam untuk notebook |
| `src/lib/run.py` | Manajemen Eksperimen | Dataclass `Run` (pembangkit `run_id` unik), penguncian seed deterministik (`set_seed`), serta helper worker DataLoader (`seed_worker`, `loader_generator`) |

### 4.2 `src/scripts/` — Skrip Eksekusi & Otomatisasi

| Berkas | Sisi / Peran | Penjelasan |
|---|---|---|
| `src/scripts/__init__.py` | Package Marker | Memungkinkan eksekusi skrip sebagai modul via `python -m src.scripts.<nama>` |
| `src/scripts/run_notebook.py` | Runner Notebook | Membaca sumber `.py` (default `03_fusion_experiment_v2.py`) via `jupytext`, mengeksekusinya dengan `nbclient`, dan menyimpan `.ipynb` |
| `src/scripts/build_cache.py` | Pre-processing Gambar | Menjalankan `build_cache()` secara paralel untuk membuat cache gambar letterbox 256px di `data/cache/img256/` agar training cepat |
| `src/scripts/make_image_archive.py` | Pengemasan Dataset | Membagi seluruh gambar dataset menjadi 5 berkas `.tar` beserta checksum SHA-256 dan menyimpannya ke manifest `results/main/image_archive.json` |
| `src/scripts/tune_unimodal.py` | Eksperimen Unimodal | Menjalankan grid tuning 6 kombinasi (lr × dropout), 5-fold OOF (teks), dan evaluasi 3-seed test 700 untuk baseline unimodal A1 (IndoBERT) & A2 (CLIP) |
| `src/scripts/build_artifact.py` | Pembuatan Artefak Model | Melatih ulang model pemenang (IndoBERT + CLIP, cross-attention 1 arah, 7 epoch, seed 727), mengevaluasi di test 700, lalu mengemas `model.pt`, `model_fp16.pt`, `tokenizer/`, `config.json`, dan `SHA256SUMS` |
| `src/scripts/check_artifact.py` | Verifikasi Artefak | Memuat ulang artefak `model.pt` dan `model_fp16.pt`, memverifikasi kesamaan metrik uji dengan `config.json`, serta membandingkan akurasi FP16 vs FP32 |
| `src/scripts/make_figures.py` | Generator Grafik Eksperimen | Membangun ulang 8 grafik laporan utama (`01_experiment_ladder.png` s.d. `13_confusion_matrix_percent.png`) ke `reports/figures/03_experiments/` |
| `src/scripts/make_audit_figures.py` | Generator Grafik Audit | Mengolah ekspor anotator untuk menghasilkan 4 grafik audit (`02`, `05`, `06`, `07`) ke `reports/figures/04_audit/` |
| `src/scripts/make_dataset_diagram.py` | Generator Diagram Dataset | Membuat diagram alur pipeline dataset (`02_dataset_pipeline.svg`) ke `reports/figures/01_diagrams/` |
| `src/scripts/make_research_workflow_diagram.py` | Generator Diagram Penelitian | Membuat diagram alur penelitian tahap 1–9 (`01_research_workflow.svg` & `.png`) ke `reports/figures/01_diagrams/` |

---

## 5. Folder `results/` — Sisi Output, Ledger, & Log Eksperimen

Berisi seluruh keluaran terstruktur (CSV/JSON/JSONL) tanpa dicampur dengan kode `.py` maupun gambar `.png`.

### 5.1 `results/main/` — Hasil Eksperimen Utama (v2)

| Berkas | Sisi / Peran | Penjelasan |
|---|---|---|
| `results/main/ledger.csv` | Log Utama Run | Catatan lengkap seluruh run (B0, A1, A2, F0–F5, M1–M4, T1–T6, O1–O5, Z1–Z3) beserta hyperparameter, waktu latih, jumlah parameter, dan metrik |
| `results/main/curves.csv` | Log Kurva Validasi | Riwayat skor validasi `f1_macro` per epoch untuk analisis konvergensi |
| `results/main/winner_fusion.json` | Keputusan Bab 7 | Konfigurasi strategi fusion pemenang dari tahap ablasi F0–F5 |
| `results/main/winner.json` | Keputusan Bab 8 | Konfigurasi kombinasi encoder + fusion pemenang dari grid M1–M4 |
| `results/main/confusion_test.json` | Evaluasi Test 700 | Matriks kebingungan (confusion matrix) ensemble 3 seed pada 700 data uji |
| `results/main/image_archive.json` | Manifest Arsip Gambar | Daftar 5 bagian `.tar` gambar dataset, ukuran byte, hash SHA-256, dan `drive_id` Google Drive |
| `results/main/vlm_check.jsonl` | Eksperimen Pendukung VLM | Catatan evaluasi penilaian VLM terhadap kecocokan pasangan gambar–caption |
| `results/main/environment.txt` | Reproduksibilitas | Snapshot spesifikasi hardware/software lingkungan saat eksperimen utama dijalankan |

### 5.2 `results/unimodal/` — Hasil Tuning Unimodal

| Berkas | Sisi / Peran | Penjelasan |
|---|---|---|
| `results/unimodal/ledger_unimodal.csv` | Log Tuning Unimodal | Catatan metrik tuning (U1–U6, V1–V6), OOF (P1–P5), dan final 3-seed test (W1–W3, X1–X3) untuk perbandingan setara unimodal vs fusion |

### 5.3 `results/audit/` — Data Audit Manusia

| Berkas | Sisi / Peran | Penjelasan |
|---|---|---|
| `results/audit/audit_items.json` | Daftar Item Audit | Sampel beku pasangan `true` per strata A/B/C beserta pembagian blok & penilai |
| `results/audit/audit_answers.json` | Jawaban Penilai | Rekaman penilaian (`cocok`/`tidak`/`ragu`) dari 4 penilai manusia |
| `results/audit/audit_summary.json` | Ringkasan Statistik Audit | Output olahan: presisi per strata, presisi tertimbang, CI 95%, Cohen's Kappa, Gwet's AC1, dan daftar item berselisih |

### 5.4 `results/archive_v1/` — Arsip Pilot v1

| Berkas | Sisi / Peran | Penjelasan |
|---|---|---|
| `results/archive_v1/ledger.csv` | Log Pilot v1 | Riwayat metrik eksperimen versi 1 sebelum perubahan protokol warmup + cosine |
| `results/archive_v1/winner.json` | Acuan dari Pilot v1 | Kombinasi acuan dari pilot v1 yang dipakai sebagai titik awal pengujian fusion di v2 |

---

## 6. Folder `reports/` — Sisi Laporan, Dokumentasi, & Visualisasi

### 6.1 `reports/docs/` — Dokumentasi Hasil & Catatan Riset

| Berkas | Sisi / Peran | Penjelasan |
|---|---|---|
| `reports/docs/repo_structure.md` | Peta Repositori | Dokumen ini — panduan lengkap struktur folder dan penjelasan setiap file di repositori |
| `reports/docs/main_results.md` | Laporan Hasil Utama | Snapshot angka utama yang masuk laporan: dataset, hasil fold 0, tuning, OOF 5-fold, final 3-seed, ensemble test 700, dan metrik artefak deployment |
| `reports/docs/unimodal_results.md` | Laporan Tuning Unimodal | Ringkasan perbandingan macro-F1 & pairwise test antara teks saja, gambar saja, dan fusion setelah tuning setara |
| `reports/docs/entity_check.md` | Laporan Uji Filter VLM | Analisis uji pengecekan entitas per entitas berbasis VLM (DeepSeek V4.1 Flash) dan alasan mengapa audit manusia tetap diperlukan |
| `reports/docs/night_run_log.md` | Catatan Proses Korpus | Log historis pengumpulan korpus otomatis & temuan kelemahan gerbang VLM |
| `reports/docs/handoff.md` | Panduan Kolaborasi Tim | Catatan serah terima protokol eksperimen v2, helper notebook, dan artefak yang diharapkan |

### 6.2 `reports/figures/` — Seluruh Visualisasi (Terurut `01`–`05`)

#### `01_diagrams/` — Diagram Alur Metodologi
| Berkas | Penjelasan |
|---|---|
| `01_research_workflow.png` & `.svg` | Diagram alur penelitian lengkap tahap 1–9 (dari pengumpulan dataset, EDA, eksperimen, hingga deployment) |
| `02_dataset_pipeline.png` & `.svg` | Diagram alur penyusunan dataset tahap 1–8 (dari URL Kompas hingga dataset 3 kelas ber-fold) |

#### `02_eda/` — Eksplorasi Dataset
| Berkas | Penjelasan |
|---|---|
| `01_label_distribution.png` | Grafik distribusi jumlah kelas & karakteristik panjang caption dataset |
| `02_sample_pairs.png` | Contoh visual pasangan gambar (hasil letterbox) dan caption dari tiap kelas |

#### `03_experiments/` — Grafik Eksperimen, Tuning, & Evaluasi Model
| Berkas | Penjelasan |
|---|---|
| `01_experiment_ladder.png` | Tangga perbandingan `macro-F1` menyeluruh dari baseline B0 hingga model final Z1–Z3 |
| `02_f1_per_class_progression.png` | Perkembangan skor F1 untuk masing-masing kelas (`true`, `out-of-context`, `miscaptioned`) sepanjang eksperimen |
| `03_fusion_ablation.png` | Perbandingan performa 6 strategi fusion (`F0`–`F5`: late, concat, gated, cross-attention 1 arah/2 arah) |
| `04_encoder_grid.png` | Perbandingan grid 4 kombinasi encoder teks × gambar (`M1`–`M4`: IndoBERT/mBERT × CLIP/DINOv2) |
| `05_hyperparameter_tuning_bar.png` | Grafik batang hasil tuning hyperparameter (`T1`–`T6`) dari notebook |
| `06_hyperparameter_tuning_heatmap.png` | Heatmap 2D `learning rate × dropout` untuk melihat sensitivitas hyperparameter |
| `07_oof_5fold_bar.png` | Grafik batang 5-fold Out-of-Fold (OOF) dari notebook |
| `08_oof_5fold_stability.png` | Grafik stabilitas 5-fold OOF versi laporan lengkap dengan garis rata-rata, pita ±1 SD, dan epoch terbaik |
| `09_validation_curves.png` | Kurva `macro-F1` validasi per epoch untuk tahap Fusion, Grid, Tuning, dan OOF |
| `10_training_cost_vs_f1.png` | Scatter plot trade-off waktu latih (detik) melawan performa `macro-F1` |
| `11_final_seeds_test.png` | Perbandingan stabilitas 3 seed model final (`Z1`, `Z2`, `Z3`) pada set uji 700 |
| `12_confusion_matrix_counts.png` | Confusion matrix ensemble 3-seed pada test 700 (jumlah absolut) |
| `13_confusion_matrix_percent.png` | Confusion matrix ensemble 3-seed pada test 700 (jumlah absolut + proporsi persentase per baris) |
| `14_unimodal_tuning.png` | Hasil tuning 6 kombinasi hyperparameter untuk baseline unimodal teks (A1) & gambar (A2) |
| `15_unimodal_vs_fusion.png` | Perbandingan akhir unimodal yang sudah di-tuning melawan model multimodal fusion (output skrip) |
| `16_unimodal_vs_fusion_notebook.png` | Versi grafik perbandingan unimodal vs fusion yang dihasilkan langsung oleh Bab 13 notebook |

#### `04_audit/` — Grafik Audit Manusia & Evaluasi Anotator
| Berkas | Penjelasan |
|---|---|
| `01_true_precision_by_strata.png` | Presisi label `true` per strata (A/B/C) lengkap dengan error bar selang kepercayaan 95% |
| `02_audit_ratings_by_strata.png` | Stacked bar jumlah rating (`cocok`/`ragu`/`tidak`) per strata beserta persentase kesepakatan & Gwet's AC1 |
| `03_audit_answer_distribution.png` | Sebaran jawaban audit dikelompokkan per penilai dan per strata |
| `04_inter_rater_agreement_matrix.png` | Matriks kesepakatan (3×3) antar penilai pertama dan kedua pada 30 item ganda |
| `05_rater_mc_detection.png` | Perbandingan jawaban audit dan tingkat deteksi `miscaptioned` per penilai |
| `06_test_ratings_by_class.png` | Distribusi penilaian manusia (`cocok`/`ragu`/`tidak`) untuk ketiga kelas pada set uji |
| `07_mc_detection_by_entity_type.png` | Persentase `miscaptioned` yang terdeteksi manusia berdasarkan jenis entitas yang diganti (bencana, kendaraan, bangunan, orang, alam, multi) |

#### `05_archive_v1/` — Arsip Grafik Pilot v1
| Berkas | Penjelasan |
|---|---|
| `01_label_distribution.png` | Grafik distribusi label pada pilot v1 |
| `02_sample_pairs.png` | Contoh sampel input gambar–caption pada pilot v1 |
| `03_encoder_grid.png` | Perbandingan grid encoder `M1`–`M4` pada pilot v1 |

---

## 7. Folder `deployment/` — Sisi Aplikasi Web Full-Stack (VeritasID)

### 7.1 Level Atas `deployment/`

| Berkas | Sisi / Peran | Penjelasan |
|---|---|---|
| `deployment/README.md` | Dokumentasi Ringkas | Ringkasan fitur VeritasID dan cara cepat menjalankan aplikasi |
| `deployment/how_to_deploy.md` | Panduan Deployment & Requirements | Panduan lengkap prasyarat sistem, penyiapan bobot `.pt`, 3 mode deploy (dev/terpisah/produksi), CLI inferensi, endpoint API, & troubleshooting |
| `deployment/start.ps1` | Skrip Launcher (Windows) | Skrip PowerShell sekali jalan untuk menyalakan backend FastAPI `:8000`, menunggu `/api/health`, lalu menyalakan frontend Vite `:5173` |

### 7.2 `deployment/model/` — Sisi Artefak & Engine Inferensi Model

| Berkas | Sisi / Peran | Penjelasan |
|---|---|---|
| `deployment/model/README.md` | Dokumentasi Model | Penjelasan singkat isi artefak, cara pakai CLI/Python, dan catatan teknis model 1-seed |
| `deployment/model/config.json` | Konfigurasi Artefak | Parameter arsitektur (`indobert`, `clip`, `xattn_uni`, `d=256`, `heads=4`, dll.), daftar kelas, dan metrik uji tercatat |
| `deployment/model/models.py` | Definisi Arsitektur | Definisi arsitektur model yang berdiri sendiri (standalone, tidak bergantung ke `src/lib/`) untuk inferensi produksi |
| `deployment/model/predict.py` | Engine Inferensi & CLI | Fungsi `load_model()` (otomatis fallback `model.pt` -> `model_fp16.pt`), preprocessing `letterbox`, `predict()`, serta antarmuka CLI |
| `deployment/model/SHA256SUMS` | Verifikasi Integritas | Daftar checksum SHA-256 berkas artefak model |
| `deployment/model/tokenizer/tokenizer.json` | Tokenizer IndoBERT | Vocabulary dan konfigurasi Fast Tokenizer IndoBERT |
| `deployment/model/tokenizer/tokenizer_config.json` | Konfigurasi Tokenizer | Metadata tokenizer (`max_len`, special tokens, class tokenizer) |

### 7.3 `deployment/backend/` — Sisi Server API & Web Scraper

| Berkas | Sisi / Peran | Penjelasan |
|---|---|---|
| `deployment/backend/requirements.txt` | Dependensi Backend | Daftar paket minimal untuk menjalankan FastAPI, scraper, dan inferensi PyTorch |
| `deployment/backend/app.py` | FastAPI Server | Server REST API (`/api/health`, `/api/samples`, `/api/verify/url`, `/api/verify/remote-pair`, `/api/verify/upload`, `/api/scrape/feed`), cache gambar LRU, serta penyajian statis `frontend/dist/` untuk produksi |
| `deployment/backend/scraper.py` | Scraper & Parser Berita | Scraper feed & artikel untuk **Kompas.com** (strict parser sesuai protokol riset), **Tempo.co**, dan universal parser portal Indonesia lain lengkap dengan ekstraksi tanggal terbit & loader sampel kurasi dari `data/` |

### 7.4 `deployment/frontend/` — Sisi Antarmuka Web (React + TypeScript + Tailwind)

#### Konfigurasi Build & Project
| Berkas | Penjelasan |
|---|---|
| `deployment/frontend/package.json` | Daftar dependensi frontend (`react`, `lucide-react`, `vite`, `tailwindcss`, `typescript`) dan skrip `dev`/`build`/`preview` |
| `deployment/frontend/package-lock.json` | Lockfile versi eksak seluruh paket npm agar instalasi deterministik |
| `deployment/frontend/index.html` | Dokumen HTML utama tempat aplikasi React di-mount |
| `deployment/frontend/vite.config.ts` | Konfigurasi bundler Vite dan proxy request `/api` ke backend `:8000` saat development |
| `deployment/frontend/tsconfig.json` | Konfigurasi compiler TypeScript |
| `deployment/frontend/tailwind.config.js` | Konfigurasi tema, warna, font, dan utilitas Tailwind CSS |
| `deployment/frontend/postcss.config.js` | Konfigurasi PostCSS (Tailwind + Autoprefixer) |

#### Kode Aplikasi (`deployment/frontend/src/`)
| Berkas | Sisi / Peran | Penjelasan |
|---|---|---|
| `src/main.tsx` | Entry Point React | Me-render komponen root `App` ke DOM dan memuat `index.css` |
| `src/index.css` | Styling Global | Direktif Tailwind dan variabel desain tema bergaya Apple HIG (warna background, glassmorphism, tipografi) |
| `src/types.ts` | Definisi Tipe TypeScript | Interface bersama untuk hasil verifikasi, data artikel, sampel kurasi, response feed, dan status health model |
| `src/api.ts` | API Client | Fungsi wrapper `fetch` ke seluruh endpoint backend FastAPI beserta penanganan error terstruktur |
| `src/vite-env.d.ts` | Tipe Environment Vite | Deklarasi tipe bawaan Vite (`import.meta.env`) |
| `src/App.tsx` | Halaman & State Utama | Mengatur navigasi antar mode (Inspeksi URL, Live Feed Berita, Studio Unggah Manual, Sampel Kurasi) serta status backend |
| `src/components/InspectorWorkspace.tsx` | Fitur Inspeksi Detail | Tampilan hasil verifikasi satu berita/unggahan: pratinjau foto, probabilitas 3 kelas, metadata berita, dan fitur edit caption untuk pengujian ulang |
| `src/components/LiveFeedView.tsx` | Fitur Live Scraping Feed | Antarmuka pemilihan topik/sumber (Kompas/Tempo/Semua), scraping berita terbaru, ringkasan statistik 3 kelas, filter hasil, dan daftar kartu berita terverifikasi |
| `src/components/ModelSheetModal.tsx` | Modal Informasi Model | Modal ringkasan arsitektur model, device aktif (`cpu`/`cuda`), berkas bobot, serta metrik evaluasi uji |

#### Komponen UI Dasar (`deployment/frontend/src/components/ui/`)
| Berkas | Penjelasan |
|---|---|
| `ui/index.ts` | Barrel file untuk mengekspor seluruh komponen UI dasar dari satu import |
| `ui/Badge.tsx` | Label status berwarna (mis. status `true`, `miscaptioned`, `out-of-context`, portal berita) |
| `ui/Button.tsx` | Komponen tombol dengan berbagai varian & ukuran |
| `ui/Card.tsx` | Komponen kontainer kartu elevasi |
| `ui/Input.tsx` | Komponen input teks, textarea, dan select dropdown |
| `ui/Modal.tsx` | Komponen dialog/modal overlay |
| `ui/ProgressBar.tsx` | Bilah progres probabilitas kelas dengan warna sesuai status |
| `ui/SegmentedControl.tsx` | Kontrol tab segmen bergaya Apple HIG untuk berpindah mode/filter |
| `ui/Slider.tsx` | Komponen penggeser numerik (mis. batas jumlah berita yang di-scrape) |

---

## 8. Folder & Berkas Lokal yang Sengaja Tidak Di-Commit (`.gitignore`)

Agar ukuran repositori Git tetap ringan, folder/berkas berikut dibuat atau diletakkan secara lokal dan otomatis diabaikan Git:

| Path Lokal | Fungsi |
|---|---|
| `data/images/` | 5.689+ berkas foto berita asli hasil unduhan pipeline atau ekstraksi arsip Drive |
| `data/cache/img256/` | Cache gambar letterbox 256×256 px untuk mempercepat pemuatan DataLoader saat training |
| `data/arsip/` | Arsip 5 bagian `.tar` gambar dataset untuk pemulihan cepat |
| `data/audit_exports/` | Berkas ekspor mentah dari aplikasi anotator eksternal |
| `artifacts/` | Output sementara pembuatan artefak model (`build_artifact.py`) |
| `deployment/model/model.pt` / `model_fp16.pt` | Berkas bobot PyTorch hasil training (disiapkan manual sesuai `deployment/how_to_deploy.md`) |
| `results/*/runs*/` | Checkpoint `.pt` dan prediksi `.npz` per run selama eksperimen |
| `.venv-train/`, `.venv-deploy/`, `node_modules/` | Virtual environment Python dan paket npm lokal |
| `.env` | Kunci API lokal (`OPENCODE_API_KEY`) untuk generasi caption `miscaptioned` |
