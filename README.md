# image-text-verification (VeritasID)

Sistem verifikasi keselarasan gambar dan teks berita berbahasa Indonesia berbasis **Multimodal Deep Learning**. Diberi satu gambar dan satu caption, model mengklasifikasikannya ke dalam tiga kelas:

* **`true`** — gambar dan caption selaras serta berasal dari peristiwa yang sama.
* **`out-of-context`** — gambar dan caption masing-masing asli, tetapi dipasangkan dari berita/konteks yang berbeda.
* **`miscaptioned`** — gambar asli, tetapi entitas penting pada caption telah diubah sehingga tidak lagi sesuai dengan gambar.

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

Laporan lengkap angka, ablasi, tuning, audit manusia, dan peta isi repo tersedia di:
* [`reports/docs/repo_structure.md`](reports/docs/repo_structure.md) *(penjelasan lengkap setiap folder & per file)*
* [`reports/docs/main_results.md`](reports/docs/main_results.md)
* [`reports/docs/unimodal_results.md`](reports/docs/unimodal_results.md)
* [`reports/docs/entity_check.md`](reports/docs/entity_check.md)
* [`reports/docs/handoff.md`](reports/docs/handoff.md)

---

## Struktur Repositori

```text
image-text-verification/
├── data/                                    # Dataset hasil pipeline (01_urls.json .. 07_pairs.jsonl)
├── notebooks/                               # Seluruh notebook berurutan sesuai alur riset
│   ├── 01_data_pipeline.ipynb               # Pengumpulan, pembersihan, pembuatan MC/OOC, & split fold
│   ├── 02_fusion_experiment_v1.{py,ipynb}   # Pilot eksperimen fusion v1 (pemilihan protokol)
│   ├── 03_fusion_experiment_v2.{py,ipynb}   # Eksperimen utama v2 (ablasi, grid, tuning, OOF, test, unimodal)
│   └── 04_audit_analysis.ipynb              # Analisis audit kualitas label oleh penilai manusia
├── src/                                     # Kode Python modular & skrip otomatisasi
│   ├── lib/                                 # Modul inti: data, images, metrics, models, plots, run
│   └── scripts/                             # Runner notebook, cache, arsip, tuning, artefak, & grafik
├── results/                                 # Log metrik & output eksperimen (CSV/JSON)
│   ├── main/                                # Ledger utama, kurva, winner*, confusion_test, image_archive
│   ├── unimodal/                            # Ledger eksperimen tuning unimodal
│   ├── audit/                               # Data item, jawaban, dan ringkasan audit manusia
│   └── archive_v1/                          # Arsip ledger & pemenang pilot v1
├── reports/                                 # Materi laporan & seluruh visualisasi dalam satu tempat
│   ├── docs/                                # Peta repo (`repo_structure.md`) & catatan hasil (`main_results`, `unimodal_results`, dll.)
│   └── figures/                             # Seluruh gambar/grafik terkelompok & berurutan (01–05)
│       ├── 01_diagrams/                     # Diagram alur penelitian & pipeline dataset (.png, .svg)
│       ├── 02_eda/                          # Distribusi label & sampel pasangan input
│       ├── 03_experiments/                  # Grafik ablasi, grid, tuning, OOF, test, & unimodal
│       ├── 04_audit/                        # Seluruh grafik audit manusia & evaluasi anotator
│       └── 05_archive_v1/                   # Arsip grafik pilot v1
├── deployment/                              # Aplikasi web full-stack VeritasID
│   ├── model/                               # Artefak model final, tokenizer, & skrip inferensi
│   ├── backend/                             # FastAPI server, engine inferensi, & scraper Kompas/Tempo
│   ├── frontend/                            # Antarmuka web React + TypeScript + Tailwind CSS
│   ├── start.ps1                            # Skrip menjalankan backend & frontend sekaligus (Windows)
│   ├── how_to_deploy.md                     # Panduan lengkap deployment, requirements, & API
│   └── README.md                            # Ringkasan cepat deployment
├── README.md
├── requirements.txt                         # Dependensi umum pipeline dataset & notebook dasar
└── requirements-train.txt                   # Pin dependensi lengkap environment training (.venv-train)
```

---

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

## Requirements & Setup Environment

Repositori menyediakan berkas dependensi terpisah sesuai kebutuhan:

| Kebutuhan | Berkas Requirements | Perintah Instalasi Singkat |
|---|---|---|
| **Pipeline Dataset & Notebook Dasar** | `requirements.txt` | `pip install -r requirements.txt` |
| **Training & Eksperimen Penuh** | `requirements-train.txt` | `uv venv --python 3.12 .venv-train && uv pip install --python .venv-train/bin/python -r requirements-train.txt` |
| **Deployment — Backend API** | `deployment/backend/requirements.txt` | `pip install -r deployment/backend/requirements.txt` |
| **Deployment — Frontend Web** | `deployment/frontend/package.json` | `cd deployment/frontend && npm install` |

Detail lengkap prasyarat hardware/software, penyiapan bobot `.pt`, mode produksi, dan endpoint API dapat dibaca di **[`deployment/how_to_deploy.md`](deployment/how_to_deploy.md)**.

---

## Panduan Menjalankan

### 1. Pipeline Dataset
```bash
pip install -r requirements.txt
# Opsional: buat berkas .env berisi OPENCODE_API_KEY jika ingin generate caption MC baru
jupyter lab notebooks/01_data_pipeline.ipynb
```
* Notebook hanya memanggil LLM untuk artikel yang belum memiliki respons di `data/05_mc_raw.jsonl`. Karena berkas tersebut sudah ikut di repositori, menjalankan ulang notebook tidak membutuhkan kunci API dan menghasilkan dataset yang identik.
* Daftar URL dibekukan di `data/01_urls.json`; ubah `RECOLLECT = True` hanya jika ingin mengumpulkan ulang korpus baru.

### 2. Eksperimen Pemodelan & Reproduksi
Siapkan environment training (`.venv-train`) dan daftarkan kernel Jupyter:
```bash
uv venv --python 3.12 .venv-train
uv pip install --python .venv-train/bin/python -r requirements-train.txt
.venv-train/bin/python -m ipykernel install --user --name image-text-fusion
```

Unduh arsip gambar dataset (otomatis dipanggil pada Bab 3 `notebooks/03_fusion_experiment_v2.ipynb` dari manifest `results/main/image_archive.json`), lalu bangun cache gambar sekali:
```bash
.venv-train/bin/python -m src.scripts.build_cache
```

Jalankan notebook eksperimen utama (`notebooks/03_fusion_experiment_v2.py` -> `.ipynb`):
```bash
# Uji cepat (smoke test)
SMOKE=1 .venv-train/bin/python src/scripts/run_notebook.py

# Eksekusi penuh
.venv-train/bin/python src/scripts/run_notebook.py
```
Tahap eksperimen dikendalikan lewat variabel lingkungan `RUN_BASELINE`, `RUN_FUSION`, `RUN_GRID`, `RUN_TUNING`, `RUN_OOF`, dan `RUN_FINAL`. Run yang sudah tercatat di `results/main/ledger.csv` otomatis dilewati kecuali `FORCE=1`.

#### Skrip Utilitas (`src/scripts/`)
Semua skrip yang mengimpor `src.lib` dijalankan sebagai modul dari root repositori:
```bash
.venv-train/bin/python -m src.scripts.build_cache          # Cache gambar letterbox 256px
.venv-train/bin/python -m src.scripts.make_image_archive   # Kemas arsip gambar menjadi 5 bagian tar
.venv-train/bin/python -m src.scripts.tune_unimodal        # Tuning unimodal A1 (teks) & A2 (gambar)
.venv-train/bin/python -m src.scripts.build_artifact       # Latih & paketkan artefak model final
.venv-train/bin/python -m src.scripts.check_artifact       # Verifikasi metrik artefak fp32 & fp16
.venv-train/bin/python src/scripts/make_figures.py         # Bangun ulang grafik eksperimen
.venv-train/bin/python src/scripts/make_audit_figures.py   # Bangun ulang grafik audit
.venv-train/bin/python src/scripts/make_dataset_diagram.py            # Bangun diagram alur dataset
.venv-train/bin/python src/scripts/make_research_workflow_diagram.py  # Bangun diagram alur penelitian
```

### 3. Deployment Aplikasi Web (VeritasID)
Pastikan bobot model (`model_fp16.pt` atau `model.pt`) sudah ditempatkan di `deployment/model/`, lalu instal dependensi backend & frontend.

**Quickstart Windows (PowerShell):**
```powershell
.\deployment\start.ps1
```
Untuk panduan lengkap instalasi, mode terpisah, build produksi single-server, inferensi CLI, dan daftar endpoint API, lihat **[`deployment/how_to_deploy.md`](deployment/how_to_deploy.md)**.

---

## Lisensi dan Sumber Data

Korpus diambil dari portal berita publik berbahasa Indonesia untuk keperluan penelitian akademik. Hak cipta teks dan gambar tetap milik penerbit asal dan tidak didistribusikan ulang di repositori ini; yang disimpan hanya metadata dan pasangan teks yang diperlukan untuk reproduksi eksperimen.
