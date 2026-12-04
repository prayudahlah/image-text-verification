# image-text-verification

Verifikasi keselarasan gambar dan teks berbahasa Indonesia. Diberi satu gambar dan satu
caption, sistem menentukan apakah keduanya cocok (`true`), caption-nya salah
menggambarkan gambar (`miscaptioned`), atau gambar berasal dari konteks lain
(`out-of-context`).

## Struktur Repositori

```text
.
├── data/                        # Dataset hasil pipeline (01_urls.json .. 07_pairs.jsonl)
├── notebooks/                   # Notebook berurutan sesuai alur kerja
│   ├── 01_data_pipeline.ipynb   # Pengumpulan, pembersihan, dan pembagian dataset
│   ├── 02_fusion_experiment_v1.{py,ipynb}  # Pilot eksperimen fusion v1
│   ├── 03_fusion_experiment_v2.{py,ipynb}  # Eksperimen fusion utama v2
│   └── 04_audit_analysis.ipynb  # Analisis audit kualitas label manusia
├── src/                         # Kode Python modular & skrip otomatisasi
│   ├── lib/                     # Modul inti (data, images, metrics, models, plots, run)
│   └── scripts/                 # Runner notebook, tuning unimodal, artefak, & pembuat grafik
├── results/                     # Log metrik & keluaran eksperimen (CSV/JSON)
│   ├── main/                    # Ledger utama, kurva, pemenang, confusion matrix, manifest arsip
│   ├── unimodal/                # Ledger tuning unimodal
│   ├── audit/                   # Item, jawaban, dan ringkasan audit manusia
│   └── archive_v1/              # Arsip ledger & pemenang pilot v1
├── reports/                     # Materi laporan & seluruh visualisasi
│   ├── docs/                    # Ringkasan hasil (main_results, unimodal_results, handoff, dll.)
│   └── figures/                 # Semua grafik dalam satu tempat
│       ├── diagrams/            # Diagram alur dataset & pemodelan
│       ├── experiments/         # Grafik hasil eksperimen utama & unimodal
│       ├── audit/               # Grafik analisis audit manusia
│       └── archive_v1/          # Grafik arsip pilot v1
└── deployment/                  # Aplikasi web full-stack VeritasID
    ├── model/                   # Artefak, tokenizer, dan skrip inferensi model final
    ├── backend/                 # FastAPI server & scraper berita (Kompas & Tempo)
    ├── frontend/                # Antarmuka React + TypeScript + Tailwind CSS
    └── start.ps1                # Skrip menjalankan backend & frontend sekaligus
```

## Dataset

| Berkas | Isi |
|---|---|
| `data/01_urls.json` | daftar URL sumber |
| `data/02_articles_raw.jsonl` | hasil parsing mentah, dipakai sebagai cache |
| `data/03_articles.jsonl` | korpus setelah penyaringan |
| `data/03b_articles_en.jsonl` | artikel yang dibuang karena caption berbahasa Inggris |
| `data/04_images.jsonl` | manifest unduhan: URL, berkas, dimensi, status |
| `data/images/` | berkas gambar pasangan, tidak ikut di-commit |
| `data/05_mc_raw.jsonl` | respons mentah model untuk caption miscaptioned |
| `data/06_pairs_no_folds.jsonl` | dataset sebelum pembagian fold |
| `data/07_pairs.jsonl` | dataset final dengan kolom `fold` |

Dataset terdiri dari 5.689 pasangan `true`, 5.689 `out-of-context`, dan 2.296
`miscaptioned`, total 13.674 pasangan dari 5.689 artikel. Artikel yang memakai foto sama
digabung berdasarkan path foto, bukan URL penuh.

Split dilakukan per artikel. Artikel dengan caption identik disatukan, dan pasangan
out-of-context dibentuk di dalam fold, sehingga tidak ada gambar atau caption yang
menyeberang antara latih dan uji. Set uji berisi 700 pasangan dari 278 artikel, sisanya
dibagi lima fold.

## Menjalankan Pipeline Dataset

```bash
pip install -r requirements.txt
cp .env.example .env        # isi OPENCODE_API_KEY
jupyter lab notebooks/01_data_pipeline.ipynb
```

Notebook memanggil model hanya untuk artikel yang belum punya respons di
`data/05_mc_raw.jsonl`. Karena berkas itu ikut di repo, menjalankan ulang notebook tidak
memerlukan kunci API dan menghasilkan dataset yang sama.

## Eksperimen Fusion

Notebook pemodelan ada di `notebooks/03_fusion_experiment_v2.py` (format jupytext).
Sumbernya di-commit sebagai `.py`, lalu dibangun dan dieksekusi menjadi `.ipynb` oleh
runner. Versi pertama ada di `notebooks/02_fusion_experiment_v1.py` dan arsipnya di
`results/archive_v1/`, dipakai sebagai pilot pemilihan protokol.

```bash
uv venv --python 3.12 .venv-train
uv pip install --python .venv-train/bin/python -r requirements-train.txt
.venv-train/bin/python -m ipykernel install --user --name image-text-fusion

SMOKE=1 .venv-train/bin/python src/scripts/run_notebook.py
.venv-train/bin/python src/scripts/run_notebook.py
```

Tahap dijalankan lewat variabel lingkungan `RUN_BASELINE`, `RUN_GRID`, `RUN_FUSION`,
`RUN_TUNING`, `RUN_OOF`, dan `RUN_FINAL`. Run yang sudah ada di `results/main/ledger.csv`
dilewati, kecuali `FORCE=1`. Rincian serah terima ada di `reports/docs/handoff.md`.

Skrip pendukung lain dijalankan sebagai modul dari root repo, misalnya:

```bash
.venv-train/bin/python -m src.scripts.build_cache
.venv-train/bin/python -m src.scripts.tune_unimodal
.venv-train/bin/python -m src.scripts.make_figures
.venv-train/bin/python -m src.scripts.build_artifact
```

## Deployment Aplikasi Web (VeritasID)

Aplikasi web lengkap (FastAPI + React) ada di folder `deployment/`. Lihat panduan lengkap di
`deployment/README.md`, atau jalankan langsung lewat PowerShell:

```powershell
.\deployment\start.ps1
```

## Lisensi dan Sumber Data

Korpus diambil dari portal berita publik untuk keperluan penelitian. Teks dan gambar
tetap milik penerbit asal dan tidak didistribusikan ulang di repositori ini; yang
disimpan hanya metadata dan pasangan teks yang diperlukan untuk reproduksi.
