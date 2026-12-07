# VeritasID — Deployment Verifikasi Gambar & Caption Berita

Aplikasi *full-stack* untuk men-*scrape* berita berbahasa Indonesia beserta tanggal terbitnya dan memeriksa keselarasan gambar utama dengan caption menggunakan artefak model di `deployment/model/` (**IndoBERT + CLIP ViT-B/16 Cross-Attention**).

> Untuk panduan lengkap instalasi, daftar requirements, penyiapan bobot `.pt`, mode produksi, endpoint API, dan troubleshooting, lihat **[`how_to_deploy.md`](how_to_deploy.md)**.

## Struktur

```
deployment/
├── model/          # Artefak model final (config.json, model_fp16.pt, tokenizer/)
├── backend/        # FastAPI server, engine inferensi 3 kelas, & scraper berita
├── frontend/       # Aplikasi React + TypeScript + Tailwind CSS (Apple HIG)
└── start.ps1       # Skrip menjalankan backend & frontend sekaligus
```

## Cara Menjalankan

### Cara Cepat (Satu Perintah PowerShell)
```powershell
.\deployment\start.ps1
```

### Menjalankan Terpisah

1. **Backend (Port 8000)**
   ```powershell
   cd deployment/backend
   python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
   ```

2. **Frontend React (Port 5173)**
   ```powershell
   cd deployment/frontend
   npm install
   npm run dev
   ```
   Buka `http://localhost:5173` di browser.

## Fitur Utama
- **Inspeksi URL Berita**: Mendukung *strict parser* `Kompas.com` (sesuai protokol dataset riset) dan *universal parser* untuk portal berita Indonesia lainnya, lengkap dengan ekstraksi gambar utama, caption resmi, dan **tanggal terbit berita**.
- **Scraping Topik Otomatis**: Mengambil sekumpulan berita terbaru per topik dari halaman tag Kompas.com beserta tanggal terbitnya dan memverifikasi semuanya secara paralel ke dalam tiga kelas (`true`, `miscaptioned`, `out-of-context`).
- **Studio Manual**: Unggah gambar sendiri dan uji caption secara langsung.
