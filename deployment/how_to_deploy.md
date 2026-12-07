# Panduan Deployment & Requirements (VeritasID)

Dokumen ini menjelaskan prasyarat sistem, daftar dependensi (`requirements`), cara menyiapkan bobot model, serta langkah menjalankan dan men-deploy aplikasi verifikasi gambar–caption **VeritasID** (backend FastAPI + frontend React + artefak model IndoBERT & CLIP ViT-B/16).

---

## 1. Prasyarat Sistem

| Komponen | Minimum | Rekomendasi |
|---|---|---|
| **Python** | 3.10 | 3.12 |
| **Node.js & npm** | Node 18+ | Node 20 LTS |
| **RAM** | 8 GB (CPU inference) | 16 GB |
| **GPU (opsional)** | CPU saja tetap bisa jalan | NVIDIA CUDA (otomatis dipakai jika tersedia) |
| **Ruang Disk** | ~3 GB | ~5 GB (untuk cache backbone HuggingFace ~1 GB + `node_modules` + bobot `.pt`) |
| **Koneksi Internet** | Diperlukan saat setup awal & scraping berita | Stabil saat first-run untuk mengunduh backbone IndoBERT & CLIP |

> **Catatan GPU/CPU:** Backend otomatis mendeteksi GPU melalui `torch.cuda.is_available()`. Jika tidak ada GPU CUDA, inferensi tetap berjalan di CPU.

---

## 2. Daftar Requirements di Repositori

Repositori ini memisahkan dependensi berdasarkan kebutuhan agar environment deployment tetap ringan:

| Berkas | Peruntukan | Isi Utama |
|---|---|---|
| `deployment/backend/requirements.txt` | **Menjalankan Backend API & Inferensi** | `fastapi`, `uvicorn`, `python-multipart`, `beautifulsoup4`, `torch`, `transformers`, `pillow`, `numpy` |
| `deployment/frontend/package.json` | **Menjalankan / Build Frontend React** | `react 18`, `react-dom`, `lucide-react`, `vite 6`, `typescript`, `tailwindcss 3` |
| `requirements.txt` | **Pipeline Dataset & Notebook Dasar** | `torch`, `torchvision`, `transformers`, `timm`, `scikit-learn`, `pandas`, `numpy`, `pillow`, `matplotlib`, `seaborn`, `jupyterlab`, `tqdm` |
| `requirements-train.txt` | **Training & Reproduksi Penuh (`.venv-train`)** | Pin versi lengkap lingkungan latih termasuk CUDA, `timm`, `jupytext`, `nbclient`, `nbformat`, `gdown`, `ipykernel` |

Jika Anda **hanya ingin menjalankan aplikasi web (deployment)**, Anda cukup menginstal `deployment/backend/requirements.txt` dan `deployment/frontend/package.json`.

---

## 3. Menyiapkan Artefak & Bobot Model

File konfigurasi, tokenizer, dan skrip inferensi sudah tersedia di `deployment/model/`:

```text
deployment/model/
├── config.json         # Konfigurasi arsitektur & metrik uji (macro-F1 0.7300)
├── models.py           # Definisi IndoBERT + CLIP ViT-B/16 Cross-Attention
├── predict.py          # Loader model & fungsi prediksi 3 kelas
├── SHA256SUMS          # Checksum verifikasi artefak
├── tokenizer/          # Tokenizer IndoBERT
└── model_fp16.pt       # <-- Bobot model (HARUS disiapkan manual, tidak di-commit ke Git)
```

Karena file bobot `.pt` berukuran besar dan diabaikan oleh `.gitignore`, pastikan salah satu dari file berikut ada di `deployment/model/`:
* `model.pt` (FP32), **atau**
* `model_fp16.pt` (FP16 — lebih hemat memori; otomatis dipakai jika `model.pt` tidak ada).

### Cara Mendapatkan Bobot Model
1. **Dari penyimpanan tim / rilis:** salin `model_fp16.pt` (atau `model.pt`) ke folder `deployment/model/`.
2. **Atau bangun ulang dari training:** jika dataset gambar (`data/images/` dan cache) sudah siap di `.venv-train`, jalankan dari root repositori:
   ```bash
   python -m src.scripts.build_artifact
   ```
   Lalu salin `model_fp16.pt` (atau `model.pt`) dari `artifacts/final_indobert_clip_xattn_uni/` ke `deployment/model/`.

### Verifikasi Integritas Berkas (Opsional)
Cocokkan hash SHA-256 berkas bobot dengan `deployment/model/SHA256SUMS`:
```powershell
Get-FileHash .\deployment\model\model_fp16.pt -Algorithm SHA256
```

> **Catatan first-run:** Saat model dimuat pertama kali, `transformers` akan mengunduh bobot dasar `indobenchmark/indobert-base-p1` dan `openai/clip-vit-base-patch16` (~1 GB) ke cache HuggingFace lokal. Untuk server tanpa internet, siapkan cache HuggingFace terlebih dahulu.

---

## 4. Instalasi Dependensi

Jalankan dari **root repositori**:

### Backend (Python)
**Windows (PowerShell):**
```powershell
python -m venv .venv-deploy
.\.venv-deploy\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r deployment/backend/requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv-deploy
source .venv-deploy/bin/activate
pip install --upgrade pip
pip install -r deployment/backend/requirements.txt
```

*(Opsional GPU CUDA: jika `pip install torch` memasang versi CPU, pasang PyTorch sesuai versi CUDA Anda dari [pytorch.org](https://pytorch.org/get-started/locally/).)*

### Frontend (Node.js)
```powershell
cd deployment/frontend
npm install
cd ../..
```

---

## 5. Cara Menjalankan & Deploy

### Opsi A — Cara Cepat di Windows (Mode Development, 1 Perintah)
Pastikan environment Python aktif (`.venv-deploy`), lalu jalankan dari root repositori:
```powershell
.\deployment\start.ps1
```
Skrip ini otomatis:
1. Menyalakan backend FastAPI di `http://127.0.0.1:8000`
2. Menunggu sampai `GET /api/health` merespons `200 OK` (maksimal 90 detik)
3. Menyalakan frontend Vite di `http://localhost:5173`
4. Mematikan backend otomatis saat frontend dihentikan (`Ctrl+C`)

### Opsi B — Menjalankan Terpisah (Windows / Linux / macOS)
Buka 2 terminal terpisah:

**Terminal 1 — Backend (Port 8000):**
```bash
cd deployment/backend
python -m uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Frontend (Port 5173):**
```bash
cd deployment/frontend
npm run dev
```
Buka `http://localhost:5173` di browser.

### Opsi C — Mode Produksi (Single Server via FastAPI)
Backend FastAPI (`deployment/backend/app.py`) sudah mendukung penyajian file statis hasil build React secara otomatis dari `deployment/frontend/dist/`.

1. **Build frontend terlebih dahulu:**
   ```bash
   cd deployment/frontend
   npm run build
   ```
2. **Jalankan server FastAPI produksi (melayani API + UI pada satu port):**
   ```bash
   cd ../backend
   python -m uvicorn app:app --host 0.0.0.0 --port 8000
   ```
3. Akses aplikasi langsung melalui `http://<alamat-server>:8000` (dokumentasi Swagger tersedia di `/docs`).

> **Catatan produksi:** Gunakan satu worker (`--workers 1`) agar bobot model tidak dimuat berkali-kali ke RAM/VRAM, dan pasangkan reverse proxy seperti Nginx/Caddy jika dipublikasikan ke domain HTTPS.

---

## 6. Menjalankan Inferensi Tanpa Web (CLI / Python)

Jika hanya membutuhkan prediksi langsung dari terminal atau skrip Python lain:

### Lewat CLI
```bash
python deployment/model/predict.py \
  --image path/ke/foto.jpg \
  --caption "Caption berita yang ingin diperiksa" \
  --device cpu
```
*(Ganti `--device cuda` jika menggunakan GPU.)*

### Lewat Python
```python
import sys
sys.path.insert(0, "deployment/model")

from predict import load_model, predict

model, tokenizer, cfg = load_model("deployment/model", device="cpu")
hasil = predict(model, tokenizer, cfg, "foto.jpg", "Caption berita di sini", device="cpu")
print(hasil)
# {"label": "true", "prob": {"true": 0.82, "out-of-context": 0.11, "miscaptioned": 0.07}}
```

---

## 7. Daftar Endpoint Backend API

| Method | Endpoint | Fungsi |
|---|---|---|
| `GET` | `/api/health` | Status server, device (`cpu`/`cuda`), berkas bobot aktif, konfigurasi model, & daftar preset topik |
| `GET` | `/api/samples` | Daftar sampel berita terkurasi (dibaca dari `data/03_articles.jsonl` & `data/05_mc_raw.jsonl`) |
| `POST` | `/api/verify/url` | Scrape URL berita (Kompas/Tempo/umum), ambil gambar utama + caption + tanggal terbit, lalu verifikasi |
| `POST` | `/api/verify/remote-pair` | Verifikasi pasangan URL gambar dan caption tertentu |
| `POST` | `/api/verify/upload` | Verifikasi gambar unggahan manual (`multipart/form-data`: `image`, `caption`, opsional `title`) |
| `POST` | `/api/scrape/feed` | Scrape daftar berita terbaru per topik (`kompas`/`tempo`/`all`) dan verifikasi seluruhnya secara paralel |

---

## 8. Troubleshooting

* **`FileNotFoundError: tidak ada model.pt atau model_fp16.pt`**
  File bobot model belum diletakkan di `deployment/model/`. Ikuti Bagian 3 di atas.
* **Startup backend melebihi 90 detik di `start.ps1`**
  Biasanya terjadi pada kali pertama karena sedang mengunduh backbone IndoBERT & CLIP (~1 GB). Jalankan backend secara terpisah terlebih dahulu (Opsi B) sampai unduhan selesai, setelah itu `start.ps1` akan cepat.
* **Sampel kurasi (`/api/samples`) kosong**
  Pastikan berkas `data/03_articles.jsonl` dan `data/05_mc_raw.jsonl` ada di root repositori (keduanya sudah termasuk di repo ini).
* **Port `8000` atau `5173` sudah dipakai**
  Ganti port backend lewat `--port 8001` atau hentikan proses lain yang memakai port tersebut.
