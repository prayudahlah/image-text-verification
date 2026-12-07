# Artifact model final

Model klasifikasi tiga kelas untuk kesesuaian gambar dan caption berita berbahasa
Indonesia. Arsitektur: IndoBERT + CLIP ViT-B/16, fusion cross-attention satu arah,
7 epoch, seed 727. Metrik pada set uji 700 tercatat di `config.json`.

## Isi

| Berkas | Isi |
|---|---|
| `config.json` | konfigurasi model dan metrik uji |
| `model.pt` | state_dict fp32 |
| `model_fp16.pt` | state_dict fp16, untuk hemat memori |
| `tokenizer/` | tokenizer IndoBERT |
| `models.py` | definisi arsitektur |
| `predict.py` | pemuatan model dan inferensi |
| `SHA256SUMS` | checksum semua berkas |

## Pemakaian

```python
from predict import load_model, predict

model, tokenizer, cfg = load_model(".", device="cpu")
hasil = predict(model, tokenizer, cfg, "foto.jpg", "Caption berita di sini")
print(hasil)
# {"label": "true", "prob": {"true": 0.82, "out-of-context": 0.11, "miscaptioned": 0.07}}
```

Atau lewat CLI:

```bash
python predict.py --image foto.jpg --caption "Caption berita di sini"
```

## Kebutuhan

```
pip install torch transformers pillow numpy
```

Bobot dasar IndoBERT dan CLIP diunduh sekali saat model dimuat, sekitar 1 GB, lalu
disimpan di cache HuggingFace. Untuk lingkungan tanpa internet, siapkan cache itu lebih
dahulu.

## Catatan

- Input gambar di-letterbox ke 224 piksel, bukan crop, supaya objek di pinggir tidak hilang.
- Keluaran berupa probabilitas tiga kelas, bukan hanya label.
- Model ini satu seed. Penggabungan tiga seed menaikkan macro-F1 sekitar 0,017, tetapi
  membutuhkan tiga model sekaligus.
