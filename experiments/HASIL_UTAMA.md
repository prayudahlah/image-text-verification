# Hasil utama sebelum tuning unimodal

Snapshot 29 November 2026, sebelum eksperimen tuning unimodal ditambahkan. Angka di sini
sudah masuk laporan. Jangan diubah tanpa mencatat versi baru.

## Dataset

13.674 pasangan, 5.689 artikel, test 700. Nol kebocoran gambar, caption, dan pasangan.

## Hasil fold 0

| Kode | Model | macro-F1 | Pairwise |
|---|---|---|---|
| B0 | mayoritas | 0,1961 | - |
| A1 | IndoBERT, teks saja | 0,5347 | 0,810 |
| A1 | mBERT, teks saja | 0,4872 | 0,736 |
| A2 | CLIP, gambar saja | 0,3672 | 0,000 |
| A2 | DINOv2, gambar saja | 0,3459 | 0,002 |
| F0 | late | 0,4999 | 0,736 |
| F1 | concat | 0,5466 | 0,752 |
| F2 | gated | 0,5754 | 0,708 |
| F3 | cross-attention satu arah | 0,5696 | 0,715 |
| F4 | cross-attention dua arah | 0,5019 | 0,731 |
| F5 | dua arah dua lapis | 0,5422 | 0,734 |
| M1 | IndoBERT + CLIP | 0,6346 | 0,764 |
| M2 | IndoBERT + DINOv2 | 0,6136 | 0,785 |
| M3 | mBERT + CLIP | 0,5606 | 0,741 |
| M4 | mBERT + DINOv2 | 0,5690 | 0,748 |

## Tuning dan final

| Tahap | macro-F1 |
|---|---|
| T1 lr 1e-5 do 0,1 | 0,6951 |
| T2 lr 1e-5 do 0,3 | 0,6915 |
| T3 lr 2e-5 do 0,1 | 0,5581 |
| T4 lr 2e-5 do 0,3 | 0,6221 |
| T5 lr 5e-5 do 0,1 | 0,4589 |
| T6 lr 5e-5 do 0,3 | 0,5127 |
| OOF 5 fold | 0,7086 ± 0,0127 |
| Final 3 seed | 0,7204 ± 0,0037 |
| Ensemble 3 seed | 0,7376 |

Pairwise OOF 0,8374 ± 0,0271. Pairwise ensemble test 0,8542.

## Confusion matrix ensemble test 700

| Aktual \ Prediksi | true | out-of-context | miscaptioned |
|---|---|---|---|
| true | 215 | 42 | 21 |
| out-of-context | 79 | 183 | 16 |
| miscaptioned | 21 | 9 | 114 |

## Artifact deployment

| Metrik | Nilai |
|---|---|
| accuracy | 0,7257 |
| balanced accuracy | 0,7374 |
| macro-F1 | 0,7300 |
| pairwise | 0,8403 |

Model: IndoBERT + CLIP, cross-attention satu arah, lr 1e-5, dropout 0,1, 7 epoch, seed 727.
