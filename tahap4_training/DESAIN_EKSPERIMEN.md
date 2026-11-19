# Desain Eksperimen Artikel 2 (Tahap 3)

## Data
- Training/validasi/test: FER+ mode *majority* (Tahap 2), file `ferplus_majority.npz`
  (sha256 06615ba7d836e03a95e21d2b05ebc0cc0c6b68b50f6462e17069b1ad8d730481).
  - train 25.060, val 3.199 (PublicTest), test 3.153 (PrivateTest); 8 kelas.
- Uji lintas domain: 115 frame Zoom berlabel final (Tahap 1), dilakukan setelah training.

## Model (bobot pretrained ImageNet dari `timm` 1.0.15)
| Model | Keluarga | Parameter (8 kelas) |
|---|---|---|
| resnet18 | CNN standar | 11,2 M |
| mobilenetv3_large_100 | CNN ringan | 4,2 M |
| efficientnet_b0 | CNN ringan | 4,0 M |
| mobilevit_s | Hybrid CNN–Transformer ringan | 4,9 M |
| deit_small_patch16_224 | Vision Transformer kecil | 21,6 M |
| vit_base_patch16_224 | Vision Transformer (model utama) | 85,7 M |

EfficientFormer dari rencana awal diganti efficientnet_b0 + mobilevit_s karena dukungan ukuran input non-224 di timm kurang stabil.

## Resep training (identik untuk semua model)
- Input: citra 48×48 grayscale → disalin ke 3 kanal → di-*resize* 128×128 (bilinear) → normalisasi mean/std bobot pretrained.
  Ukuran 128 dipilih karena resolusi asli 48 px; *upsampling* ke 224 tidak menambah informasi tetapi melipatgandakan komputasi.
  Untuk ViT/DeiT, *positional embedding* diinterpolasi ke grid 8×8 patch.
- Augmentasi (hanya train, di GPU): flip horizontal (p=0,5), rotasi ±10°, skala 0,9–1,1, translasi ±8%.
- Optimizer: AdamW, lr 1e-4, weight decay 0,05, batch 128, 30 epoch, warmup linear 2 epoch lalu cosine.
- Loss: cross-entropy + label smoothing 0,1 + bobot kelas √(N / (K·n_kelas)) dinormalisasi ke rata-rata 1
  (versi akar dipilih agar kelas sangat kecil — disgust/contempt — tidak membuat training tidak stabil).
- Mixed precision (FP16) di GPU.
- Pemilihan checkpoint: macro-F1 validasi tertinggi; test dievaluasi **sekali** dengan checkpoint tersebut.
- Seed: 42, 43, 44 → hasil dilaporkan rata-rata ± simpangan baku.

## Metrik
- Akurasi, macro-F1 (utama karena kelas tidak seimbang), weighted-F1, balanced accuracy,
  precision/recall/F1 per kelas, confusion matrix.
- Probabilitas prediksi test disimpan (`probs.npz`) untuk uji statistik (McNemar / bootstrap) di Tahap 5.
- Waktu per epoch dicatat (bukan ukuran efisiensi inferensi; itu diukur terpisah di Tahap 6).

## Keluaran per run
`runs/<model>_s<seed>/result.json`, `best.pt`, `probs.npz`. Run yang sudah punya `result.json` dilewati
sehingga training bisa dilanjutkan bila sesi Colab terputus.
