# Tahap 6a — Konversi model ke format mobile + akurasi tiap format (artikel 2)
Dijalankan 13–14 November 2026 di Kaggle (CPU, tanpa kuota GPU), notebook `hasan17/artikel2-tahap6a-konversi`, **Version 10** (run penuh, alur "p3", ±107 menit).
Semua angka di bawah berasal dari `hasil_kaggle_v10/tahap6/ringkasan_konversi.csv` dan `tahap_gagal.csv` (unduhan Output v10).

## File
| File | Isi |
|---|---|
| `konversi_tahap6.py` | Skrip konversi + evaluasi (berkomentar). Tiap tahap dicatat di `status.json`; tiap evaluasi berjalan di proses terpisah |
| `tahap6a_ujikilat_kaggle.ipynb` / `tahap6a_penuh_kaggle.ipynb` | Notebook Kaggle (uji kilat 2 model × 300 citra; penuh 6 model × 3.153 citra) |
| `hasil_kaggle_v10/tahap6/` | Ringkasan, status per model, log, dokumentasi lingkungan, salinan skrip (tanpa file model) |
| `tahap6a_konversi_kaggle.ipynb` | Notebook versi lama (v1–v7), disimpan sebagai riwayat |

## Riwayat kendala dan solusinya (v1–v10)
1. v1–v4: bentrok versi pustaka di image Kaggle → virtual env Python 3.12 terpisah, versi dikunci (torch 2.6 CPU, TF 2.19, onnx2tf 1.28.8, ORT 1.21).
2. v5–v6: onnx2tf selalu mengunduh data contoh dan gagal membacanya → dipanggil lewat API Python, fungsi unduhan diganti data kalibrasi kita.
3. v7: transformer gagal dikonversi (batch dinamis → bentuk tensor tidak diketahui) → ONNX **statis** + onnx-simplifier.
4. v8 (uji kilat): onnx2tf tetap salah menerjemahkan LayerNormalization MobileViT-S; ORT INT8 dinamis tak didukung (ConvInteger); crash TFLite INT8 menghentikan proses
   → **ONNX Runtime menjadi format utama** (6 model), INT8 **statis** QDQ, setiap evaluasi di proses terpisah.
5. v9 (uji kilat) lolos → v10 run penuh.

## Hasil (test FER+, n = 3.153; seed 42 sesi 2)
**Format utama — ONNX Runtime (CPUExecutionProvider):**

| Model | Param (M) | GFLOPs | FP32: MB / akurasi | FP16: MB / akurasi | INT8 statis (QDQ, kalibrasi 1.000 citra train): MB / akurasi |
|---|---|---|---|---|---|
| ResNet-18 | 11,18 | 1,18 | 42,6 / 0,8180 | 21,3 / 0,8176 | 10,8 / **0,7317** |
| MobileNetV3-L | 4,21 | 0,14 | 16,1 / 0,8224 | 8,1 / 0,8227 | 4,5 / **0,1830** |
| EfficientNet-B0 | 4,02 | 0,25 | 15,3 / 0,8271 | 7,7 / 0,8271 | 4,6 / **0,3520** |
| MobileViT-S | 4,94 | 0,91 | 19,0 / 0,8554 | 9,5 / 0,8557 | 5,5 / **0,3742** |
| DeiT-S | 21,62 | 2,80 | 82,5 / 0,8646 | 41,3 / 0,8646 | 21,6 / 0,8452 |
| ViT-B | 85,70 | 11,12 | 327,0 / 0,8776 | 163,6 / 0,8776 | 83,4 / 0,8671 |

- FP32 ONNX = PyTorch persis (prediksi 100% sama) untuk 6 model. **FP16 memangkas ukuran 50% tanpa kehilangan akurasi** (prediksi sama 99,7–100%).
- **INT8 statis (bobot + aktivasi)**: aman untuk ViT-B (−1,1 poin) dan DeiT-S (−1,9 poin), tetapi **merusak** CNN dan MobileViT-S (turun 9–64 poin).
  Ini konsisten dengan literatur (MobileNetV3/EfficientNet dengan h-swish/SiLU dan depthwise conv sangat sensitif terhadap kuantisasi pasca-training),
  namun penurunan ResNet-18 (−8,6 poin) lebih besar dari biasanya → kalibrasi yang lebih baik perlu dicoba sebelum disimpulkan (lihat "Tindak lanjut").

**Pelengkap — TFLite (onnx2tf + TFLiteConverter, interpreter XNNPACK):**

| Model | FP32 | FP16 | INT8-bobot (dynamic range) | INT8 penuh |
|---|---|---|---|---|
| ResNet-18 | 0,8180 (42,6 MB) | 0,8176 (21,3 MB) | **0,8189 (10,7 MB)** | crash interpreter (kode -6) |
| MobileNetV3-L | 0,8224 (16,1 MB) | 0,8227 (8,1 MB) | **0,8195 (4,3 MB)** | 0,3584 |
| EfficientNet-B0 | 0,8271 (15,3 MB) | 0,8271 (7,7 MB) | **0,8202 (4,3 MB)** | 0,3416 |
| MobileViT-S | gagal konversi (onnx2tf: LayerNormalization) | — | — | — |
| DeiT-S, ViT-B | file terbentuk, tetapi butuh operator TF Select (Erf/GELU) → tidak jalan di interpreter TFLite standar | — | konversi INT8 gagal (MLIR→FlatBuffer) | — |

- **INT8-bobot (dynamic range) adalah kuantisasi terbaik untuk CNN**: ukuran ¼ dengan akurasi turun ≤0,7 poin.
- onnx2tf kurang cocok untuk transformer; untuk transformer, ONNX Runtime adalah jalur mobile yang berfungsi.

## Perbaikan INT8 (Version 11 uji kilat, Version 12 run penuh — 14 Nov 2026)
Version 12 melanjutkan dari dataset privat `hasan17/artikel2-tahap6a-hasil-v10` (Output v10), sehingga hanya varian INT8 baru yang dihitung
(±30 menit). Hasil: `hasil_kaggle_v12/tahap6/ringkasan_konversi.csv`. Kalibrasi aktivasi: 500 citra train (seed 42).

Akurasi test FER+ (n = 3.153) dan ukuran (MB) semua resep INT8 yang diuji:

| Model | FP32 | ORT INT8 statis v10 (per-kanal, QInt8) | ORT + pra-proses, QUInt8, per-kanal | ORT + pra-proses, QUInt8, per-tensor | ORT INT8 dinamis MatMul/Gemm | TFLite INT8-bobot (dynamic range) |
|---|---|---|---|---|---|---|
| ResNet-18 | 0,8180 | 0,7317 (10,8) | 0,7291 (10,8) | 0,4374 (10,7) | 0,8173 (42,6)* | **0,8189 (10,7)** |
| MobileNetV3-L | 0,8224 | 0,1830 (4,5) | 0,3539 (4,5) | 0,3203 (4,3) | 0,8237 (16,0)* | **0,8195 (4,3)** |
| EfficientNet-B0 | 0,8271 | 0,3520 (4,6) | 0,3397 (4,6) | 0,1510 (4,2) | 0,8268 (15,3)* | **0,8202 (4,3)** |
| MobileViT-S | 0,8554 | 0,3742 (5,5) | 0,3723 (5,5) | 0,4259 (5,3) | **0,8554 (10,8)** | gagal konversi |
| DeiT-S | 0,8646 | 0,8452 (21,6) | 0,7127 (21,6) | **0,8535 (21,1)** | 0,3838 (22,0) | tidak jalan (op TF Select) |
| ViT-B | 0,8776 | **0,8671 (83,4)** | 0,8459 (83,4) | 0,8662 (82,4) | 0,8620 (84,4) | tidak jalan (op TF Select) |

\* Pada CNN, kuantisasi MatMul/Gemm hanya mengenai lapisan klasifikasi terakhir, sehingga ukuran hampir tidak berkurang (bukan kompresi nyata).
Catatan istilah: kuantisasi *dinamis* ONNX Runtime menguantisasi bobot INT8 **dan** aktivasi secara dinamis saat inferensi (bukan bobot-saja murni).

**Kesimpulan INT8 (untuk artikel):**
1. **Tidak ada satu resep INT8 pasca-training yang aman untuk semua arsitektur.** Kuantisasi aktivasi statis merusak CNN ringan
   (MobileNetV3, EfficientNet; h-swish/SiLU + depthwise) dan MobileViT-S, sedangkan transformer murni (ViT-B, DeiT-S) relatif tahan.
2. **Resep INT8 terbaik per model** (dipakai untuk tabel efisiensi artikel dan Tahap 6b):
   - CNN (ResNet-18, MobileNetV3-L, EfficientNet-B0): **TFLite INT8-bobot** → ukuran ¼, akurasi turun ≤0,7 poin.
   - MobileViT-S: **ORT INT8 dinamis MatMul/Gemm** → ukuran 57%, akurasi tetap (0,8554).
   - DeiT-S: **ORT INT8 statis per-tensor** → ukuran ¼, turun 1,1 poin.
   - ViT-B: **ORT INT8 statis per-kanal** → ukuran ¼, turun 1,1 poin.
3. **FP16 aman untuk semua model** (ukuran ½, akurasi tidak berubah) → pilihan default yang paling sederhana untuk aplikasi Android.
4. Penyetelan INT8 lebih lanjut (mis. *quantization-aware training*) di luar cakupan artikel ini; dicatat sebagai keterbatasan/penelitian lanjutan.

Riwayat: kalibrasi Persentil (v11) membuat proses kehabisan memori pada MobileViT-S (ORT menyimpan semua aktivasi) sehingga dibatalkan;
log ORT menunjukkan luapan bias INT32 pada konvolusi dengan skala bobot per-kanal sangat kecil (alasan mencoba per-tensor).

## Tindak lanjut
- Tahap 6b: latensi di PC (CPU i3-12100) dan ponsel Android untuk format terpilih (FP32, FP16, INT8 terbaik per model).
  File model besar (.onnx/.tflite) ada di Output Kaggle v12 / dataset `artikel2-tahap6a-hasil-v10` (belum diunduh).
