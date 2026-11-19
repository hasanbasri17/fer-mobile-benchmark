# Tahap 5 — Analisis Statistik (artikel 2)
Dibuat 13 November 2026. Semua angka di bawah berasal dari file di folder `hasil/`, yang dihasilkan oleh skrip di folder ini.

## Cara mengulang
Jalankan dari folder `artikel2`:
```
python tahap5_statistik/analisis_statistik.py     # analisis utama -> hasil/
python tahap5_statistik/verifikasi_silang.py      # cek ulang dengan scikit-learn + statsmodels
```
Kebutuhan: Python 3 dengan numpy, pandas, scipy, scikit-learn, matplotlib, openpyxl, dan statsmodels (untuk verifikasi).
Komputasinya ringan: hanya statistik atas prediksi yang sudah tersimpan, tanpa training. Waktu jalan ± 30 detik.

## Data dan metode
- **Data:** probabilitas prediksi test FER+ (`probs.npz`, n = 3.153 citra, 8 kelas) dari Tahap 4.
  - **Analisis utama:** seed 42 sesi 2 (Kaggle). Bobot model inilah yang dipakai di Tahap 6.
  - **Replikasi:** seed 42 sesi 1 (Colab), sebuah run independen.
  - **Tabel utama artikel:** rata-rata ± simpangan baku 3 seed sesi 1 (sheet `3_seed`).
- **CI 95%:** bootstrap persentil, 2.000 resampling, seed 42. Indeks resampling sama untuk semua model (berpasangan).
- **Uji beda akurasi:** McNemar eksak, yaitu uji binomial pada citra yang dijawab benar oleh satu model saja.
- **Uji beda macro-F1:** bootstrap berpasangan selisih macro-F1, p dua sisi.
- **Koreksi banyak perbandingan:** Holm–Bonferroni untuk 15 pasang model, α = 0,05.
- **Verifikasi silang:** akurasi, macro-F1, balanced accuracy, dan F1 per kelas cocok dengan scikit-learn. McNemar dan Holm cocok dengan statsmodels, baik untuk sesi 2 maupun sesi 1 (`hasil/verifikasi_silang.txt`).

## Isi folder `hasil/`
| File | Isi |
|---|---|
| `laporan_tahap5.xlsx` | Ringkasan semua tabel: Petunjuk, 3_seed, Kinerja_CI95, Uji_berpasangan, Per_kelas, Reproduktibilitas, dan confusion matrix 6 model |
| `1_kinerja_CI95.csv` | Akurasi, macro-F1, dan balanced accuracy + CI 95% |
| `2_uji_berpasangan.csv` | 15 pasang model: selisih, tabel diskordan, p McNemar, CI selisih macro-F1, p Holm, serta replikasi sesi 1 |
| `3_per_kelas.csv` | Precision, recall, F1, dan support per kelas per model |
| `4_reproduktibilitas.csv` | Kesepakatan prediksi sesi 1 vs sesi 2 (persentase sama dan Cohen κ) |
| `5_confusion_matrix_flat.csv` | Confusion matrix mentah (8×8, diratakan per model) |
| `gambar_kinerja_CI.png` | Grafik akurasi dan macro-F1 dengan CI 95% |
| `gambar_confusion_matrix.png` | Confusion matrix ternormalisasi (recall per baris) untuk 6 model |
| `ringkasan.json`, `log_analisis.txt`, `verifikasi_silang.txt` | Ringkasan mesin, log keluaran, dan bukti verifikasi |

## Hasil utama (seed 42 sesi 2)
| Model | Akurasi [CI 95%] | Macro-F1 [CI 95%] | Balanced acc |
|---|---|---|---|
| ViT-B/16 | 0,878 [0,866–0,889] | 0,751 [0,702–0,791] | 0,723 |
| DeiT-S/16 | 0,865 [0,852–0,876] | 0,747 [0,695–0,785] | 0,715 |
| MobileViT-S | 0,855 [0,843–0,867] | 0,728 [0,677–0,771] | 0,694 |
| EfficientNet-B0 | 0,828 [0,815–0,841] | 0,662 [0,621–0,699] | 0,664 |
| MobileNetV3-L | 0,823 [0,809–0,837] | 0,662 [0,622–0,698] | 0,668 |
| ResNet-18 | 0,818 [0,805–0,831] | 0,675 [0,629–0,715] | 0,673 |

## Kesimpulan statistik
1. **Kelompok berbasis attention (ViT-B, DeiT-S, MobileViT-S) lebih baik secara signifikan daripada ketiga CNN** (EfficientNet-B0, MobileNetV3-L, ResNet-18).
   - Hasil ini berlaku untuk akurasi dan macro-F1, di 9 dari 9 pasang (p Holm < 0,05).
   - Uji akurasi (McNemar) pada replikasi sesi 1 memberi kesimpulan yang sama untuk kesembilan pasang ini. Replikasi sesi 1 hanya diuji untuk akurasi.
   - Besarnya selisih: akurasi +2,7 s.d. +6,0 poin; macro-F1 +0,05 s.d. +0,09.
2. **Di dalam kelompok attention, beda tidak konsisten:**
   - ViT-B vs DeiT-S dan DeiT-S vs MobileViT-S tidak berbeda signifikan di kedua sesi.
   - ViT-B vs MobileViT-S signifikan untuk akurasi di sesi 2 (p Holm = 0,0007) tetapi **tidak** di sesi 1 (p Holm = 0,124), dan macro-F1-nya tidak berbeda signifikan (p Holm = 0,40).
   - Jadi **keunggulan ViT-B atas MobileViT-S tidak robust**. Implikasi untuk artikel 3: MobileViT-S (4,9 M parameter) setara secara statistik dengan model attention yang jauh lebih besar.
3. **Ketiga CNN tidak berbeda signifikan satu sama lain** (semua p Holm ≥ 0,48).
4. **Kelas sulit:**
   - Meremehkan (F1 0,22–0,44; support hanya 16), Jijik (0,37–0,67; support 18), dan Takut (0,56–0,65).
   - Pola salah klasifikasi yang konsisten di semua model:
     - Takut → Terkejut (22–30%);
     - Jijik → Marah (22–39%);
     - Meremehkan → Netral (25–50%);
     - Sedih → Netral (16–23%).
   - Support kelas minoritas sangat kecil, sehingga CI per kelas lebar. Ini perlu dinyatakan sebagai keterbatasan.
5. **Reproduktibilitas:**
   - Prediksi sesi 1 vs sesi 2 untuk model yang sama bersepakat 92–100% (Cohen κ 0,90–1,00).
   - DeiT-S identik 100%.
