# Tahap 6b — Latensi inferensi di CPU PC (ONNX Runtime)

Diukur 14 Nov 2026 di PC peneliti. Semua angka di bawah diambil dari `hasil/latensi_pc.csv` dan `hasil/ringkasan_latensi_pc.csv`.
Latensi di ponsel (Redmi Note 9 Pro) **belum diukur** karena ponselnya belum tersedia. Lihat bagian 6.

## 1. File

| File | Isi |
|---|---|
| `latensi_pc.py` | Skrip pengukuran. Satu model × format diukur di satu proses terpisah, lalu akurasi dari Tahap 6a digabungkan. |
| `buat_ringkasan.py` | Menerapkan koreksi ukur ulang, membuat tabel ringkasan, dan menggambar 2 grafik. |
| `log_latensi_pc.txt` | Log keluaran run pengukuran. |
| `model_onnx/<model>/` | 36 file ONNX (6 model × 6 format, total 1,4 GB) dari Output Kaggle v12 Tahap 6a. |
| `hasil/latensi_pc.csv` | Data lengkap 36 baris: ukuran, median/p90/rata-rata/sd/min, throughput, waktu muat, RAM tambahan, beban CPU latar, akurasi, macro-F1, catatan. |
| `hasil/ringkasan_latensi_pc.csv` | Tabel untuk artikel: FP32, FP16, dan INT8 terpilih per model. |
| `hasil/info_pc.json` | Spesifikasi perangkat dan versi perangkat lunak. |
| `hasil/gambar_latensi_pc.png` | Grafik batang latensi per model × format (skala log). Batang bergaris = akurasi turun > 1,5 poin. |
| `hasil/gambar_akurasi_vs_latensi_pc.png` | Grafik trade-off akurasi vs latensi (FP32, FP16, INT8 terpilih). |

Cara menjalankan ulang (dari folder `artikel2`):
```bash
python tahap6b_latensi/latensi_pc.py --models_dir tahap6b_latensi/model_onnx --akurasi_csv tahap6_konversi/hasil_kaggle_v12/tahap6/ringkasan_konversi.csv
python tahap6b_latensi/buat_ringkasan.py
```

## 2. Metode

- **Perangkat**: Intel Core i3-12100 (4 inti / 8 thread), RAM 7,8 GB, Windows 11, Python 3.13.7, ONNX Runtime 1.23.2 (CPUExecutionProvider).
- **Yang diukur**: satu inferensi berukuran batch 1 (tensor 1×3×128×128). Ini sesuai kondisi aplikasi nyata, yaitu satu wajah per frame. Pra-pemrosesan tidak ikut diukur karena sama untuk semua model.
- **Sesi ORT**: optimasi graf penuh, eksekusi sekuensial, intra-op 4 thread (sama dengan jumlah inti fisik), inter-op 1.
- **Prosedur**: muat model, lalu 20 inferensi pemanasan (tidak dicatat). Setelah itu 200 inferensi diukur satu per satu dengan `time.perf_counter()`, dengan batas 60 detik dan minimal 30 inferensi. Semua konfigurasi mencapai n = 200.
- **Statistik utama**: median (ms). Juga dicatat p90, rata-rata, sd, min, dan throughput (1000/median). RAM tambahan dihitung sebagai kenaikan RSS proses.
- **Isolasi**: setiap konfigurasi berjalan di proses Python baru, sehingga cache dan memori tidak saling memengaruhi.
- **Kontrol kualitas**: beban CPU latar diukur 1 detik sebelum tiap konfigurasi. Rata-ratanya ±30% (kemungkinan dari sinkronisasi cloud dan aplikasi lain). Chrome ditutup selama pengukuran.
- **Akurasi** diambil dari Tahap 6a, yaitu evaluasi file ONNX yang sama pada test FER+ (n = 3.153).

### Koreksi ukur ulang
Dua konfigurasi diukur saat beban latar tinggi, lalu diukur ulang:
- ViT-B, INT8 statis per-kanal QUInt8: pengukuran awal 30,51 ms (beban latar 76%). Ukur ulang menghasilkan **23,82 ms** (beban 28%), dan **nilai ulang ini yang dipakai**. Nilai awal disimpan di kolom `catatan`.
- DeiT-S, INT8 statis per-tensor QUInt8: pengukuran awal 9,50 ms (beban 63%), ukur ulang 9,65 ms. Hasilnya konsisten, jadi nilai awal dipertahankan.

## 3. Hasil lengkap (median ms | akurasi FER+)

| Model | FP32 | FP16 | INT8 statis per-kanal (QInt8) | INT8 statis per-kanal QUInt8 + pra-proses | INT8 statis per-tensor QUInt8 + pra-proses | INT8 dinamis MatMul/Gemm |
|---|---|---|---|---|---|---|
| ResNet-18 | 5,62 \| 0,818 | 5,57 \| 0,818 | 6,90 \| 0,732 | 1,97 \| 0,729 | 2,13 \| 0,437 | 5,66 \| 0,817 |
| MobileNetV3-L | 2,47 \| 0,822 | 2,59 \| 0,823 | 3,08 \| 0,183 | 1,72 \| 0,354 | 1,58 \| 0,320 | 2,35 \| 0,824 |
| EfficientNet-B0 | 3,76 \| 0,827 | 3,62 \| 0,827 | 9,03 \| 0,352 | 2,72 \| 0,340 | 2,78 \| 0,151 | 3,60 \| 0,827 |
| MobileViT-S | 7,54 \| 0,855 | 13,93 \| 0,856 | 13,82 \| 0,374 | 4,82 \| 0,372 | 4,86 \| 0,426 | 6,28 \| 0,855 |
| DeiT-S | 16,49 \| 0,865 | 23,62 \| 0,865 | 26,17 \| 0,845 | 9,67 \| 0,713 | 9,50 \| 0,853 | 7,44 \| 0,384 |
| ViT-B | 62,76 \| 0,878 | 77,94 \| 0,878 | 113,38 \| 0,867 | 23,82 \| 0,846 | 23,03 \| 0,866 | 19,62 \| 0,862 |

## 4. Tabel ringkasan untuk artikel (`ringkasan_latensi_pc.csv`)

Aturan pemilihan INT8: dari varian INT8 ORT yang akurasinya turun **≤ 1,5 poin** dari FP32, dipilih yang **tercepat**. Ambang 1,5 poin adalah keputusan analisis, bukan standar baku, dan perlu disebutkan di artikel.

| Model | FP32 ms (MB) | FP16 ms (MB) | INT8 terpilih | INT8 ms (MB) | Akurasi INT8 | Percepatan vs FP32 |
|---|---|---|---|---|---|---|
| ResNet-18 | 5,62 (42,6) | 5,57 (21,3) | dinamis MatMul/Gemm | 5,66 (42,6) | 0,817 | 0,99× |
| MobileNetV3-L | 2,47 (16,1) | 2,59 (8,1) | dinamis MatMul/Gemm | 2,35 (16,0) | 0,824 | 1,05× |
| EfficientNet-B0 | 3,76 (15,3) | 3,62 (7,7) | dinamis MatMul/Gemm | 3,60 (15,3) | 0,827 | 1,04× |
| MobileViT-S | 7,54 (19,0) | 13,93 (9,5) | dinamis MatMul/Gemm | 6,28 (10,8) | 0,855 | 1,20× |
| DeiT-S | 16,49 (82,6) | 23,62 (41,3) | statis per-tensor QUInt8 | 9,50 (21,1) | 0,853 | 1,74× |
| ViT-B | 62,76 (327,0) | 77,94 (163,6) | statis per-tensor QUInt8 | 23,03 (82,4) | 0,866 | 2,72× |

## 5. Temuan

1. **Semua model berjalan real-time di CPU PC.** Model paling lambat (ViT-B FP32, 62,8 ms) masih sekitar 16 citra/detik. Model CNN berada di kisaran 2–6 ms.
2. **FP16 tidak mempercepat inferensi di CPU.** Untuk CNN latensinya setara FP32. Untuk model transformer FP16 malah lebih lambat (MobileViT 1,85×, DeiT 1,43×, ViT-B 1,24×), karena CPU x86 tidak punya aritmetika FP16 asli dan ORT menyisipkan konversi tipe. Manfaat FP16 hanya pada ukuran file (½) tanpa kehilangan akurasi.
3. **Kecepatan INT8 sangat bergantung pada resepnya:**
   - Statis QDQ per-kanal QInt8 tanpa pra-proses **lebih lambat** dari FP32 (1,2–2,4×).
   - Dengan pra-proses (`quant_pre_process`) dan aktivasi QUInt8, INT8 statis menjadi **1,35–2,9× lebih cepat** dari FP32.
4. **Kuantisasi statis cepat tetapi merusak akurasi CNN dan MobileViT-S** (akurasi turun ke 0,15–0,73). Untuk model-model ini, satu-satunya INT8 ORT yang layak adalah dinamis MatMul/Gemm. Varian ini hanya mengkuantisasi lapisan linear, sehingga percepatannya kecil (1,0–1,2×). Untuk CNN, kompresi INT8 yang aman diperoleh dari TFLite INT8-bobot (Tahap 6a). Latensinya belum diukur di sini karena runtime TFLite untuk PC tidak representatif; pengukurannya direncanakan di ponsel.
5. **Model transformer murni paling diuntungkan INT8.** DeiT-S 1,74× lebih cepat (akurasi −1,1 poin: 0,8646 → 0,8535, ukuran ¼) dan ViT-B 2,72× lebih cepat (−1,1 poin: 0,8776 → 0,8662, ukuran ¼). Meski begitu, ViT-B INT8 (23 ms) masih lebih lambat dari MobileViT-S FP32 (7,5 ms), yang akurasinya hanya 1,1 poin di bawahnya (0,855 vs 0,866).
6. **Trade-off terbaik untuk perangkat dengan sumber daya terbatas** adalah MobileViT-S (INT8 dinamis: 6,3 ms, 10,8 MB, akurasi 0,855) dan DeiT-S INT8 (9,5 ms, 21 MB, 0,853).

### Keterbatasan
- Hanya satu PC, dengan beban latar ±30% (sudah dikontrol dan dicatat per konfigurasi). Nilai absolut bisa sedikit berbeda di perangkat lain; perbandingan relatif antarformat lebih bisa diandalkan.
- Latensi CPU PC tidak bisa langsung dipakai sebagai ukuran latensi ponsel (arsitektur ARM, delegasi XNNPACK/NNAPI).

## 6. Latensi di ponsel (Redmi Note 9 Pro) — diukur 19 Nov 2026
**Perangkat**: Redmi Note 9 Pro (Snapdragon 720G / SM7125: 2× 2,32 GHz + 6× 1,80 GHz, RAM 5,5 GB, Android 12), via ADB (USB debugging).
**Alat**: `benchmark_model` resmi TensorFlow Lite (nightly, android_aarch64; varian `plus_flex` untuk DeiT-S/ViT-B karena butuh op TF Select).
**Protokol**: CPU + XNNPACK, 4 thread, batch 1 (input 1×128×128×3 acak), pemanasan ≥20 + terukur ≥100 inferensi dan ≥10 detik,
jeda 30 detik antarmodel, layar menyala ("Keep screen on"), mode hemat daya mati, HP terhubung charger; suhu baterai 31,0–33,0 °C (tidak ada throttling termal).
**Skrip**: `latensi_hp.sh` (pengukuran; model disalin satu per satu lalu dihapus; folder kerja HP dihapus di akhir) dan `ringkas_latensi_hp.py` (tabel + grafik).
**Hasil**: `hasil_hp/latensi_hp.csv`, `ringkasan_latensi_hp.csv`, `gambar_latensi_hp.png`, log mentah per model, `info_hp.txt`.

Median per citra (ms) [p95], ukuran file (MB), akurasi FER+ (Tahap 6a, format TFLite yang sama):

| Model | FP32 | FP16 | INT8-bobot (dynamic range) | Rasio HP/PC (FP32)* |
|---|---|---|---|---|
| ResNet-18 | 24,13 [25,98] · 42,6 MB · 0,818 | 23,41 [25,06] · 21,3 MB · 0,818 | **6,80 [8,54] · 10,7 MB · 0,819** | 4,3× |
| MobileNetV3-L | 5,52 [8,56] · 16,1 MB · 0,822 | **5,45 [8,48] · 8,1 MB · 0,823** | 9,68 [33,46] · 4,3 MB · 0,820 | 2,2× |
| EfficientNet-B0 | 10,62 [11,61] · 15,3 MB · 0,827 | 10,83 [13,47] · 7,7 MB · 0,827 | 62,20 [105,43] · 4,3 MB · 0,820 | 2,8× |
| DeiT-S | 57,76 [61,17] · 82,6 MB · (tidak terukur**) | 61,70 [67,00] · 41,4 MB | konversi gagal (Tahap 6a) | 3,5× |
| ViT-B | 205,88 [213,62] · 327,0 MB · (tidak terukur**) | 196,50 [205,62] · 163,6 MB | konversi gagal (Tahap 6a) | 3,3× |
| MobileViT-S*** | **22,52 [23,53] · 19,1 MB · 0,855** | (tidak terbentuk***) | (tidak terbentuk***) | 3,0× |

\* Rasio terhadap median ONNX Runtime FP32 di PC i3-12100 (runtime berbeda: TFLite vs ORT; hanya gambaran besarnya).
\** Interpreter TFLite di Kaggle tidak punya op TF Select, sehingga akurasi TFLite DeiT/ViT tidak terukur; diharapkan sama dengan ONNX FP32/FP16 (tidak diverifikasi).

**Temuan HP:**
1. Semua model kecuali ViT-B real-time di HP: CNN 5–24 ms (≥40 citra/detik), DeiT-S ±58 ms (±17 citra/detik). ViT-B ±200 ms (±5 citra/detik), masih cukup untuk evaluasi usability yang hanya perlu 1–5 frame/detik, tetapi berat untuk layanan latar belakang.
2. **FP16 tidak mempercepat di CPU HP** (beda ≤ ±7% dari FP32), tetapi ukuran file ½ → FP16 = pilihan penyimpanan, bukan kecepatan.
3. **Efek INT8-bobot bergantung arsitektur**: ResNet-18 (konvolusi biasa) **3,5× lebih cepat** dan ¼ ukuran tanpa kehilangan akurasi; sebaliknya MobileNetV3-L (1,8×) dan EfficientNet-B0 (5,9×) **lebih lambat** dengan variasi besar (p95 jauh di atas median), karena konvolusi depthwise dengan bobot INT8 hibrida keluar dari jalur cepat XNNPACK. Pola “resep kuantisasi bergantung arsitektur” dari PC (ORT) **terkonfirmasi di HP** (TFLite).
4. HP ±2–4× lebih lambat dari CPU desktop untuk model yang sama.
5. Variasi (p5–p95) kecil untuk FP32/FP16 (±10%), kecuali INT8-bobot pada CNN depthwise.

**Riwayat pengukuran (jujur):** run 1 gagal karena bug path (Git Bash) → diperbaiki; run 2 dihentikan karena layar HP mati (CPU diperlambat, hasil tidak valid, dibuang); run 3 sukses untuk MobileNetV3-L dan EfficientNet-B0, tetapi alat ukur terhapus di tengah jalan oleh sisa proses run 1 yang ternyata masih berjalan → ResNet-18/DeiT-S/ViT-B diukur ulang (run 4, `log_latensi_hp_run2.txt`), log gagal disimpan di `hasil_hp/gagal_run1/`. Skrip kini menyalin ulang alat ukur bila hilang.
**Keamanan HP:** hanya folder `/data/local/tmp/fer_bench` yang dipakai dan sudah dihapus (`sisa_tmp_setelah_bersih.txt` kosong); tidak ada data pengguna yang dibaca atau disalin.
\*\*\* **MobileViT-S (19 Nov 2026, Tahap 6c–6d):** TFLite dibuat dengan **litert-torch 0.10.0** (dulu ai-edge-torch; konversi langsung PyTorch → TFLite tanpa ONNX), Kaggle `hasan17/artikel2-tahap6d-mobilevit-aiedge` Version 3.
Verifikasi pada 3.153 citra test: akurasi 0,8554 = PyTorch, prediksi sama 100%, selisih logit maks 3,7×10⁻⁵ (`tahap6_konversi/hasil_6d/ringkasan_konversi.csv`).
Varian FP16/INT8 tidak terbentuk (flag kuantisasi diabaikan konverter; ketiga file identik 19,1 MB), jadi hanya FP32 yang diukur.
Input model berformat NCHW (1×3×128×128). Pengukuran di HP dilakukan dua kali: ke-1 median 24,38 ms (p95 40,83, ada lonjakan, kemungkinan aktivitas latar HP; `hasil_hp/ulangan/`), ke-2 median **22,52 ms** (p95 23,53, stabil) → dipakai sebagai nilai utama.
Jalur yang gagal sebelumnya (dicatat): Tahap 6a ONNX opset 17 → onnx2tf gagal di LayerNormalization; Tahap 6c (`tahap6c_mobilevit_tflite_kaggle.ipynb`) ONNX opset 16 → onnx2tf: v1 gagal di "strict mode", v2 (strict mode dimatikan) menghasilkan file TFLite tetapi **akurasi rusak 4,7–6,5%** (salah penataan dimensi) → tidak dipakai.

**Temuan tambahan MobileViT-S di HP:** 22,5 ms per citra (±44 citra/detik) — setara ResNet-18 FP32 (24,1 ms) dan 2,6× lebih cepat dari DeiT-S (57,8 ms), dengan akurasi tertinggi di antara ketiga model ringan berparameter ±4–5 juta (0,855 vs 0,822–0,827). Rekomendasi MobileViT-S untuk perangkat kini **didukung data HP**.
**Belum:** GPU/NNAPI delegate tidak diuji; FP16/INT8 MobileViT-S di HP belum tersedia.
