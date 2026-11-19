#!/bin/bash
# Tahap 6b (HP): pengukuran latensi TFLite di ponsel Android dengan alat resmi TensorFlow Lite `benchmark_model`.
#
# Perangkat uji: Redmi Note 9 Pro (Snapdragon 720G / SM7125, Android 12), lewat ADB (USB debugging).
# Prinsip keamanan & kebersihan (sesuai janji ke peneliti):
#   - semua file hanya ditaruh di SATU folder kerja sementara /data/local/tmp/fer_bench (terpisah dari data pengguna);
#   - tidak membaca/menyalin data pribadi HP; yang diambil ke laptop hanya teks hasil pengukuran;
#   - ruang kosong HP kecil (±2,5 GB) -> model disalin SATU per SATU, diukur, lalu langsung dihapus;
#   - di akhir, folder kerja dihapus seluruhnya.
# Protokol (disamakan dengan pengukuran PC sejauh mungkin): CPU + XNNPACK (bawaan benchmark_model), 4 thread,
#   batch 1 (input 1x128x128x3, isi acak otomatis), 20 inferensi pemanasan + minimal 100 inferensi terukur,
#   jeda pendinginan 30 detik antarmodel; suhu baterai dicatat sebelum tiap pengukuran (kontrol throttling).
# DeiT-S dan ViT-B memerlukan operator TF Select (Erf/GELU) -> dijalankan dengan varian `benchmark_model_plus_flex`.
#
# Pemakaian (dari folder artikel2):
#   bash tahap6b_latensi/latensi_hp.sh <path adb.exe> <folder berisi android_aarch64_benchmark_model*>
# Keluaran: tahap6b_latensi/hasil_hp/<model>.txt (log mentah tiap model) + info_hp.txt
set -u
export MSYS_NO_PATHCONV=1      # Git Bash (Windows): jangan ubah path Android /data/... menjadi path Windows
ADB="$1"; BIN="$2"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# adb.exe adalah program Windows: path LAPTOP harus berformat Windows (D:/...), sedangkan path HP tetap /data/...
command -v cygpath >/dev/null && { ROOT="$(cygpath -m "$ROOT")"; BIN="$(cygpath -m "$BIN")"; }
MODEL_DIR="$ROOT/tahap6b_latensi/model_tflite"
OUT="$ROOT/tahap6b_latensi/hasil_hp"
HP=/data/local/tmp/fer_bench
mkdir -p "$OUT"

# ---- info perangkat (spesifikasi untuk artikel)
"$ADB" shell 'echo tanggal=$(date "+%Y-%m-%d %H:%M"); echo model=$(getprop ro.product.model); echo android=$(getprop ro.build.version.release); echo soc=$(getprop ro.soc.model); echo abi=$(getprop ro.product.cpu.abi); echo inti=$(nproc); echo maxfreq_kHz=$(cat /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq | tr "\n" " ")' > "$OUT/info_hp.txt"
echo "threads=4 warmup_runs=20 num_runs>=100 jeda=30s" >> "$OUT/info_hp.txt"

# ---- siapkan folder kerja + alat ukur
"$ADB" shell "mkdir -p $HP"
"$ADB" push "$BIN/android_aarch64_benchmark_model" "$HP/bm" >/dev/null
"$ADB" push "$BIN/android_aarch64_benchmark_model_plus_flex" "$HP/bm_flex" >/dev/null
"$ADB" shell "chmod 755 $HP/bm $HP/bm_flex"

# urutan: model kecil dulu (kalau ada masalah, ketahuan cepat)
MODELS="${3:-mobilenetv3_large_100 efficientnet_b0 resnet18 deit_small_patch16_224 vit_base_patch16_224}"  # argumen ke-3 opsional: daftar model
for m in $MODELS; do
  for f in "$MODEL_DIR/${m}"_*.tflite; do
    nama=$(basename "$f" .tflite)
    alat=bm; case "$m" in deit*|vit*) alat=bm_flex;; esac
    echo "=== $nama ($alat)"
    # pengaman: kalau alat ukur hilang dari HP (mis. terhapus proses lain), salin ulang sebelum mengukur
    if [ "$("$ADB" shell "[ -x $HP/$alat ] && echo ada")" != "ada" ]; then
      echo "   (alat ukur $alat tidak ada di HP -> disalin ulang)"
      "$ADB" shell "mkdir -p $HP"
      src=android_aarch64_benchmark_model; [ "$alat" = bm_flex ] && src=android_aarch64_benchmark_model_plus_flex
      "$ADB" push "$BIN/$src" "$HP/$alat" >/dev/null && "$ADB" shell "chmod 755 $HP/$alat"
    fi
    "$ADB" push "$f" "$HP/model.tflite" >/dev/null                     # salin 1 model
    suhu=$("$ADB" shell "dumpsys battery | grep temperature" | tr -dc '0-9')
    {
      echo "model_file=$nama alat=$alat suhu_baterai_dC=$suhu"
      "$ADB" shell "cd $HP && ./$alat --graph=model.tflite --num_threads=4 --warmup_runs=20 --num_runs=100 --min_secs=10 --report_peak_memory_footprint=true" 2>&1
    } > "$OUT/$nama.txt"
    grep -E "Inference \(avg\)|count=|Peak memory|ERROR|Failed" "$OUT/$nama.txt" | head -5
    "$ADB" shell "rm -f $HP/model.tflite"                                 # hapus model sebelum yang berikutnya
    sleep 30                                                            # jeda pendinginan
  done
done

# ---- bersihkan HP sepenuhnya
"$ADB" shell "rm -rf $HP" && echo "Folder kerja di HP sudah dihapus."
"$ADB" shell "ls /data/local/tmp" > "$OUT/sisa_tmp_setelah_bersih.txt" 2>&1
echo "Selesai. Log ada di $OUT"
