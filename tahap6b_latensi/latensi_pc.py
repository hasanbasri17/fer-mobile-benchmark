"""Tahap 6b artikel 2: pengukuran latensi inferensi di CPU PC (ONNX Runtime) untuk 6 model x semua format ONNX.

Apa yang diukur:
  Waktu SATU inferensi (1 citra 1x3x128x128 yang sudah dipra-proses) -- kondisi pemakaian nyata di aplikasi:
  1 wajah per frame. Pra-pemrosesan (resize 48->128, normalisasi) TIDAK termasuk (sama untuk semua model).

Prosedur (identik untuk semua model/format):
  1. Muat model ke InferenceSession (CPUExecutionProvider, optimasi graf penuh, intra-op = 4 thread = jumlah inti fisik,
     eksekusi sekuensial). Waktu muat dicatat terpisah.
  2. Pemanasan 20 inferensi (tidak dicatat): cache, alokasi memori, JIT kernel.
  3. Pengukuran: N inferensi berturut-turut (N = 200, dibatasi maksimal ~60 detik per konfigurasi, minimal 30),
     masing-masing diukur dengan time.perf_counter().
  4. Statistik: median (utama), persentil 90, rata-rata, simpangan baku, minimum, throughput = 1000 / median.
  5. Memori: kenaikan RSS proses saat model dimuat + dijalankan (perkiraan kebutuhan RAM model).
  Input = tensor acak tetap (seed 42); latensi tidak bergantung pada isi citra.
  Setiap konfigurasi dijalankan di PROSES TERPISAH (bersih, tidak saling memengaruhi memori/cache).

Pemakaian (dari folder artikel2):
  python tahap6b_latensi/latensi_pc.py --models_dir <folder berisi tahap6/<model>/*.onnx> [--threads 4]
Keluaran: tahap6b_latensi/hasil/
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

MODELS = ["resnet18", "mobilenetv3_large_100", "efficientnet_b0", "mobilevit_s",
          "deit_small_patch16_224", "vit_base_patch16_224"]
# nama format -> pola nama file di tahap6/<model>/
FORMAT = {"FP32": "{m}_statis.onnx", "FP16": "{m}_ort_fp16.onnx",
          "INT8 statis per-kanal": "{m}_ort_int8_statis.onnx",
          "INT8 statis per-kanal QUInt8": "{m}_ort_int8_pp_minmax_u8.onnx",
          "INT8 statis per-tensor QUInt8": "{m}_ort_int8_pp_minmax_u8_pertensor.onnx",
          "INT8 dinamis MatMul/Gemm": "{m}_ort_int8_bobot_matmul.onnx"}
# nama format -> nama varian di ringkasan_konversi.csv (untuk menggabungkan akurasi)
FORMAT_AKURASI = {"FP32": "ONNX Runtime fp32_statis", "FP16": "ONNX Runtime fp16",
                  "INT8 statis per-kanal": "ONNX Runtime int8_statis",
                  "INT8 statis per-kanal QUInt8": "ONNX Runtime int8_pp_minmax_u8",
                  "INT8 statis per-tensor QUInt8": "ONNX Runtime int8_pp_minmax_u8_pertensor",
                  "INT8 dinamis MatMul/Gemm": "ONNX Runtime int8_bobot_matmul"}


def ukur_satu(path, threads, warmup, n_maks, batas_detik):
    """Mode proses-anak: ukur latensi satu file ONNX, cetak JSON hasil."""
    import onnxruntime as ort
    import psutil
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t0 = time.perf_counter()
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    t_muat = time.perf_counter() - t0
    x = np.random.default_rng(42).standard_normal((1, 3, 128, 128)).astype(np.float32)
    feed = {sess.get_inputs()[0].name: x}
    for _ in range(warmup):                                  # pemanasan, tidak dicatat
        sess.run(None, feed)
    waktu, mulai = [], time.perf_counter()
    while len(waktu) < n_maks and (time.perf_counter() - mulai < batas_detik or len(waktu) < 30):
        t = time.perf_counter()
        sess.run(None, feed)
        waktu.append((time.perf_counter() - t) * 1000)      # milidetik
    w = np.array(waktu)
    hasil = {"n_ukur": int(len(w)), "median_ms": float(np.median(w)), "p90_ms": float(np.percentile(w, 90)),
             "rata2_ms": float(w.mean()), "sd_ms": float(w.std(ddof=1)), "min_ms": float(w.min()),
             "throughput_cps": float(1000 / np.median(w)), "muat_model_s": float(t_muat),
             "ram_tambahan_MB": float((proc.memory_info().rss - rss0) / 2**20)}
    print("HASIL_JSON " + json.dumps(hasil), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_dir", help="folder yang berisi subfolder <model>/ dengan file .onnx")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batas_detik", type=float, default=60)
    ap.add_argument("--akurasi_csv", default=None, help="ringkasan_konversi.csv (Tahap 6a) untuk menggabungkan akurasi")
    ap.add_argument("--ukur_satu")                               # internal: mode proses-anak
    a = ap.parse_args()
    if a.ukur_satu:
        ukur_satu(a.ukur_satu, a.threads, a.warmup, a.n, a.batas_detik)
        return

    import pandas as pd
    import psutil
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(root, "tahap6b_latensi", "hasil")
    os.makedirs(out, exist_ok=True)
    import onnxruntime as ort
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    info = {"tanggal": time.strftime("%Y-%m-%d %H:%M"), "cpu": platform.processor(),
            "inti_fisik": psutil.cpu_count(logical=False), "thread_logis": psutil.cpu_count(),
            "ram_GB": round(psutil.virtual_memory().total / 2**30, 1), "os": platform.platform(),
            "python": platform.python_version(), "onnxruntime": ort.__version__,
            "intra_op_threads": a.threads, "warmup": a.warmup, "n_maks": a.n, "batas_detik": a.batas_detik}
    print(json.dumps(info, indent=1), flush=True)

    rows = []
    for m in MODELS:
        for fmt, pola in FORMAT.items():
            f = os.path.join(a.models_dir, m, pola.format(m=m))
            if not os.path.exists(f):
                print(f"   (lewati: {os.path.basename(f)} tidak ada)", flush=True)
                continue
            beban = psutil.cpu_percent(interval=1)                # beban CPU latar sebelum mengukur (kontrol kualitas)
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--ukur_satu", f, "--threads", str(a.threads),
                                "--warmup", str(a.warmup), "--n", str(a.n), "--batas_detik", str(a.batas_detik)],
                               capture_output=True, text=True)
            baris = [l for l in r.stdout.splitlines() if l.startswith("HASIL_JSON ")]
            if r.returncode != 0 or not baris:
                rows.append({"model": m, "format": fmt, "status": f"gagal: {r.stderr[-200:]}"})
                print(f"{m:24s} {fmt:30s} GAGAL", flush=True)
                continue
            h = json.loads(baris[-1][len("HASIL_JSON "):])
            rows.append({"model": m, "format": fmt, "ukuran_MB": os.path.getsize(f) / 2**20,
                         "beban_cpu_latar_persen": beban, "status": "ok", **h})
            print(f"{m:24s} {fmt:30s} median {h['median_ms']:8.2f} ms | p90 {h['p90_ms']:8.2f} | "
                  f"{h['throughput_cps']:7.1f} citra/dtk | n={h['n_ukur']} | latar {beban:.0f}%", flush=True)
    df = pd.DataFrame(rows)

    if a.akurasi_csv and os.path.exists(a.akurasi_csv):         # gabungkan akurasi dari Tahap 6a
        ak = pd.read_csv(a.akurasi_csv)
        df["format_6a"] = df["format"].map(FORMAT_AKURASI)
        df = df.merge(ak[["model", "format", "akurasi", "macro_f1"]].rename(columns={"format": "format_6a"}),
                      on=["model", "format_6a"], how="left").drop(columns="format_6a")
    df.to_csv(f"{out}/latensi_pc.csv", index=False)
    json.dump(info, open(f"{out}/info_pc.json", "w"), indent=1)

    # Grafik 1: latensi median per model & format (skala log)
    ok = df[df.status == "ok"]
    piv = ok.pivot(index="model", columns="format", values="median_ms").reindex(MODELS)
    ax = piv.plot.bar(figsize=(12, 5), logy=True, width=0.85)
    ax.set_ylabel("latensi median per citra (ms, skala log)")
    ax.set_title(f"Latensi ONNX Runtime CPU — {info['cpu'] or 'CPU'} ({a.threads} thread), batch 1")
    ax.legend(fontsize=7)
    plt.xticks(rotation=20)
    plt.savefig(f"{out}/gambar_latensi_pc.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Grafik 2: akurasi vs latensi (trade-off) untuk FP32 dan FP16
    if "akurasi" in ok:
        fig, ax = plt.subplots(figsize=(8, 5))
        for fmt, mk in [("FP32", "o"), ("FP16", "s")]:
            s = ok[ok.format == fmt]
            ax.scatter(s.median_ms, s.akurasi, marker=mk, label=fmt)
            for _, r_ in s.iterrows():
                ax.annotate(r_.model.split("_")[0], (r_.median_ms, r_.akurasi), fontsize=7, xytext=(3, 3),
                            textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("latensi median (ms, skala log)")
        ax.set_ylabel("akurasi test FER+")
        ax.set_title("Trade-off akurasi vs latensi (CPU PC)")
        ax.grid(alpha=0.3)
        ax.legend()
        plt.savefig(f"{out}/gambar_akurasi_vs_latensi_pc.png", dpi=200, bbox_inches="tight")
        plt.close()
    print("\nSelesai. Hasil di", out, flush=True)


if __name__ == "__main__":
    main()
