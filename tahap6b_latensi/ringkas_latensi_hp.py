"""Tahap 6b (HP): merangkum log benchmark_model TFLite dari Redmi Note 9 Pro menjadi tabel + grafik.

Sumber: tahap6b_latensi/hasil_hp/<model>_<format>.txt (keluaran latensi_hp.sh).
Dari tiap log diambil baris statistik pengukuran utama (baris "count=..." TERAKHIR, yaitu fase terukur, bukan pemanasan):
  median, p5, p95, rata-rata, sd, min, jumlah inferensi; juga waktu inisialisasi, memori (delta footprint),
  dan suhu baterai sebelum pengukuran (kontrol throttling).
Akurasi digabung dari Tahap 6a (ringkasan_konversi.csv, format TFLite); MobileViT-S dari Tahap 6d (hasil_6d/). Untuk DeiT-S/ViT-B, akurasi TFLite tidak
terukur di Tahap 6a (interpreter tanpa op TF Select), jadi dikosongkan.
Pembanding PC: median ONNX Runtime FP32 dari hasil/latensi_pc.csv.
Pemakaian (dari folder artikel2): python tahap6b_latensi/ringkas_latensi_hp.py
Keluaran: tahap6b_latensi/hasil_hp/latensi_hp.csv, ringkasan_latensi_hp.csv, gambar_latensi_hp.png
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = os.path.join(ROOT, "tahap6b_latensi", "hasil_hp")
MODELS = ["resnet18", "mobilenetv3_large_100", "efficientnet_b0", "mobilevit_s", "deit_small_patch16_224", "vit_base_patch16_224"]
NAMA = {"resnet18": "ResNet-18", "mobilenetv3_large_100": "MobileNetV3-L", "efficientnet_b0": "EfficientNet-B0", "mobilevit_s": "MobileViT-S",
        "deit_small_patch16_224": "DeiT-S", "vit_base_patch16_224": "ViT-B"}
FMT = {"float32": "FP32", "float16": "FP16", "dynamic_range_quant": "INT8-bobot"}
FMT_6A = {"float32": "TFLite float32", "float16": "TFLite float16", "dynamic_range_quant": "TFLite dynamic_range_quant"}

rows = []
for f in sorted(glob.glob(os.path.join(H, "*.txt"))):
    b = os.path.basename(f)[:-4]
    m = next((x for x in MODELS if b.startswith(x + "_")), None)
    if not m:
        continue                                            # info_hp.txt dll.
    fmt = b[len(m) + 1:]
    t = open(f, encoding="utf-8", errors="replace").read()
    stat = re.findall(r"count=(\d+) first=\d+ curr=\d+ min=(\d+) max=(\d+) avg=([\d.]+) std=(\d+) p5=(\d+) median=(\d+) p95=(\d+)", t)
    r = {"model": m, "format": FMT.get(fmt, fmt), "file": b}
    if not stat:
        r["status"] = "gagal: " + " | ".join(l for l in t.splitlines() if re.search("ERROR|rror|Failed", l))[:200]
    else:
        n, mn, mx, avg, sd, p5, med, p95 = stat[-1]                  # fase terukur = baris count terakhir
        r.update(status="ok", n=int(n), median_ms=int(med) / 1000, p5_ms=int(p5) / 1000, p95_ms=int(p95) / 1000,
                 rata2_ms=float(avg) / 1000, sd_ms=int(sd) / 1000, min_ms=int(mn) / 1000)
        mi = re.search(r"Init: (\d+)", t)
        mm = re.search(r"overall=([\d.]+)", t)
        r["init_ms"] = int(mi.group(1)) / 1000 if mi else None
        r["memori_MB"] = float(mm.group(1)) if mm else None
    ms = re.search(r"suhu_baterai_dC=(\d+)", t)
    r["suhu_baterai_C"] = int(ms.group(1)) / 10 if ms else None
    r["ukuran_MB"] = os.path.getsize(os.path.join(ROOT, "tahap6b_latensi", "model_tflite", b + ".tflite")) / 2**20
    rows.append(r)
df = pd.DataFrame(rows)

# gabung akurasi Tahap 6a (TFLite) dan median PC ONNX Runtime FP32
ak = pd.read_csv(os.path.join(ROOT, "tahap6_konversi", "hasil_kaggle_v12", "tahap6", "ringkasan_konversi.csv"))
# MobileViT-S: akurasi TFLite dari Tahap 6d (litert-torch, PyTorch -> TFLite langsung)
p6c = os.path.join(ROOT, "tahap6_konversi", "hasil_6d", "ringkasan_konversi.csv")
if os.path.exists(p6c):
    ak = pd.concat([ak, pd.read_csv(p6c)], ignore_index=True)
inv = {v: k for k, v in FMT.items()}
df["akurasi"] = [ak.loc[(ak.model == r.model) & (ak.format == FMT_6A[inv[r.format]]), "akurasi"].squeeze()
                 if ((ak.model == r.model) & (ak.format == FMT_6A[inv[r.format]])).any() else None for r in df.itertuples()]
pc = pd.read_csv(os.path.join(ROOT, "tahap6b_latensi", "hasil", "latensi_pc.csv"))
df["pc_ort_fp32_median_ms"] = [pc.loc[(pc.model == r.model) & (pc.format == "FP32"), "median_ms"].squeeze() for r in df.itertuples()]
df.to_csv(os.path.join(H, "latensi_hp.csv"), index=False)

# tabel ringkas: baris = model, kolom = median per format
ok = df[df.status == "ok"]
ring = ok.pivot(index="model", columns="format", values="median_ms").reindex([m for m in MODELS if m in set(ok.model)])
ring = ring[[c for c in ["FP32", "FP16", "INT8-bobot"] if c in ring.columns]].rename(index=NAMA)
ring.to_csv(os.path.join(H, "ringkasan_latensi_hp.csv"))
pd.set_option("display.width", 220)
print(df[["model", "format", "status", "median_ms", "p95_ms", "n", "ukuran_MB", "akurasi", "suhu_baterai_C", "memori_MB"]].round(3).to_string(index=False))
print("\nMedian (ms) per format:\n", ring.round(2).to_string())

# grafik: median per model & format (skala log), galat = p5..p95
fig, ax = plt.subplots(figsize=(9, 4.5))
fmts = list(ring.columns)
lebar = 0.8 / len(fmts)
for i, fm in enumerate(fmts):
    sub = ok[ok.format == fm].set_index("model").reindex([m for m in MODELS if m in set(ok.model)])
    x = [j + i * lebar for j in range(len(sub))]
    ax.bar(x, sub.median_ms, width=lebar, label=fm,
           yerr=[sub.median_ms - sub.p5_ms, sub.p95_ms - sub.median_ms], capsize=2)
ax.set_xticks([j + lebar * (len(fmts) - 1) / 2 for j in range(len(ring))])
ax.set_xticklabels(ring.index, rotation=15)
ax.set_yscale("log")
ax.set_ylabel("latensi median per citra (ms, skala log)")
ax.set_title("Latensi TFLite di Redmi Note 9 Pro (Snapdragon 720G, CPU XNNPACK, 4 thread, batch 1)\ngalat = persentil 5–95")
ax.grid(axis="y", alpha=0.3)
ax.legend()
plt.savefig(os.path.join(H, "gambar_latensi_hp.png"), dpi=200, bbox_inches="tight")
print("Tersimpan di", H)
