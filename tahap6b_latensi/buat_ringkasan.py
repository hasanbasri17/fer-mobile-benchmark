"""Tahap 6b: koreksi pengukuran ulang + tabel ringkasan + grafik latensi PC (dari hasil/latensi_pc.csv).

Koreksi yang diterapkan (14 Nov 2026), karena beban CPU latar saat pengukuran pertama tinggi (>60%):
  - vit_base_patch16_224 / INT8 statis per-kanal QUInt8: median 30,51 ms (beban latar 76%) -> diukur ulang 23,82 ms
    (beban latar 28%). Nilai ulang dipakai; nilai awal disimpan di kolom catatan.
  - deit_small_patch16_224 / INT8 statis per-tensor QUInt8 (beban latar 63%): diukur ulang 9,65 ms (awal 9,50 ms) ->
    konsisten, nilai awal dipertahankan.
Pemakaian (dari folder artikel2): python tahap6b_latensi/buat_ringkasan.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tahap6b_latensi", "hasil")
MODELS = ["resnet18", "mobilenetv3_large_100", "efficientnet_b0", "mobilevit_s",
          "deit_small_patch16_224", "vit_base_patch16_224"]
NAMA = {"resnet18": "ResNet-18", "mobilenetv3_large_100": "MobileNetV3-L", "efficientnet_b0": "EfficientNet-B0",
        "mobilevit_s": "MobileViT-S", "deit_small_patch16_224": "DeiT-S", "vit_base_patch16_224": "ViT-B"}

df = pd.read_csv(f"{OUT}/latensi_pc.csv")
if "catatan" not in df:
    df["catatan"] = ""
    k = (df.model == "vit_base_patch16_224") & (df.format == "INT8 statis per-kanal QUInt8")
    df.loc[k, "catatan"] = "diukur ulang (beban latar awal 76%); nilai awal median 30,51 ms, p90 42,06 ms"
    df.loc[k, ["median_ms", "p90_ms", "throughput_cps", "beban_cpu_latar_persen"]] = [23.82, 26.43, 1000 / 23.82, 28.3]
    k2 = (df.model == "deit_small_patch16_224") & (df.format == "INT8 statis per-tensor QUInt8")
    df.loc[k2, "catatan"] = "diukur ulang (beban latar awal 63%): median 9,65 ms -> konsisten"
    df.to_csv(f"{OUT}/latensi_pc.csv", index=False)

# ---- tabel ringkasan untuk artikel: FP32, FP16, dan INT8 ONNX Runtime yang paling akurat per model
baris = []
for m in MODELS:
    s = df[df.model == m].set_index("format")
    i8 = s[s.index.str.startswith("INT8")]
    # Aturan pemilihan INT8: di antara varian yang akurasinya turun <= 1,5 poin dari FP32, pilih yang TERCEPAT;
    # bila tidak ada yang memenuhi, pilih yang paling akurat.
    layak = i8[i8["akurasi"] >= s.loc["FP32", "akurasi"] - 0.015]
    terbaik = layak["median_ms"].idxmin() if len(layak) else i8["akurasi"].idxmax()
    baris.append({"model": NAMA[m],
                  "FP32_ms": s.loc["FP32", "median_ms"], "FP32_akurasi": s.loc["FP32", "akurasi"], "FP32_MB": s.loc["FP32", "ukuran_MB"],
                  "FP16_ms": s.loc["FP16", "median_ms"], "FP16_akurasi": s.loc["FP16", "akurasi"], "FP16_MB": s.loc["FP16", "ukuran_MB"],
                  "INT8_terbaik": terbaik, "INT8_ms": s.loc[terbaik, "median_ms"], "INT8_akurasi": s.loc[terbaik, "akurasi"],
                  "INT8_MB": s.loc[terbaik, "ukuran_MB"], "percepatan_INT8_vs_FP32": s.loc["FP32", "median_ms"] / s.loc[terbaik, "median_ms"]})
ring = pd.DataFrame(baris)
ring.to_csv(f"{OUT}/ringkasan_latensi_pc.csv", index=False)
pd.set_option("display.width", 250)
print(ring.round(3).to_string(index=False))

# ---- grafik 1: latensi median per model & format
URUT_FMT = ["FP32", "FP16", "INT8 statis per-kanal", "INT8 statis per-kanal QUInt8",
            "INT8 statis per-tensor QUInt8", "INT8 dinamis MatMul/Gemm"]          # urutan legenda tetap
piv = df.pivot(index="model", columns="format", values="median_ms").reindex(MODELS)[URUT_FMT].rename(index=NAMA)
ak = df.pivot(index="model", columns="format", values="akurasi").reindex(MODELS)[URUT_FMT]
ax = piv.plot.bar(figsize=(12, 5), logy=True, width=0.85)
# Batang bergaris miring = akurasi turun > 1,5 poin dari FP32 (cepat tetapi tidak layak dipakai)
for j, kont in enumerate(ax.containers):
    for i, bar in enumerate(kont):
        if ak.iloc[i, j] < ak.iloc[i, 0] - 0.015:
            bar.set_hatch("///")
            bar.set_alpha(0.45)
ax.set_ylabel("latensi median per citra (ms, skala log)")
ax.set_title("Latensi inferensi ONNX Runtime — CPU Intel i3-12100 (4 thread), batch 1\n"
             "(batang bergaris pudar = akurasi turun > 1,5 poin dari FP32)")
# Legenda dibuat manual (warna polos) agar tidak ikut mewarisi arsiran batang pertama
from matplotlib.patches import Patch
warna = [k.patches[0].get_facecolor()[:3] for k in ax.containers]
h = [Patch(facecolor=c, label=f) for c, f in zip(warna, URUT_FMT)]
h.append(Patch(facecolor="white", edgecolor="black", hatch="///", label="akurasi turun > 1,5 poin (tidak layak)"))
ax.legend(handles=h, fontsize=7)
ax.grid(axis="y", alpha=0.3)
plt.xticks(rotation=15)
plt.savefig(f"{OUT}/gambar_latensi_pc.png", dpi=200, bbox_inches="tight")
plt.close()

# ---- grafik 2: trade-off akurasi vs latensi (FP32, FP16, INT8 terbaik)
fig, ax = plt.subplots(figsize=(9, 5.5))
for kol, mk, lab in [("FP32", "o", "FP32"), ("FP16", "s", "FP16"), ("INT8", "^", "INT8 terbaik (ORT)")]:
    ax.scatter(ring[f"{kol}_ms"], ring[f"{kol}_akurasi"], marker=mk, s=60, label=lab)
for _, r in ring.iterrows():
    ax.annotate(r.model, (r.FP32_ms, r.FP32_akurasi), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.plot([r.FP32_ms, r.INT8_ms], [r.FP32_akurasi, r.INT8_akurasi], color="gray", lw=0.6, ls=":")
ax.set_xscale("log")
ax.set_xlabel("latensi median per citra (ms, skala log) — CPU i3-12100")
ax.set_ylabel("akurasi test FER+ (n = 3.153)")
ax.set_title("Trade-off akurasi vs latensi")
ax.grid(alpha=0.3)
ax.legend()
plt.savefig(f"{OUT}/gambar_akurasi_vs_latensi_pc.png", dpi=200, bbox_inches="tight")
plt.close()
print("grafik & ringkasan disimpan di", OUT)
