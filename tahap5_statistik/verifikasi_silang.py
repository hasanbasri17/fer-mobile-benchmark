"""Verifikasi silang hasil analisis_statistik.py dengan pustaka independen.

Tujuan: memastikan angka di laporan Tahap 5 tidak salah hitung.
  - akurasi, macro-F1, balanced accuracy, F1 per kelas  -> dihitung ulang dengan scikit-learn
  - uji McNemar eksak                                  -> dihitung ulang dengan statsmodels
  - koreksi Holm                                        -> dihitung ulang dengan statsmodels.multipletests
Hasil perbandingan ditulis ke hasil/verifikasi_silang.txt.

Pemakaian (dari folder artikel2): python tahap5_statistik/verifikasi_silang.py
"""
import itertools
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tahap5_statistik", "hasil")
RUNS = {"sesi2": os.path.join(ROOT, "tahap4_training", "hasil_kaggle", "ekstrak", "hasil", "runs"),
        "sesi1": os.path.join(ROOT, "tahap4_training", "hasil_colab", "hasil", "runs")}
MODELS = ["vit_base_patch16_224", "deit_small_patch16_224", "mobilevit_s",
          "efficientnet_b0", "mobilenetv3_large_100", "resnet18"]
NAMA = {"vit_base_patch16_224": "ViT-B/16", "deit_small_patch16_224": "DeiT-S/16", "mobilevit_s": "MobileViT-S",
        "efficientnet_b0": "EfficientNet-B0", "mobilenetv3_large_100": "MobileNetV3-L", "resnet18": "ResNet-18"}

baris = []
ci = pd.read_csv(f"{OUT}/1_kinerja_CI95.csv").set_index("model")
pair = pd.read_csv(f"{OUT}/2_uji_berpasangan.csv")
kelas = pd.read_csv(f"{OUT}/3_per_kelas.csv")

# 1) metrik per model vs scikit-learn
pred, y = {}, None
for m in MODELS:
    d = np.load(os.path.join(RUNS["sesi2"], f"{m}_s42", "probs.npz"))
    y = d["y_test"]
    pred[m] = d["test"].argmax(1)
    acc = accuracy_score(y, pred[m])
    mf1 = f1_score(y, pred[m], average="macro", labels=range(8), zero_division=0)
    bal = balanced_accuracy_score(y, pred[m])
    f1k = f1_score(y, pred[m], average=None, labels=range(8), zero_division=0)
    r = ci.loc[NAMA[m]]
    ok = np.allclose([acc, mf1, bal], [r["akurasi"], r["macro_F1"], r["balanced_acc"]], atol=1e-9) and \
        np.allclose(f1k, kelas[kelas.model == NAMA[m]]["F1"].values, atol=1e-9)
    baris.append(f"{NAMA[m]:16s} sklearn acc {acc:.4f} mF1 {mf1:.4f} bal {bal:.4f} | cocok dengan laporan: {ok}")

# 2) McNemar eksak + Holm vs statsmodels (sesi 2 dan sesi 1)
for sesi, kolom in [("sesi2", "p_McNemar_Holm"), ("sesi1", "p_McNemar_Holm_sesi1")]:
    pr = {m: np.load(os.path.join(RUNS[sesi], f"{m}_s42", "probs.npz"))["test"].argmax(1) for m in MODELS}
    ps = []
    for a, b in itertools.combinations(MODELS, 2):
        ca, cb = pr[a] == y, pr[b] == y
        tab = [[int((ca & cb).sum()), int((ca & ~cb).sum())], [int((~ca & cb).sum()), int((~ca & ~cb).sum())]]
        ps.append(mcnemar(tab, exact=True).pvalue)
    holm = multipletests(ps, method="holm")[1]
    ok = np.allclose(holm, pair[kolom].values, atol=1e-9)
    baris.append(f"McNemar+Holm {sesi}: statsmodels cocok dengan laporan: {ok}")
    for (a, b), p in zip(itertools.combinations(MODELS, 2), holm):
        baris.append(f"   {NAMA[a]:16s} vs {NAMA[b]:16s} p_Holm = {p:.4g}")

teks = "\n".join(baris)
print(teks)
open(f"{OUT}/verifikasi_silang.txt", "w", encoding="utf-8").write(teks + "\n")
