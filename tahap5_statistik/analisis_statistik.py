"""Tahap 5 artikel 2: analisis statistik hasil test FER+ (6 model).

Pertanyaan yang dijawab:
  1. Seberapa pasti angka kinerja tiap model?        -> interval kepercayaan 95% (bootstrap)
  2. Apakah beda antar model nyata atau kebetulan?    -> uji McNemar (akurasi) + bootstrap berpasangan (macro-F1),
                                                         dikoreksi Holm untuk 15 perbandingan
  3. Kelas emosi mana yang sulit?                     -> precision/recall/F1 per kelas + confusion matrix
  4. Apakah hasil bisa diulang?                       -> kesepakatan prediksi sesi 1 vs sesi 2 (seed 42)

Data masukan (probabilitas prediksi test yang disimpan train_fer.py):
  - Analisis utama : sesi 2 (Kaggle, seed 42) -> bobot model ini yang dipakai di Tahap 6 (ONNX/TFLite/latensi)
  - Replikasi      : sesi 1 (Colab, seed 42) -> kesimpulan diuji ulang pada run independen
  - Ringkasan 3 seed (sesi 1) dibaca dari ringkasan_test_18run.csv

Pemakaian (dari folder artikel2):
  python tahap5_statistik/analisis_statistik.py
Semua keluaran ditulis ke tahap5_statistik/hasil/.
"""
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")                     # simpan gambar ke file tanpa membuka jendela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

# ---------------------------------------------------------------- konfigurasi
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # folder artikel2
OUT = os.path.join(ROOT, "tahap5_statistik", "hasil")
SUMBER = {
    "sesi2": os.path.join(ROOT, "tahap4_training", "hasil_kaggle", "ekstrak", "hasil", "runs"),
    "sesi1": os.path.join(ROOT, "tahap4_training", "hasil_colab", "hasil", "runs"),
}
RINGKAS_3SEED = os.path.join(ROOT, "tahap4_training", "hasil_colab", "ringkasan_test_18run.csv")
MODELS = ["vit_base_patch16_224", "deit_small_patch16_224", "mobilevit_s",
          "efficientnet_b0", "mobilenetv3_large_100", "resnet18"]                # urut dari akurasi tertinggi (sesi 1)
NAMA = {"vit_base_patch16_224": "ViT-B/16", "deit_small_patch16_224": "DeiT-S/16", "mobilevit_s": "MobileViT-S",
        "efficientnet_b0": "EfficientNet-B0", "mobilenetv3_large_100": "MobileNetV3-L", "resnet18": "ResNet-18"}
KELAS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
KELAS_ID = ["Netral", "Senang", "Terkejut", "Sedih", "Marah", "Jijik", "Takut", "Meremehkan"]
K = len(KELAS)
B = 2000            # jumlah resampling bootstrap
SEED = 42           # seed bilangan acak bootstrap (agar hasil bisa diulang persis)
ALPHA = 0.05        # tingkat signifikansi


# ---------------------------------------------------------------- fungsi metrik (cepat, berbasis numpy)
def confusion(y, pred):
    """Confusion matrix K x K (baris = label benar, kolom = prediksi)."""
    return np.bincount(y * K + pred, minlength=K * K).reshape(K, K)


def metrik_dari_cm(cm):
    """Akurasi, macro-F1, balanced accuracy, dan P/R/F1 per kelas dari confusion matrix."""
    tp = np.diag(cm).astype(float)
    sup = cm.sum(1).astype(float)                    # jumlah citra per kelas (benar)
    prd = cm.sum(0).astype(float)                    # jumlah prediksi per kelas
    prec = np.divide(tp, prd, out=np.zeros(K), where=prd > 0)
    rec = np.divide(tp, sup, out=np.zeros(K), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    return {"acc": tp.sum() / cm.sum(), "macro_f1": f1.mean(), "bal_acc": rec[sup > 0].mean(),
            "prec": prec, "rec": rec, "f1": f1, "support": sup}


def macro_f1_batch(y, pred, idx):
    """Macro-F1 untuk banyak sampel bootstrap sekaligus. idx: B x N indeks resampling."""
    yy, pp = y[idx], pred[idx]                                         # B x N
    code = yy * K + pp + (np.arange(idx.shape[0])[:, None] * K * K)    # kode unik per (bootstrap, sel cm)
    cms = np.bincount(code.ravel(), minlength=idx.shape[0] * K * K).reshape(-1, K, K)
    tp = np.diagonal(cms, axis1=1, axis2=2).astype(float)
    sup, prd = cms.sum(2).astype(float), cms.sum(1).astype(float)
    prec = np.divide(tp, prd, out=np.zeros_like(tp), where=prd > 0)
    rec = np.divide(tp, sup, out=np.zeros_like(tp), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    bal = np.where(sup > 0, rec, np.nan)
    return f1.mean(1), np.nanmean(bal, 1)


def holm(pvals):
    """Koreksi Holm-Bonferroni: p terkoreksi untuk banyak perbandingan (mengontrol family-wise error)."""
    p = np.asarray(pvals)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])     # monoton naik
        adj[i] = min(1.0, running)
    return adj


# ---------------------------------------------------------------- muat prediksi
def muat(sesi):
    """Mengembalikan y_test (sama untuk semua model) dan dict model -> (prediksi kelas, probabilitas)."""
    P, y = {}, None
    for m in MODELS:
        d = np.load(os.path.join(SUMBER[sesi], f"{m}_s42", "probs.npz"))
        if y is None:
            y = d["y_test"].astype(int)
        assert np.array_equal(y, d["y_test"]), f"urutan y_test {m} berbeda"
        P[m] = (d["test"].argmax(1), d["test"])
    return y, P


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    y, P = muat("sesi2")
    y1, P1 = muat("sesi1")
    assert np.array_equal(y, y1), "label test sesi 1 dan sesi 2 berbeda"
    N = len(y)
    idx = rng.integers(0, N, size=(B, N))     # indeks bootstrap yang SAMA dipakai untuk semua model (berpasangan)

    # ---- 1) Kinerja tiap model + CI 95% bootstrap (persentil)
    rows, per_kelas, cms = [], [], {}
    boot = {}
    for m in MODELS:
        pred = P[m][0]
        cm = confusion(y, pred)
        cms[m] = cm
        mt = metrik_dari_cm(cm)
        benar = (pred == y).astype(float)
        acc_b = benar[idx].mean(1)                            # akurasi tiap sampel bootstrap
        mf1_b, bal_b = macro_f1_batch(y, pred, idx)
        boot[m] = {"acc": acc_b, "mf1": mf1_b, "benar": benar}
        ci = lambda a: np.percentile(a, [2.5, 97.5])
        rows.append({"model": NAMA[m], "akurasi": mt["acc"], "akurasi_CI_bawah": ci(acc_b)[0], "akurasi_CI_atas": ci(acc_b)[1],
                     "macro_F1": mt["macro_f1"], "macro_F1_CI_bawah": ci(mf1_b)[0], "macro_F1_CI_atas": ci(mf1_b)[1],
                     "balanced_acc": mt["bal_acc"], "balanced_acc_CI_bawah": ci(bal_b)[0], "balanced_acc_CI_atas": ci(bal_b)[1]})
        for k in range(K):
            per_kelas.append({"model": NAMA[m], "kelas": KELAS_ID[k], "support": int(mt["support"][k]),
                              "precision": mt["prec"][k], "recall": mt["rec"][k], "F1": mt["f1"][k]})
    df_ci = pd.DataFrame(rows)
    df_kelas = pd.DataFrame(per_kelas)

    # ---- 2) Uji berpasangan antar model (15 pasang)
    #   a) McNemar eksak: hanya citra yang dijawab benar oleh satu model saja (b, c) yang informatif;
    #      H0: kedua model sama akurat -> b ~ Binomial(b + c, 0,5).
    #   b) Bootstrap berpasangan selisih macro-F1 (indeks resampling sama untuk kedua model).
    pasang = []
    for a, b_ in itertools.combinations(MODELS, 2):
        ba, bb = boot[a]["benar"], boot[b_]["benar"]
        n_a_saja = int(((ba == 1) & (bb == 0)).sum())        # A benar, B salah
        n_b_saja = int(((ba == 0) & (bb == 1)).sum())        # A salah, B benar
        p_mc = binomtest(n_a_saja, n_a_saja + n_b_saja, 0.5).pvalue if (n_a_saja + n_b_saja) > 0 else 1.0
        d_mf1 = boot[a]["mf1"] - boot[b_]["mf1"]
        p_boot = min(1.0, 2 * min((d_mf1 <= 0).mean(), (d_mf1 >= 0).mean()))   # p dua sisi dari distribusi bootstrap
        pasang.append({"model_A": NAMA[a], "model_B": NAMA[b_],
                       "selisih_akurasi_A_min_B": ba.mean() - bb.mean(),
                       "A_benar_B_salah": n_a_saja, "A_salah_B_benar": n_b_saja, "p_McNemar": p_mc,
                       "selisih_macroF1_A_min_B": metrik_dari_cm(cms[a])["macro_f1"] - metrik_dari_cm(cms[b_])["macro_f1"],
                       "selisih_macroF1_CI_bawah": np.percentile(d_mf1, 2.5),
                       "selisih_macroF1_CI_atas": np.percentile(d_mf1, 97.5), "p_bootstrap_macroF1": p_boot})
    df_pair = pd.DataFrame(pasang)
    df_pair["p_McNemar_Holm"] = holm(df_pair["p_McNemar"])
    df_pair["p_bootstrap_macroF1_Holm"] = holm(df_pair["p_bootstrap_macroF1"])
    df_pair["akurasi_beda_signifikan"] = df_pair["p_McNemar_Holm"] < ALPHA
    df_pair["macroF1_beda_signifikan"] = df_pair["p_bootstrap_macroF1_Holm"] < ALPHA

    # ---- 3) Replikasi: ulangi uji McNemar pada sesi 1 dan bandingkan kesimpulannya
    rep = []
    for a, b_ in itertools.combinations(MODELS, 2):
        ba, bb = (P1[a][0] == y), (P1[b_][0] == y)
        n1, n2 = int((ba & ~bb).sum()), int((~ba & bb).sum())
        rep.append(binomtest(n1, n1 + n2, 0.5).pvalue if n1 + n2 else 1.0)
    df_pair["p_McNemar_Holm_sesi1"] = holm(rep)
    df_pair["kesimpulan_sama_sesi1"] = (df_pair["p_McNemar_Holm_sesi1"] < ALPHA) == df_pair["akurasi_beda_signifikan"]

    # ---- 4) Reproduktibilitas prediksi: sesi 1 vs sesi 2 untuk model yang sama
    rp = []
    for m in MODELS:
        p1, p2 = P1[m][0], P[m][0]
        po = (p1 == p2).mean()                                         # persentase prediksi sama
        pe = sum((p1 == k).mean() * (p2 == k).mean() for k in range(K))  # kesepakatan kebetulan
        rp.append({"model": NAMA[m], "akurasi_sesi1": (p1 == y).mean(), "akurasi_sesi2": (p2 == y).mean(),
                   "prediksi_sama_persen": 100 * po, "cohen_kappa_sesi1_vs_sesi2": (po - pe) / (1 - pe)})
    df_rep = pd.DataFrame(rp)

    # ---- 5) Ringkasan 3 seed (sesi 1) untuk tabel utama artikel
    df_3 = pd.read_csv(RINGKAS_3SEED)
    df_3["model"] = df_3["model"].map(NAMA)

    # ---- simpan CSV
    df_ci.to_csv(f"{OUT}/1_kinerja_CI95.csv", index=False)
    df_pair.to_csv(f"{OUT}/2_uji_berpasangan.csv", index=False)
    df_kelas.to_csv(f"{OUT}/3_per_kelas.csv", index=False)
    df_rep.to_csv(f"{OUT}/4_reproduktibilitas.csv", index=False)
    pd.DataFrame({NAMA[m]: cms[m].ravel() for m in MODELS}).to_csv(f"{OUT}/5_confusion_matrix_flat.csv", index=False)

    # ---- gambar: confusion matrix ternormalisasi per baris (recall), 6 model
    fig, axs = plt.subplots(2, 3, figsize=(19, 12))
    fig.subplots_adjust(wspace=0.55, hspace=0.45, right=0.86)   # jarak antar panel agar label tidak bertumpuk
    for ax, m in zip(axs.ravel(), MODELS):
        cmn = cms[m] / cms[m].sum(1, keepdims=True)
        im = ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
        for i in range(K):
            for j in range(K):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else "black")
        ax.set_xticks(range(K), KELAS_ID, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(K), KELAS_ID, fontsize=8)
        ax.set_title(f"{NAMA[m]} (acc {metrik_dari_cm(cms[m])['acc']:.3f})", fontsize=10)
        ax.set_xlabel("Prediksi", fontsize=8)
        ax.set_ylabel("Label benar", fontsize=8)
    cax = fig.add_axes([0.89, 0.3, 0.015, 0.4])                 # colorbar di kanan, di luar panel
    fig.colorbar(im, cax=cax, label="proporsi (recall per baris)")
    fig.suptitle("Confusion matrix ternormalisasi — test FER+ (n = 3.153), seed 42 sesi 2")
    fig.savefig(f"{OUT}/gambar_confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- gambar: akurasi & macro-F1 dengan CI 95%
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (kol, judul) in zip(axs, [("akurasi", "Akurasi"), ("macro_F1", "Macro-F1")]):
        yv = df_ci[kol].values
        err = [yv - df_ci[f"{kol}_CI_bawah"].values, df_ci[f"{kol}_CI_atas"].values - yv]
        ax.errorbar(range(len(MODELS)), yv, yerr=err, fmt="o", capsize=4, color="#1f4e79")
        ax.set_xticks(range(len(MODELS)), df_ci["model"], rotation=30, ha="right")
        ax.set_title(f"{judul} test + CI 95% (bootstrap {B}x)")
        ax.grid(axis="y", alpha=0.3)
    fig.savefig(f"{OUT}/gambar_kinerja_CI.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- laporan Excel
    with pd.ExcelWriter(f"{OUT}/laporan_tahap5.xlsx") as xw:
        pd.DataFrame({"Keterangan": [
            "Tahap 5 artikel 2 — analisis statistik hasil test FER+ (n = 3.153 citra, 8 kelas).",
            "Analisis utama: prediksi seed 42 sesi 2 (Kaggle) = bobot yang dipakai di Tahap 6. Replikasi: seed 42 sesi 1 (Colab).",
            f"CI 95%: bootstrap persentil {B} resampling (seed {SEED}); indeks resampling sama untuk semua model (berpasangan).",
            "Uji akurasi: McNemar eksak (binomial pada citra yang dijawab benar oleh satu model saja).",
            "Uji macro-F1: bootstrap berpasangan selisih macro-F1, p dua sisi.",
            f"Koreksi banyak perbandingan: Holm-Bonferroni untuk 15 pasang model, alpha = {ALPHA}.",
            "Sheet 3_seed: rata-rata ± simpangan baku 3 seed (sesi 1) — dipakai untuk tabel utama artikel.",
            "Dibuat oleh: tahap5_statistik/analisis_statistik.py"]}).to_excel(xw, sheet_name="Petunjuk", index=False)
        df_3.to_excel(xw, sheet_name="3_seed", index=False)
        df_ci.round(4).to_excel(xw, sheet_name="Kinerja_CI95", index=False)
        df_pair.round(6).to_excel(xw, sheet_name="Uji_berpasangan", index=False)
        df_kelas.round(4).to_excel(xw, sheet_name="Per_kelas", index=False)
        df_rep.round(4).to_excel(xw, sheet_name="Reproduktibilitas", index=False)
        for m in MODELS:
            pd.DataFrame(cms[m], index=KELAS_ID, columns=KELAS_ID).to_excel(xw, sheet_name=f"CM_{NAMA[m][:20]}".replace("/", "-"))

    # ---- ringkasan ke layar + JSON (untuk dicek ulang)
    ringkas = {"n_test": int(N), "bootstrap": B, "seed": SEED, "alpha": ALPHA,
               "kinerja": df_ci.round(4).to_dict("records"),
               "pasang_signifikan_akurasi": int(df_pair["akurasi_beda_signifikan"].sum()),
               "pasang_signifikan_macroF1": int(df_pair["macroF1_beda_signifikan"].sum()),
               "kesimpulan_McNemar_sama_dengan_sesi1": int(df_pair["kesimpulan_sama_sesi1"].sum())}
    json.dump(ringkas, open(f"{OUT}/ringkasan.json", "w"), indent=1, ensure_ascii=False)
    pd.set_option("display.width", 220)
    print(df_ci.round(4).to_string(index=False))
    print()
    print(df_pair[["model_A", "model_B", "selisih_akurasi_A_min_B", "A_benar_B_salah", "A_salah_B_benar",
                   "p_McNemar_Holm", "selisih_macroF1_A_min_B", "selisih_macroF1_CI_bawah", "selisih_macroF1_CI_atas",
                   "p_bootstrap_macroF1_Holm", "kesimpulan_sama_sesi1"]].round(4).to_string(index=False))
    print()
    print(df_rep.round(4).to_string(index=False))
    print()
    print(df_kelas.pivot(index="kelas", columns="model", values="F1").reindex(KELAS_ID)[[NAMA[m] for m in MODELS]]
          .round(3).to_string())


if __name__ == "__main__":
    main()
