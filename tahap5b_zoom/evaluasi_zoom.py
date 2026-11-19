"""Tahap 5b artikel 2: evaluasi lintas domain pada frame Zoom (test set eksternal, label 3 anotator).

Tujuan: mengukur seberapa baik 6 model (dilatih pada FER+) mengenali ekspresi pada rekaman Zoom
peserta e-learning yang sebenarnya — kondisi berbeda dari FER+ (kamera laptop, resolusi kecil, pencahayaan rumah).

Alur:
  1. Baca label final Tahap 1 (127 frame; 115 dipakai, 12 "Tidak Jelas" hanya dicatat prediksinya).
  2. Deteksi wajah dengan Haar cascade bawaan OpenCV (frontal face, deterministik, tanpa unduhan model),
     ambil wajah terbesar, potong persegi dengan margin (faktor skala), ubah ke grayscale 48x48
     -> format yang sama dengan citra FER2013.
  3. Prediksi dengan 6 model (bobot seed 42 sesi 2) memakai pra-pemrosesan IDENTIK dengan training
     (fungsi build() dan prep() diimpor langsung dari train_fer.py).
  4. Metrik: akurasi + CI 95% bootstrap, recall per kelas, macro-F1 (kelas yang ada), Cohen kappa,
     distribusi prediksi, uji McNemar berpasangan + Holm.
  5. Analisis sensitivitas: faktor skala crop 1,0 / 1,2 / 1,4 (apakah kesimpulan bergantung pada cara crop?).

Semua dijalankan di laptop (CPU) karena frame berisi wajah peserta -> data tidak keluar dari laptop.
Pemakaian (dari folder artikel2): python tahap5b_zoom/evaluasi_zoom.py
Keluaran: tahap5b_zoom/hasil/
"""
import itertools
import json
import os
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

# ---------------------------------------------------------------- lokasi file
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))                 # folder artikel2
EKSEKUSI = os.path.dirname(ROOT)
LABEL = os.path.join(ROOT, "tahap1_konsolidasi_label", "label_final.csv")
FRAME_DIR = os.environ.get("FER_VALIDASI_DIR", "data_validasi_rahasia")  # data validasi TIDAK dibagikan      # File_Gambar relatif ke sini
RUNS = os.path.join(ROOT, "tahap4_training", "hasil_kaggle", "ekstrak", "hasil", "runs")
OUT = os.path.join(ROOT, "tahap5b_zoom", "hasil")
sys.path.insert(0, os.path.join(ROOT, "tahap4_training"))
from train_fer import build, prep                     # noqa: E402  (pra-pemrosesan sama persis dengan training)

MODELS = ["vit_base_patch16_224", "deit_small_patch16_224", "mobilevit_s",
          "efficientnet_b0", "mobilenetv3_large_100", "resnet18"]
NAMA = {"vit_base_patch16_224": "ViT-B/16", "deit_small_patch16_224": "DeiT-S/16", "mobilevit_s": "MobileViT-S",
        "efficientnet_b0": "EfficientNet-B0", "mobilenetv3_large_100": "MobileNetV3-L", "resnet18": "ResNet-18"}
KELAS_ID = ["Netral", "Senang", "Terkejut", "Sedih", "Marah", "Jijik", "Takut", "Meremehkan"]   # urutan = indeks FER+
SKALA_UTAMA = 1.2                    # sisi crop = 1,2 x sisi kotak wajah (margin dahi-dagu mirip FER2013)
SKALA_UJI = [1.0, 1.2, 1.4]          # analisis sensitivitas
B, SEED, ALPHA = 2000, 42, 0.05


# ---------------------------------------------------------------- crop wajah
DETEKTOR = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def deteksi_wajah(bgr):
    """Mengembalikan kotak wajah terbesar (x, y, w, h) atau None jika tidak ada wajah."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    s = min(gray.shape)
    boxes = DETEKTOR.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=5, minSize=(int(0.2 * s), int(0.2 * s)))
    if len(boxes) == 0:
        return None
    return max(boxes, key=lambda b: b[2] * b[3])          # wajah terbesar = peserta pemilik tile


def crop48(bgr, box, skala):
    """Potong persegi berpusat di wajah (sisi = skala x sisi kotak), grayscale, resize ke 48x48 (format FER2013).
    Bagian di luar gambar diisi dengan mereplikasi tepi."""
    x, y, w, h = box
    cx, cy, half = x + w / 2, y + h / 2, skala * max(w, h) / 2
    x0, y0, x1, y1 = int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half))
    pad = max(0, -x0, -y0, x1 - bgr.shape[1], y1 - bgr.shape[0])
    img = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else bgr
    face = img[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- metrik
def metrik(y, pred, kelas_ada):
    """Akurasi, macro-F1 & balanced acc atas kelas yang ADA di label benar, recall per kelas, Cohen kappa."""
    acc = (pred == y).mean()
    rec, f1 = {}, []
    for k in kelas_ada:
        tp = ((pred == k) & (y == k)).sum()
        r = tp / (y == k).sum()
        p = tp / (pred == k).sum() if (pred == k).sum() else 0.0
        rec[KELAS_ID[k]] = r
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    po, pe = acc, sum((y == k).mean() * (pred == k).mean() for k in range(8))
    return {"akurasi": acc, "macro_F1_kelas_ada": float(np.mean(f1)), "balanced_acc": float(np.mean(list(rec.values()))),
            "cohen_kappa": (po - pe) / (1 - pe), **{f"recall_{k}": v for k, v in rec.items()}}


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    t0 = time.time()
    os.makedirs(f"{OUT}/crops", exist_ok=True)
    torch.set_num_threads(4)
    lab = pd.read_csv(LABEL, encoding="utf-8-sig")

    # ---- 1) deteksi wajah + crop untuk semua frame dan semua skala
    crops, info = {s: [] for s in SKALA_UJI}, []
    for _, r in lab.iterrows():
        bgr = cv2.imread(os.path.join(FRAME_DIR, r["File_Gambar"]))
        box = deteksi_wajah(bgr)
        info.append({"No": r["No"], "File_Gambar": r["File_Gambar"], "Label_Final": r["Label_Final"],
                     "Dipakai_Test_Set": r["Dipakai_Test_Set"], "wajah_terdeteksi": box is not None,
                     "kotak_wajah": None if box is None else [int(v) for v in box]})
        for s in SKALA_UJI:
            crops[s].append(None if box is None else crop48(bgr, box, s))
        if box is not None:
            cv2.imwrite(f"{OUT}/crops/{int(r['No']):03d}.png", crops[SKALA_UTAMA][-1])
    info = pd.DataFrame(info)
    ok = info["wajah_terdeteksi"].values
    print(f"wajah terdeteksi: {ok.sum()}/{len(ok)}")

    # ---- 2) prediksi 6 model (CPU, tanpa augmentasi) untuk setiap skala
    probs = {s: {} for s in SKALA_UJI}
    for m in MODELS:
        model, mean, std = build(m, 128, 8, False)                    # arsitektur sama, tanpa unduh bobot pretrained
        model.load_state_dict(torch.load(os.path.join(RUNS, f"{m}_s42", "best.pt"), map_location="cpu"))
        model.eval()
        for s in SKALA_UJI:
            X = torch.from_numpy(np.stack([c for c in crops[s] if c is not None]).astype(np.uint8))
            with torch.no_grad():
                p = model(prep(X, 128, mean, std, False)).softmax(1).numpy()
            full = np.full((len(ok), 8), np.nan)
            full[ok] = p
            probs[s][m] = full
        print(f"  {NAMA[m]} selesai ({time.time() - t0:.0f} dtk)")

    # ---- 3) evaluasi pada frame test (Dipakai_Test_Set == Ya dan wajah terdeteksi)
    peta = {k: i for i, k in enumerate(KELAS_ID)}
    pakai = (info["Dipakai_Test_Set"] == "Ya").values & ok
    y = info.loc[pakai, "Label_Final"].map(peta).values.astype(int)
    kelas_ada = sorted(set(y))
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(y), size=(B, len(y)))

    hasil, sens, per_frame, dist = [], [], info.copy(), []
    for s in SKALA_UJI:
        for m in MODELS:
            pred = np.nanargmax(np.nan_to_num(probs[s][m], nan=-1), 1)[pakai]
            mt = metrik(y, pred, kelas_ada)
            if s == SKALA_UTAMA:
                benar = (pred == y).astype(float)[idx].mean(1)
                hasil.append({"model": NAMA[m], "n_frame": len(y), **mt,
                              "akurasi_CI_bawah": np.percentile(benar, 2.5), "akurasi_CI_atas": np.percentile(benar, 97.5)})
                cnt = np.bincount(pred, minlength=8)
                dist.append({"model": NAMA[m], **{KELAS_ID[k]: int(cnt[k]) for k in range(8)}})
                pf = np.full(len(info), "", dtype=object)
                pf[ok] = [KELAS_ID[k] for k in np.nanargmax(np.nan_to_num(probs[s][m][ok], nan=-1), 1)]
                per_frame[f"pred_{NAMA[m]}"] = pf
            sens.append({"skala_crop": s, "model": NAMA[m], "akurasi": mt["akurasi"],
                         "macro_F1_kelas_ada": mt["macro_F1_kelas_ada"], "recall_Netral": mt["recall_Netral"],
                         "recall_Senang": mt.get("recall_Senang", np.nan)})
    # Baseline pembanding: "selalu menebak Netral" (kelas mayoritas). Karena ~90% frame Netral,
    # akurasi saja menyesatkan -> model baru bermakna jika mengalahkan baseline ini (lihat juga Cohen kappa).
    base = np.zeros_like(y)
    bb = (base == y).astype(float)[idx].mean(1)
    hasil.append({"model": "Baseline: selalu Netral", "n_frame": len(y), **metrik(y, base, kelas_ada),
                  "akurasi_CI_bawah": np.percentile(bb, 2.5), "akurasi_CI_atas": np.percentile(bb, 97.5)})
    df = pd.DataFrame(hasil)
    df_sens = pd.DataFrame(sens).pivot(index="model", columns="skala_crop", values="akurasi").loc[[NAMA[m] for m in MODELS]]
    df_dist = pd.DataFrame(dist)

    # distribusi label benar sebagai pembanding
    gt_cnt = np.bincount(y, minlength=8)
    df_dist = pd.concat([pd.DataFrame([{"model": "LABEL ANOTATOR", **{KELAS_ID[k]: int(gt_cnt[k]) for k in range(8)}}]), df_dist])

    # ---- 4) uji McNemar berpasangan + Holm (skala utama)
    pr = {m: np.nanargmax(np.nan_to_num(probs[SKALA_UTAMA][m], nan=-1), 1)[pakai] for m in MODELS}
    pasang = []
    for a, b in itertools.combinations(MODELS, 2):
        ca, cb = pr[a] == y, pr[b] == y
        n1, n2 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        pasang.append({"model_A": NAMA[a], "model_B": NAMA[b], "selisih_akurasi": ca.mean() - cb.mean(),
                       "A_benar_B_salah": n1, "A_salah_B_benar": n2,
                       "p_McNemar": binomtest(n1, n1 + n2, 0.5).pvalue if n1 + n2 else 1.0})
    # setiap model juga dibandingkan dengan baseline "selalu Netral" (masuk ke koreksi Holm yang sama)
    for a in MODELS:
        ca, cb = pr[a] == y, base == y
        n1, n2 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        pasang.append({"model_A": NAMA[a], "model_B": "Baseline: selalu Netral", "selisih_akurasi": ca.mean() - cb.mean(),
                       "A_benar_B_salah": n1, "A_salah_B_benar": n2,
                       "p_McNemar": binomtest(n1, n1 + n2, 0.5).pvalue if n1 + n2 else 1.0})
    df_pair = pd.DataFrame(pasang)
    df_pair["p_McNemar_Holm"] = holm(df_pair["p_McNemar"])
    df_pair["beda_signifikan"] = df_pair["p_McNemar_Holm"] < ALPHA

    # ---- simpan tabel
    df.to_csv(f"{OUT}/1_kinerja_zoom.csv", index=False)
    df_pair.to_csv(f"{OUT}/2_uji_berpasangan_zoom.csv", index=False)
    df_dist.to_csv(f"{OUT}/3_distribusi_prediksi.csv", index=False)
    df_sens.to_csv(f"{OUT}/4_sensitivitas_skala_crop.csv")
    per_frame.to_csv(f"{OUT}/5_prediksi_per_frame.csv", index=False)
    with pd.ExcelWriter(f"{OUT}/laporan_tahap5b.xlsx") as xw:
        pd.DataFrame({"Keterangan": [
            "Tahap 5b — evaluasi lintas domain pada frame Zoom (label final 3 anotator, Tahap 1).",
            f"Frame dievaluasi: {len(y)} (label != Tidak Jelas dan wajah terdeteksi). Wajah terdeteksi: {ok.sum()}/{len(ok)} frame.",
            f"Crop: Haar cascade OpenCV {cv2.__version__}, wajah terbesar, persegi {SKALA_UTAMA} x sisi kotak, grayscale 48x48.",
            "Model: bobot seed 42 sesi 2 (Kaggle); pra-pemrosesan identik dengan training (build/prep dari train_fer.py).",
            "Macro-F1 & balanced acc dihitung atas kelas yang ADA di label (Netral, Senang, Terkejut, Marah).",
            "Kelas Terkejut dan Marah masing-masing hanya 1 frame -> recall kelas ini tidak dapat diinterpretasi.",
            f"CI 95% akurasi: bootstrap {B}x (seed {SEED}). Uji beda: McNemar eksak + Holm (21 perbandingan), alpha {ALPHA}.",
            "Baseline 'selalu Netral' disertakan karena ~90% frame berlabel Netral; Cohen kappa = kesepakatan di atas kebetulan.",
            "Dibuat oleh: tahap5b_zoom/evaluasi_zoom.py"]}).to_excel(xw, sheet_name="Petunjuk", index=False)
        df.round(4).to_excel(xw, sheet_name="Kinerja", index=False)
        df_dist.to_excel(xw, sheet_name="Distribusi_prediksi", index=False)
        df_pair.round(6).to_excel(xw, sheet_name="Uji_berpasangan", index=False)
        df_sens.round(4).to_excel(xw, sheet_name="Sensitivitas_crop")
        per_frame.to_excel(xw, sheet_name="Per_frame", index=False)

    # ---- gambar 1: lembar kontak crop (untuk pemeriksaan visual) + label anotator
    n = len(info)
    cols = 16
    fig, axs = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(cols * 1.1, np.ceil(n / cols) * 1.35))
    for ax in axs.ravel():
        ax.axis("off")
    for i, ax in zip(range(n), axs.ravel()):
        c = crops[SKALA_UTAMA][i]
        if c is not None:
            ax.imshow(c, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"#{info.No[i]} {info.Label_Final[i][:6]}" + ("" if ok[i] else " (no face)"), fontsize=6)
    fig.suptitle(f"Crop wajah 48x48 (skala {SKALA_UTAMA}) — label final anotator", fontsize=10)
    fig.savefig(f"{OUT}/gambar_lembar_kontak_crop.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- gambar 2: distribusi prediksi vs label
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.12
    for j, (_, r) in enumerate(df_dist.iterrows()):
        ax.bar(np.arange(8) + (j - 3) * w, [r[k] for k in KELAS_ID], w, label=r["model"],
               color="black" if r["model"] == "LABEL ANOTATOR" else None)
    ax.set_xticks(range(8), KELAS_ID)
    ax.set_ylabel("jumlah frame")
    ax.set_title(f"Distribusi prediksi model vs label anotator (n = {len(y)} frame Zoom)")
    ax.legend(fontsize=8, ncol=4)
    fig.savefig(f"{OUT}/gambar_distribusi_prediksi.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- gambar 3: akurasi Zoom vs akurasi FER+ (penurunan lintas domain)
    ferplus = pd.read_csv(os.path.join(ROOT, "tahap5_statistik", "hasil", "1_kinerja_CI95.csv")).set_index("model")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
    xs = np.arange(len(MODELS))
    ax.bar(xs - 0.2, [ferplus.loc[NAMA[m], "akurasi"] for m in MODELS], 0.4, label="test FER+ (n = 3.153)")
    za = df.set_index("model")
    ax.bar(xs + 0.2, [za.loc[NAMA[m], "akurasi"] for m in MODELS], 0.4, label=f"frame Zoom (n = {len(y)})",
           yerr=[[za.loc[NAMA[m], "akurasi"] - za.loc[NAMA[m], "akurasi_CI_bawah"] for m in MODELS],
                 [za.loc[NAMA[m], "akurasi_CI_atas"] - za.loc[NAMA[m], "akurasi"] for m in MODELS]], capsize=3)
    ax.set_xticks(xs, [NAMA[m] for m in MODELS], rotation=20)
    ax.set_ylabel("akurasi")
    ax.set_ylim(0, 1)
    acc_base = za.loc["Baseline: selalu Netral", "akurasi"]
    ax.axhline(acc_base, color="red", ls="--", lw=1.2, label=f"baseline Zoom 'selalu Netral' ({acc_base:.3f})")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Akurasi FER+ vs Zoom (galat = CI 95% bootstrap)")
    # panel kanan: Cohen kappa (kesepakatan dengan anotator di atas kebetulan; baseline = 0)
    ax2.bar(xs, [za.loc[NAMA[m], "cohen_kappa"] for m in MODELS], 0.6, color="#2e7d32")
    for xv, m in zip(xs, MODELS):
        ax2.text(xv, za.loc[NAMA[m], "cohen_kappa"] + 0.01, f"{za.loc[NAMA[m], 'cohen_kappa']:.2f}", ha="center", fontsize=8)
    ax2.set_xticks(xs, [NAMA[m] for m in MODELS], rotation=20)
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("Cohen kappa vs label anotator")
    ax2.set_title("Kesepakatan dengan anotator pada frame Zoom (baseline = 0)")
    fig.savefig(f"{OUT}/gambar_ferplus_vs_zoom.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    json.dump({"frame_total": int(len(ok)), "wajah_terdeteksi": int(ok.sum()), "frame_dievaluasi": int(len(y)),
               "distribusi_label": {KELAS_ID[k]: int(gt_cnt[k]) for k in range(8) if gt_cnt[k]},
               "frame_tanpa_wajah": info.loc[~ok, ["No", "File_Gambar", "Label_Final"]].to_dict("records"),
               "durasi_detik": round(time.time() - t0, 1), "torch": torch.__version__, "opencv": cv2.__version__},
              open(f"{OUT}/ringkasan.json", "w"), indent=1, ensure_ascii=False)

    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))
    print(df_dist.to_string(index=False))
    print(df_sens.round(4).to_string())
    print(df_pair.round(4).to_string(index=False))
    print("frame tanpa wajah:", info.loc[~ok, ["No", "Label_Final"]].values.tolist())


if __name__ == "__main__":
    main()
