"""Tahap 2 artikel 2: membangun dataset FER+ dari fer2013.csv (Kaggle) + fer2013new.csv (Microsoft).

Aturan label mengikuti mode "majority" pada kode resmi FERPlus (Barsoum et al., ICMI 2016):
  1. Suara yang hanya 1 untuk suatu kelas dianggap outlier dan dinolkan.
  2. Kelas dengan suara terbanyak dipakai jika suaranya > 50% dari total suara tersisa;
     jika tidak, citra dianggap "unknown".
  3. Citra yang hasilnya unknown atau NF (bukan wajah), atau tidak punya "Image name"
     di fer2013new.csv, dibuang.
Split: Training -> train, PublicTest -> val, PrivateTest -> test (sesuai FER+).

Pemakaian:
  python build_ferplus.py --fer2013 <fer2013.csv> --ferplus <fer2013new.csv> --out <folder_output>
"""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

# 8 kelas emosi yang dipakai (urutan kolom suara di fer2013new.csv)
EMO = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
# 10 kolom suara FER+: 8 emosi + "unknown" (anotator ragu) + "NF" (bukan wajah)
ALL = EMO + ["unknown", "NF"]
# Nama kelas dalam bahasa Indonesia (untuk laporan)
ID = {"neutral": "Netral", "happiness": "Senang", "surprise": "Terkejut", "sadness": "Sedih",
      "anger": "Marah", "disgust": "Jijik", "fear": "Takut", "contempt": "Meremehkan"}
# Pembagian data mengikuti kolom Usage bawaan FER2013/FER+
SPLIT = {"Training": "train", "PublicTest": "val", "PrivateTest": "test"}


def majority(votes):
    """Menentukan label satu citra dari 10 suara anotator FER+ (aturan majority).

    Mengembalikan (label, alasan_dibuang); alasan kosong berarti citra dipakai.
    """
    v = [0 if x <= 1 else x for x in votes]          # langkah 1
    total = sum(v)
    if total == 0:
        return "unknown", "semua suara <= 1"
    m = max(v)
    if m <= 0.5 * total:                              # langkah 2
        return "unknown", "tidak ada mayoritas > 50%"
    lab = ALL[int(np.argmax(v))]
    if lab == "unknown":
        return lab, "mayoritas unknown"
    if lab == "NF":
        return lab, "mayoritas bukan wajah (NF)"
    return lab, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fer2013", required=True)      # fer2013.csv: piksel citra + label lama
    ap.add_argument("--ferplus", required=True)      # fer2013new.csv: 10 suara anotator per citra
    ap.add_argument("--out", required=True)          # folder keluaran
    ap.add_argument("--no-images", action="store_true", help="hanya buat label, tanpa menulis PNG")
    a = ap.parse_args()

    # Kedua file memiliki 35.887 baris dengan urutan yang sama (baris ke-i = citra yang sama)
    with open(a.fer2013, newline="") as fh:
        fer = list(csv.DictReader(fh))
    with open(a.ferplus, newline="") as fh:
        fp = list(csv.DictReader(fh))

    # ---- pemeriksaan keselarasan baris
    assert len(fer) == len(fp) == 35887, f"Jumlah baris tidak sesuai: fer2013={len(fer)} ferplus={len(fp)}"
    usage_col = "Usage" if "Usage" in fer[0] else " Usage"
    mismatch = [i for i in range(len(fer)) if fer[i][usage_col].strip() != fp[i]["Usage"].strip()]
    assert not mismatch, f"Kolom Usage berbeda pada {len(mismatch)} baris, contoh {mismatch[:5]}"
    pix_col = "pixels" if "pixels" in fer[0] else " pixels"

    # ---- tentukan label tiap citra dan catat alasan citra yang dibuang
    rows, drop = [], Counter()          # drop: jumlah citra dibuang per (split, alasan)
    dist = defaultdict(Counter)         # dist: distribusi kelas citra yang dipakai per split
    for i, (f, p) in enumerate(zip(fer, fp)):
        split = SPLIT[p["Usage"].strip()]
        name = p["Image name"].strip()
        votes = [int(p[c]) for c in ALL]
        if not name:
            lab, reason = "", "tanpa Image name di FER+"
        else:
            lab, reason = majority(votes)
        keep = lab in EMO
        if not keep:
            drop[(split, reason)] += 1
        else:
            dist[split][lab] += 1
        # Nama file memakai indeks baris (unik). Kolom "Image name" FER+ hanya nomor urut
        # dan berisi 3 nama ganda, sehingga tidak aman dipakai sebagai nama file.
        rows.append({"row": i, "image": f"row{i:05d}.png", "ferplus_name": name, "split": split,
                     "label": lab if keep else "", "label_id": ID.get(lab, "") if keep else "",
                     "fer2013_label": f["emotion"], "kept": int(keep), "drop_reason": reason,
                     **{f"v_{c}": v for c, v in zip(ALL, votes)}})
        # (opsional) simpan citra sebagai PNG di images/<split>/<kelas>/ untuk diperiksa visual
        if keep and not a.no_images:
            d = os.path.join(a.out, "images", split, lab)
            os.makedirs(d, exist_ok=True)
            px = np.array(f[pix_col].split(), dtype=np.uint8)
            assert px.size == 48 * 48, f"Baris {i}: jumlah piksel {px.size}"
            Image.fromarray(px.reshape(48, 48), "L").save(os.path.join(d, rows[-1]["image"]))

    # ---- simpan tabel label lengkap (semua baris, termasuk yang dibuang beserta alasannya)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "labels_ferplus_majority.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- ringkasan jumlah data per split/kelas dan jumlah yang dibuang per alasan
    summary = {
        "aturan": "FERPlus majority (suara<=1 dinolkan; mayoritas >50%; unknown/NF/tanpa nama dibuang)",
        "total_baris": len(rows),
        "dipakai": {s: sum(dist[s].values()) for s in ("train", "val", "test")},
        "distribusi": {s: {c: dist[s][c] for c in EMO} for s in ("train", "val", "test")},
        "dibuang": {f"{s} | {r}": n for (s, r), n in sorted(drop.items())},
    }
    with open(os.path.join(a.out, "ringkasan_dataset.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
