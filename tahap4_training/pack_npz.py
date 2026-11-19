"""Mengemas dataset FER+ (hasil build_ferplus.py) menjadi satu file .npz untuk training.

Pemakaian: python pack_npz.py <fer2013.csv> <labels_ferplus_majority.csv> <output.npz>
Mencetak array_sha256 (hash isi X/y train/val/test) untuk memastikan data identik antar mesin.

Isi .npz:
  X_<split>      citra uint8 N x 48 x 48 (grayscale), split = train/val/test
  y_<split>      label kelas 0..7 (urutan sesuai E di bawah)
  votes_<split>  jumlah suara 10 anotator FER+ per kelas (untuk analisis, tidak dipakai training)
  row_<split>    nomor baris asli di fer2013.csv (agar setiap citra bisa ditelusuri)
  classes        nama 8 kelas
"""
import csv
import hashlib
import sys

import numpy as np

# Urutan kelas = indeks label 0..7 (harus sama di semua tahap)
E = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
fer_path, lab_path, out_path = sys.argv[1:4]
fer = list(csv.DictReader(open(fer_path)))                       # piksel citra asli FER2013
lab = list(csv.DictReader(open(lab_path, encoding="utf-8")))     # label hasil Tahap 2
pix = "pixels" if "pixels" in fer[0] else " pixels"              # beberapa salinan CSV punya spasi di nama kolom
out = {}
for sp in ["train", "val", "test"]:
    # hanya citra yang lolos aturan majority (kept == 1) pada split ini
    R = [x for x in lab if x["kept"] == "1" and x["split"] == sp]
    out[f"X_{sp}"] = np.stack([np.array(fer[int(x["row"])][pix].split(), dtype=np.uint8).reshape(48, 48) for x in R])
    out[f"y_{sp}"] = np.array([E.index(x["label"]) for x in R], dtype=np.int64)
    out[f"votes_{sp}"] = np.array([[int(x["v_" + c]) for c in E] for x in R], dtype=np.int16)
    out[f"row_{sp}"] = np.array([int(x["row"]) for x in R])
    print(sp, out[f"X_{sp}"].shape, np.bincount(out[f"y_{sp}"], minlength=8))   # jumlah per kelas
out["classes"] = np.array(E)
np.savez_compressed(out_path, **out)
# Hash dari isi array (bukan file .npz, karena kompresi zip bisa berbeda antar mesin)
h = hashlib.sha256()
for k in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]:
    h.update(np.ascontiguousarray(out[k]).tobytes())
print("array_sha256", h.hexdigest())
