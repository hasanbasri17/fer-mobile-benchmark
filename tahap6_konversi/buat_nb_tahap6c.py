"""Membuat notebook Kaggle Tahap 6c (MobileViT-S -> TFLite lewat ONNX opset 16) dari notebook Tahap 6a mode penuh.

Yang SAMA dengan 6a (sudah terbukti jalan): virtual env Python 3.12 + versi pustaka terkunci, pembangunan data FER+
(checksum identik Tahap 2), pencarian bobot best.pt dari Output notebook training (Input yang sama).
Yang BERBEDA:
  - folder hasil `tahap6c/`;
  - skrip konversi_tahap6.py versi terbaru (opsi --opset dan --tahap);
  - hanya model mobilevit_s, ONNX statis opset 16, tahap: pytorch, onnx_statis, tflite_float, tflite_int8, eval_tflite_*.
Pemakaian (dari folder artikel2): python tahap6_konversi/buat_nb_tahap6c.py
Keluaran: tahap6_konversi/tahap6c_mobilevit_tflite_kaggle.ipynb
Cara pakai di Kaggle: buka notebook Tahap 6a (Input sudah lengkap) -> Copy & Edit -> File > Import Notebook (file ini)
-> Accelerator None (CPU) -> Save Version (Save & Run All).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
nb = json.load(open(os.path.join(HERE, "tahap6a_penuh_kaggle.ipynb"), encoding="utf-8"))
src = lambda i: "".join(nb["cells"][i]["source"])
put = lambda i, s: nb["cells"][i].__setitem__("source", s.splitlines(True))

# sel 0: judul & tujuan baru
put(0, """# Artikel 2 — Tahap 6c: MobileViT-S ke TFLite (ONNX opset 16) untuk uji latensi di ponsel

**Penelitian:** *Facial Emotion Classification for Usability Evaluation of Mobile E-Learning Applications* (Hasan Basri, Universitas Terbuka, 2026).

## Latar belakang
Di Tahap 6a, onnx2tf gagal menerjemahkan operator **LayerNormalization** (ONNX opset 17) pada MobileViT-S, sehingga
MobileViT-S (model yang direkomendasikan) tidak punya file TFLite dan belum bisa diukur latensinya di HP.
Pada **opset 16**, eksportir PyTorch menuliskan LayerNorm sebagai operasi dasar (ReduceMean, Sub, Pow, Sqrt, Div, ...).

## Tujuan
1. Ekspor ulang MobileViT-S (bobot seed 42 sesi 2) ke ONNX statis opset 16 + onnx-simplifier; harus sama dengan PyTorch.
2. Konversi ke TFLite FP32/FP16 (onnx2tf) dan INT8 (TFLiteConverter): dynamic range, integer, full integer.
3. Evaluasi akurasi setiap file TFLite pada 3.153 citra test FER+ (proses terpisah).
Lingkungan, data, dan skrip identik dengan Tahap 6a (CPU, tanpa kuota GPU). Hasil di `tahap6c/mobilevit_s/`.
""")
# sel 2: folder hasil
s = src(2).replace("OUTDIR = 'tahap6_ujikilat' if MODE == 'ujikilat' else 'tahap6'", "OUTDIR = 'tahap6c'                              # Tahap 6c")
assert "OUTDIR = 'tahap6c'" in s
put(2, s)
# sel 8: skrip konversi terbaru
put(8, "%%writefile /kaggle/temp/konversi_tahap6.py\n" + open(os.path.join(HERE, "konversi_tahap6.py"), encoding="utf-8").read())
# sel 12-13: konversi MobileViT-S saja
put(12, """## Langkah 3 — Konversi MobileViT-S (opset 16) ke TFLite + evaluasi
Tahap yang dijalankan: `pytorch` → `onnx_statis` (opset 16) → `tflite_float` → `tflite_int8` → `eval_tflite_*`.
Tahap ONNX Runtime tidak dijalankan (sudah selesai di Tahap 6a).
""")
s = src(13)
i0 = s.index("if MODE == 'ujikilat':")
i1 = s.index("ENV = dict(")
s = s[:i0] + "MODELS, N_EVAL = ['mobilevit_s'], 0                              # 0 = semua 3.153 citra test\n" + s[i1:]
s = s.replace("'--n_eval', str(N_EVAL)]", "'--n_eval', str(N_EVAL),\n               '--opset', '16', '--tahap', 'pytorch', 'onnx_statis', 'tflite', 'eval_tflite']")
s = s.replace("any(st.get(t, {}).get('status') != 'ok' for t in ['onnx_statis', 'ort_quant'])",
              "st.get('onnx_statis', {}).get('status') != 'ok'")
assert "'--opset', '16'" in s and "['mobilevit_s']" in s
put(13, s)
# sel 17: dokumentasi menyebut alur 6c
put(17, src(17).replace("'alur': 'p3 (ONNX statis + onnxsim; ONNX Runtime FP32/FP16/INT8-statis-QDQ = utama; TFLite via onnx2tf = pelengkap)'",
                        "'alur': 'Tahap 6c: MobileViT-S, ONNX statis opset 16 + onnxsim -> onnx2tf -> TFLite FP32/FP16/INT8'"))
for c in nb["cells"]:
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
out = os.path.join(HERE, "tahap6c_mobilevit_tflite_kaggle.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Tersimpan:", out, "| jumlah sel:", len(nb["cells"]))
