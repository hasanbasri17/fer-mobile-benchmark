"""Tahap 6d: konversi MobileViT-S langsung PyTorch -> TFLite dengan ai-edge-torch (Google), tanpa ONNX/onnx2tf.

Latar belakang:
  - Tahap 6a: onnx2tf gagal pada LayerNormalization (opset 17).
  - Tahap 6c: opset 16 + strict mode dimatikan -> file TFLite terbentuk, tetapi akurasinya rusak (±6%) karena
    onnx2tf salah menata ulang dimensi (NCHW -> NHWC) di blok transformer MobileViT.
  - ai-edge-torch menelusuri graf PyTorch langsung (torch.export) sehingga tidak ada penataan ulang dimensi gaya onnx2tf.

Varian yang dibuat (masing-masing dalam try/except: kegagalan satu varian tidak menghentikan yang lain):
  float32             : konversi standar
  float16             : bobot FP16 (TFLite Optimize.DEFAULT + supported_types float16)
  dynamic_range_quant : bobot INT8 (TFLite Optimize.DEFAULT)
Input model TETAP format PyTorch NCHW (1x3x128x128) -> evaluasi memakai input NCHW apa adanya.
Setiap file dievaluasi pada SELURUH citra test FER+ dengan interpreter LiteRT (XNNPACK), dibandingkan dengan PyTorch.
Hanya file dengan prediksi >= 99% sama dengan PyTorch yang layak diukur latensinya di HP.

Pemakaian:
  python konversi_6d_aiedge.py --data ferplus_majority.npz --weights <runs> --train_fer <folder> --out <folder>
Keluaran: <out>/mobilevit_s_aiedge_<varian>.tflite, hasil_6d.json, ringkasan_konversi.csv
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--train_fer", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n_eval", type=int, default=0)          # 0 = semua citra test
ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
sys.path.insert(0, a.train_fer)

import inspect                                             # noqa: E402
import torch                                               # noqa: E402
try:                                                       # paket ai-edge-torch berganti nama menjadi litert-torch (2025)
    import litert_torch as konverter                       # noqa: E402
except ImportError:
    import ai_edge_torch as konverter                      # noqa: E402
from train_fer import build, prep                          # noqa: E402  (pra-pemrosesan identik dengan training)

torch.set_num_threads(a.threads)
M = "mobilevit_s"


def metrik(y, pred):
    """Akurasi dan macro-F1 8 kelas (sama dengan Tahap 6a)."""
    f1 = []
    for k in range(8):
        tp = ((pred == k) & (y == k)).sum()
        p, r = tp / max(1, (pred == k).sum()), tp / max(1, (y == k).sum())
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return {"akurasi": float((pred == y).mean()), "macro_f1": float(np.mean(f1))}


# ---- data test terpraproses + referensi PyTorch
model, mean, std = build(M, 128, 8, False)
model.load_state_dict(torch.load(os.path.join(a.weights, f"{M}_s42", "best.pt"), map_location="cpu"))
model.eval()
D = np.load(a.data)
n = a.n_eval or len(D["y_test"])
y = D["y_test"][:n].astype(int)
with torch.no_grad():
    Xt = prep(torch.from_numpy(D["X_test"][:n]), 128, mean, std, False).float()
    ref = np.concatenate([model(Xt[i:i + 64]).numpy() for i in range(0, n, 64)])
hasil = {"pytorch": {**metrik(y, ref.argmax(1)), "n_eval": int(n)},
         "versi": {"torch": torch.__version__, "konverter": konverter.__name__, "versi_konverter": getattr(konverter, "__version__", "?")}}
print("PyTorch:", hasil["pytorch"], flush=True)

# ---- konversi per varian
try:
    import tensorflow as tf                                # dipakai hanya untuk flag optimasi konverter
except Exception:
    tf = None
VARIAN = {"float32": None}
if tf is not None:
    VARIAN["float16"] = {"optimizations": [tf.lite.Optimize.DEFAULT], "target_spec.supported_types": [tf.float16]}
    VARIAN["dynamic_range_quant"] = {"optimizations": [tf.lite.Optimize.DEFAULT]}
sampel = (Xt[:1],)
for v, flag in VARIAN.items():
    f = os.path.join(a.out, f"{M}_aiedge_{v}.tflite")
    t0 = time.time()
    try:
        # nama argumen flag konverter berbeda antarversi -> dicari dari tanda tangan fungsi convert
        param = inspect.signature(konverter.convert).parameters
        nama_flag = next((p for p in ["_ai_edge_converter_flags", "_litert_converter_flags", "converter_flags"] if p in param), None)
        if flag and not nama_flag:
            raise RuntimeError(f"fungsi convert tidak menerima flag konverter; parameter: {list(param)}")
        kw = {nama_flag: flag} if flag else {}
        konverter.convert(model, sampel, **kw).export(f)
        hasil[f"konversi_{v}"] = {"status": "ok", "detik": round(time.time() - t0, 1), "ukuran_MB": os.path.getsize(f) / 2**20}
    except Exception as e:
        hasil[f"konversi_{v}"] = {"status": "gagal", "galat": repr(e)[:400], "traceback": traceback.format_exc()[-1500:]}
    print(v, hasil[f"konversi_{v}"].get("status"), hasil[f"konversi_{v}"].get("galat", ""), flush=True)

# ---- evaluasi setiap file TFLite dengan interpreter LiteRT (XNNPACK), input NCHW apa adanya
try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    Interpreter = tf.lite.Interpreter
baris = [{"model": M, "format": "PyTorch FP32 (.pt)", "akurasi": hasil["pytorch"]["akurasi"],
          "macro_f1": hasil["pytorch"]["macro_f1"], "prediksi_sama_pytorch": 1.0}]
for v in VARIAN:
    f = os.path.join(a.out, f"{M}_aiedge_{v}.tflite")
    if hasil.get(f"konversi_{v}", {}).get("status") != "ok":
        continue
    try:
        it = Interpreter(model_path=f, num_threads=a.threads)
        it.allocate_tensors()
        inp, out = it.get_input_details()[0], it.get_output_details()[0]
        logit = []
        for i in range(n):
            it.set_tensor(inp["index"], np.ascontiguousarray(Xt[i:i + 1].numpy()))
            it.invoke()
            logit.append(it.get_tensor(out["index"]).reshape(1, -1).astype(np.float32))
        logit = np.concatenate(logit)
        r = {**metrik(y, logit.argmax(1)), "prediksi_sama_pytorch": float((logit.argmax(1) == ref.argmax(1)).mean()),
             "selisih_logit_maks": float(np.abs(logit - ref).max()), "bentuk_input": list(map(int, inp["shape"])),
             "ukuran_MB": os.path.getsize(f) / 2**20}
        hasil[f"eval_{v}"] = {"status": "ok", **r}
        baris.append({"model": M, "format": f"TFLite aiedge {v}", **{k: r[k] for k in ["akurasi", "macro_f1", "prediksi_sama_pytorch", "ukuran_MB"]}})
    except Exception as e:
        hasil[f"eval_{v}"] = {"status": "gagal", "galat": repr(e)[:400]}
    print("eval", v, hasil[f"eval_{v}"], flush=True)

json.dump(hasil, open(os.path.join(a.out, "hasil_6d.json"), "w"), indent=1)
import pandas as pd                                        # noqa: E402
pd.DataFrame(baris).to_csv(os.path.join(a.out, "ringkasan_konversi.csv"), index=False)
print(pd.DataFrame(baris).round(4).to_string(index=False))
