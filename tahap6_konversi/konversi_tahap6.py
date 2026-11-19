"""Tahap 6a artikel 2: konversi model ke format mobile + evaluasi akurasi setiap format (alur "p3").

Untuk setiap model (bobot best.pt seed 42 sesi 2) dijalankan tahapan berikut. Setiap tahap dicatat di
<out>/<model>/status.json; tahap yang sudah "ok" dilewati (bertahap / bisa dilanjutkan), dan kegagalan satu
tahap TIDAK menghentikan tahap/model lain.

  1. pytorch      : prediksi referensi PyTorch FP32 (CPU) pada citra test FER+, jumlah parameter, FLOPs.
  2. onnx         : ONNX FP32 batch dinamis (rujukan), diverifikasi pada citra test nyata.
  3. onnx_statis  : ONNX FP32 berukuran TETAP (1x3x128x128) + onnx-simplifier -> semua bentuk tensor pasti.
                    Alasan: pada alur lama, batch dinamis membuat bentuk tensor di LayerNormalization (transformer)
                    tidak diketahui sehingga onnx2tf gagal (versi 7: MobileViT-S, DeiT-S, ViT-B).
  4. tflite_float : [PELENGKAP] ONNX statis -> SavedModel + TFLite float32 & float16 (onnx2tf, API Python).
                    Catatan uji kilat v8: onnx2tf berhasil untuk CNN, tetapi salah menebak tata letak tensor 3D pada
                    LayerNormalization transformer (MobileViT-S) -> kegagalan dicatat, tidak menghentikan proses.
  5. tflite_int8  : [PELENGKAP] SavedModel -> TFLite INT8 dengan tf.lite.TFLiteConverter:
                      dynamic_range_quant (bobot INT8), integer_quant & full_integer_quant (bobot+aktivasi INT8).
  6. ort_quant    : [FORMAT UTAMA, 6 model] ONNX Runtime (juga berjalan di Android): FP16 dan INT8 statis (QDQ,
                    bobot per-channel). Kalibrasi aktivasi: --n_calib citra train acak (seed 42), BUKAN data test.
  6b. ort_int8_v2 : perbaikan INT8 ORT: pra-proses + aktivasi QUInt8 + MinMax (per-kanal & per-tensor), INT8 bobot-saja MatMul/Gemm.
  7. eval_*       : akurasi, macro-F1, kesepakatan prediksi dengan PyTorch untuk setiap file ONNX/TFLite.
                    Setiap evaluasi berjalan di proses terpisah (crash satu varian tidak menghentikan yang lain).

Input semua format = tensor yang SUDAH dipra-proses persis seperti training (fungsi prep() di train_fer.py):
  48x48 gray -> /255 -> resize bilinear 128x128 -> 3 kanal -> normalisasi mean/std.
  ONNX memakai NCHW (1,3,128,128); TFLite hasil onnx2tf memakai NHWC (1,128,128,3).

Mode uji kilat: --n_eval 300 (evaluasi hanya 300 citra test pertama) untuk memeriksa seluruh alur dengan cepat
sebelum run penuh (--n_eval 0 = semua 3.153 citra).

Pemakaian:
  python konversi_tahap6.py --data ferplus_majority.npz --weights <folder runs> --out <folder hasil> \
         --train_fer <folder berisi train_fer.py> [--models resnet18 ...] [--n_eval 300]
"""
import argparse
import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

MODELS = ["resnet18", "mobilenetv3_large_100", "efficientnet_b0", "mobilevit_s",
          "deit_small_patch16_224", "vit_base_patch16_224"]
VARIAN_TFLITE = ["float32", "float16", "dynamic_range_quant", "integer_quant", "full_integer_quant"]
VARIAN_ORT = ["fp32_statis", "fp16", "int8_statis", "int8_pp_minmax_u8", "int8_pp_minmax_u8_pertensor", "int8_bobot_matmul"]
PIPELINE = "p3"          # penanda alur; tahap konversi/evaluasi dari alur lama dipindah ke riwayat


# ---------------------------------------------------------------- utilitas status (agar bertahap / bisa dilanjutkan)
def baca_status(d):
    p = os.path.join(d, "status.json")
    st = json.load(open(p)) if os.path.exists(p) else {}
    # tahap konversi/evaluasi dari alur lama (sebelum p2) dipindah ke riwayat agar dijalankan ulang dengan alur baru
    for k in list(st):
        if (k.startswith("tflite") or k.startswith("eval_") or k.startswith("ort")) and st[k].get("pipeline") != PIPELINE:
            st.setdefault("riwayat_alur_lama", {})[k] = st.pop(k)
    return st


def tulis_status(d, st):
    json.dump(st, open(os.path.join(d, "status.json"), "w"), indent=1)


TAHAP_DIIZINKAN = None   # None = semua tahap; diisi dari --tahap (awalan nama tahap) untuk run parsial (Tahap 6c)


def tahap(d, st, nama, fungsi):
    """Menjalankan satu tahap jika belum 'ok'; mencatat hasil/galat dan durasinya ke status.json."""
    if TAHAP_DIIZINKAN and not any(nama.startswith(p) for p in TAHAP_DIIZINKAN):
        return {"status": "dilewati"}                          # tidak diminta pada run ini (tidak ditulis ke status)
    if st.get(nama, {}).get("status") == "ok":
        print(f"   [lewati] {nama} sudah ok", flush=True)
        return st[nama]
    t0 = time.time()
    try:
        info = fungsi() or {}
        st[nama] = {"status": "ok", "detik": round(time.time() - t0, 1), "pipeline": PIPELINE, **info}
    except Exception as e:                                    # dicatat, lanjut ke tahap berikutnya
        st[nama] = {"status": "gagal", "detik": round(time.time() - t0, 1), "pipeline": PIPELINE,
                    "galat": repr(e)[:500], "traceback": traceback.format_exc()[-1500:]}
    tulis_status(d, st)
    s = st[nama]
    print(f"   {nama}: {s['status']} ({s['detik']} dtk) " +
          ("" if s["status"] == "ok" else s["galat"][:200]), flush=True)
    return s


def metrik(y, pred):
    """Akurasi dan macro-F1 (8 kelas)."""
    f1 = []
    for k in range(8):
        tp = ((pred == k) & (y == k)).sum()
        p = tp / max(1, (pred == k).sum())
        r = tp / max(1, (y == k).sum())
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return {"akurasi": float((pred == y).mean()), "macro_f1": float(np.mean(f1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train_fer", required=True)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--n_calib", type=int, default=1000)     # jumlah citra train untuk kalibrasi INT8
    ap.add_argument("--n_calib2", type=int, default=500)     # kalibrasi varian INT8 perbaikan (histogram persentil berat)
    ap.add_argument("--n_eval", type=int, default=0)         # 0 = semua citra test; >0 = uji kilat
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tmpdir", default="/kaggle/temp")      # tempat file sementara (data test terpraproses)
    # Tahap 6c: opset ONNX statis (16 = LayerNorm ditulis sebagai operasi dasar, agar onnx2tf bisa menerjemahkan
    # MobileViT-S) dan daftar awalan tahap yang dijalankan (mis. pytorch onnx_statis tflite eval_tflite)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--tahap", nargs="+", default=None)
    # argumen mode evaluasi satu file (dipakai internal oleh proses terpisah)
    ap.add_argument("--eval_file")
    ap.add_argument("--xt")
    ap.add_argument("--ref")
    ap.add_argument("--y")
    a = ap.parse_args()
    global TAHAP_DIIZINKAN
    TAHAP_DIIZINKAN = a.tahap
    if a.eval_file:
        evaluasi_satu_file(a)
        return

    sys.path.insert(0, a.train_fer)
    import torch
    import timm
    from train_fer import build, prep            # pra-pemrosesan identik dengan training
    torch.set_num_threads(a.threads)

    D = np.load(a.data)
    n = a.n_eval or len(D["y_test"])
    y = D["y_test"][:n].astype(int)                                  # label test yang dievaluasi
    rng = np.random.default_rng(42)
    idx_cal = rng.choice(len(D["y_train"]), a.n_calib, replace=False)

    for m in a.models:
        d = os.path.join(a.out, m)
        os.makedirs(d, exist_ok=True)
        st = baca_status(d)
        print(f"=== {m}  (evaluasi {n} citra test)", flush=True)
        model, mean, std = build(m, 128, 8, False)
        model.load_state_dict(torch.load(os.path.join(a.weights, f"{m}_s42", "best.pt"), map_location="cpu"))
        model.eval()

        def praproses(X):
            with torch.no_grad():
                return prep(torch.from_numpy(X), 128, mean, std, False).numpy().astype(np.float32)

        Xt = praproses(D["X_test"][:n])                              # (n, 3, 128, 128)
        calib_path = os.path.join(d, "calib_nhwc.npy")
        np.save(calib_path, praproses(D["X_train"][idx_cal]).transpose(0, 2, 3, 1))   # kalibrasi INT8 (NHWC)

        # ---- 1) referensi PyTorch FP32 (CPU) + parameter + FLOPs
        def t_pytorch():
            from torch.utils.flop_counter import FlopCounterMode
            out = []
            with torch.no_grad():
                for i in range(0, len(Xt), 64):
                    out.append(model(torch.from_numpy(Xt[i:i + 64])).numpy())
                fc = FlopCounterMode(display=False)
                with fc:
                    model(torch.from_numpy(Xt[:1]))
            logit = np.concatenate(out)
            np.save(os.path.join(d, "logit_pytorch.npy"), logit)
            return {**metrik(y, logit.argmax(1)), "n_eval": n,
                    "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
                    "GFLOPs": fc.get_total_flops() / 1e9, "GMACs": fc.get_total_flops() / 2e9,
                    "ukuran_bobot_pt_MB": os.path.getsize(os.path.join(a.weights, f"{m}_s42", "best.pt")) / 2**20}
        tahap(d, st, "pytorch", t_pytorch)
        ref = np.load(os.path.join(d, "logit_pytorch.npy"))[:n]

        # ---- 2) ONNX FP32 batch dinamis (rujukan), diverifikasi pada data nyata
        def t_onnx():
            import onnxruntime as ort
            path = os.path.join(d, f"{m}.onnx")
            catatan = []
            for strategi in ["torchscript", "torchscript_exportable"]:
                try:
                    net = model
                    if strategi == "torchscript_exportable":                 # lapisan timm versi ramah-ekspor
                        kw = {"img_size": 128} if "patch16" in m else {}
                        net = timm.create_model(m, pretrained=False, num_classes=8, exportable=True, **kw)
                        net.load_state_dict(model.state_dict())
                        net.eval()
                    torch.onnx.export(net, torch.from_numpy(Xt[:1]), path, input_names=["input"], output_names=["logits"],
                                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                                      opset_version=17, dynamo=False)
                    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
                    got = np.concatenate([sess.run(None, {"input": Xt[i:i + 64]})[0] for i in range(0, len(Xt), 64)])
                    diff, sama = float(np.abs(got - ref).max()), float((got.argmax(1) == ref.argmax(1)).mean())
                    catatan.append({"strategi": strategi, "selisih_logit_maks": diff, "prediksi_sama": sama})
                    if diff < 1e-3 and sama >= 0.999:
                        return {"strategi_dipakai": strategi, "ukuran_MB": os.path.getsize(path) / 2**20,
                                "selisih_logit_maks": diff, "prediksi_sama": sama, "percobaan": catatan,
                                **metrik(y, got.argmax(1))}
                except Exception as e:
                    catatan.append({"strategi": strategi, "galat": repr(e)[:300]})
            raise RuntimeError(f"semua strategi ONNX gagal verifikasi: {catatan}")
        tahap(d, st, "onnx", t_onnx)

        # ---- 3) ONNX statis (1x3x128x128) + onnx-simplifier: dasar konversi mobile
        statis = os.path.join(d, f"{m}_statis.onnx")

        def t_onnx_statis():
            import onnx
            import onnxruntime as ort
            torch.onnx.export(model, torch.from_numpy(Xt[:1]), statis, input_names=["input"], output_names=["logits"],
                              opset_version=a.opset, dynamo=False)           # TANPA dynamic_axes -> bentuk tetap
            disederhanakan = False
            if importlib.util.find_spec("onnxsim") is not None:
                import onnxsim
                ms, ok = onnxsim.simplify(onnx.load(statis))
                if ok:
                    onnx.save(ms, statis)
                    disederhanakan = True
            sess = ort.InferenceSession(statis, providers=["CPUExecutionProvider"])
            got = np.concatenate([sess.run(None, {"input": Xt[i:i + 1]})[0] for i in range(len(Xt))])
            diff, sama = float(np.abs(got - ref).max()), float((got.argmax(1) == ref.argmax(1)).mean())
            if not (diff < 1e-3 and sama >= 0.999):
                raise RuntimeError(f"ONNX statis tidak sama dengan PyTorch (selisih {diff:.2e}, sama {sama:.4f})")
            return {"ukuran_MB": os.path.getsize(statis) / 2**20, "onnxsim": disederhanakan,
                    "selisih_logit_maks": diff, "prediksi_sama": sama, **metrik(y, got.argmax(1))}
        s_statis = tahap(d, st, "onnx_statis", t_onnx_statis)
        if s_statis["status"] != "ok":
            continue                                                         # tanpa ONNX statis valid, konversi mobile tidak dibuat

        # ---- 4) ONNX statis -> SavedModel + TFLite FP32/FP16 dengan onnx2tf
        #   onnx2tf dipanggil lewat API Python karena onnx2tf 1.28.8 SELALU memanggil download_test_image_data()
        #   (unduh file contoh dari GitHub, gagal dibaca). Fungsi itu diganti agar memakai 20 citra kalibrasi kita.
        tfdir = os.path.join(d, "tf_saved")

        def t_tflite_float():
            runner = (
                "import sys, numpy as np\n"
                "import onnx2tf, onnx2tf.onnx2tf as o2t, onnx2tf.utils.common_functions as cf\n"
                "calib = np.load(sys.argv[3]).astype(np.float32)[:20]\n"
                "o2t.download_test_image_data = lambda *a, **k: calib\n"
                "cf.download_test_image_data = lambda *a, **k: calib\n"
                "o2t.convert(input_onnx_file_path=sys.argv[1], output_folder_path=sys.argv[2], batch_size=1,\n"
                "            output_signaturedefs=True, not_use_onnxsim=True,\n"      # sudah disederhanakan di tahap 3
                "            disable_strict_mode=(sys.argv[4] == '1'))\n")
            # Tahap 6c (opset 16): "strict mode" onnx2tf (koreksi akurasi otomatis) gagal membangun model validasi pada
            # konstanta epsilon LayerNorm yang dipakai bersama -> dimatikan. Aman karena akurasi TFLite tetap diuji
            # pada seluruh citra test (tahap eval_tflite_*). Untuk opset 17 (Tahap 6a) perilaku tidak berubah.
            dsm = "1" if a.opset != 17 else "0"
            shutil.rmtree(tfdir, ignore_errors=True)
            r = subprocess.run([sys.executable, "-c", runner, statis, tfdir, calib_path, dsm], capture_output=True, text=True)
            open(os.path.join(d, "log_onnx2tf.txt"), "w").write(r.stdout[-20000:] + "\n--- stderr ---\n" + r.stderr[-20000:])
            hasil = {}
            for v in ["float32", "float16"]:
                f = glob.glob(os.path.join(tfdir, f"*_{v}.tflite"))
                if f:
                    shutil.copy(f[0], os.path.join(d, f"{m}_{v}.tflite"))
                    hasil[v] = os.path.getsize(f[0]) / 2**20
            if not hasil:
                raise RuntimeError(f"onnx2tf tidak menghasilkan tflite (kode {r.returncode}); lihat log_onnx2tf.txt")
            return {"ukuran_MB": hasil}
        tahap(d, st, "tflite_float", t_tflite_float)

        # ---- 5) Kuantisasi INT8 dengan tf.lite.TFLiteConverter dari SavedModel
        def t_tflite_int8():
            import tensorflow as tf
            if not os.path.exists(os.path.join(tfdir, "saved_model.pb")):
                raise RuntimeError("SavedModel dari onnx2tf tidak ada (tahap tflite_float gagal)")
            calib = np.load(calib_path).astype(np.float32)

            def rep_data():                                            # data representatif untuk kalibrasi skala INT8
                for i in range(len(calib)):
                    yield [calib[i:i + 1]]

            hasil = {}
            cv = tf.lite.TFLiteConverter.from_saved_model(tfdir)       # (a) dynamic range: bobot INT8
            cv.optimizations = [tf.lite.Optimize.DEFAULT]
            hasil["dynamic_range_quant"] = cv.convert()
            for v, io_int8 in [("integer_quant", False), ("full_integer_quant", True)]:   # (b),(c) aktivasi INT8
                cv = tf.lite.TFLiteConverter.from_saved_model(tfdir)
                cv.optimizations = [tf.lite.Optimize.DEFAULT]
                cv.representative_dataset = rep_data
                cv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                if io_int8:
                    cv.inference_input_type = tf.int8
                    cv.inference_output_type = tf.int8
                hasil[v] = cv.convert()
            ukuran = {}
            for v, b in hasil.items():
                open(os.path.join(d, f"{m}_{v}.tflite"), "wb").write(b)
                ukuran[v] = len(b) / 2**20
            return {"ukuran_MB": ukuran, "kalibrasi": f"{len(calib)} citra train, seed 42"}
        tahap(d, st, "tflite_int8", t_tflite_int8)
        shutil.rmtree(tfdir, ignore_errors=True)                     # hemat ruang

        # ---- 6) ONNX Runtime (FORMAT UTAMA untuk 6 model; juga berjalan di Android): FP16 dan INT8 statis (QDQ)
        #   Catatan uji kilat versi 8: INT8 *dinamis* gagal dievaluasi (operator ConvInteger tidak tersedia di
        #   ONNX Runtime CPU) -> diganti INT8 *statis* format QDQ (bobot per-channel, aktivasi dikalibrasi) yang
        #   mendukung Conv maupun MatMul (transformer).
        def t_ort_quant():
            import onnx
            from onnxconverter_common import float16
            from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
            onnx.save(float16.convert_float_to_float16(onnx.load(statis), keep_io_types=True),
                      os.path.join(d, f"{m}_ort_fp16.onnx"))
            calib_nchw = np.ascontiguousarray(np.load(calib_path).transpose(0, 3, 1, 2)).astype(np.float32)

            class Pembaca(CalibrationDataReader):                     # mengalirkan citra kalibrasi satu per satu
                def __init__(self):
                    self.i = 0

                def get_next(self):
                    if self.i >= len(calib_nchw):
                        return None
                    self.i += 1
                    return {"input": calib_nchw[self.i - 1:self.i]}

            quantize_static(statis, os.path.join(d, f"{m}_ort_int8_statis.onnx"), Pembaca(),
                            quant_format=QuantFormat.QDQ, per_channel=True,
                            activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
            return {"ukuran_MB": {v: os.path.getsize(os.path.join(d, f"{m}_ort_{v}.onnx")) / 2**20
                                  for v in ["fp16", "int8_statis"]},
                    "kalibrasi": f"{len(calib_nchw)} citra train, seed 42, MinMax, QDQ per-channel"}
        tahap(d, st, "ort_quant", t_ort_quant)

        # ---- 6b) Perbaikan INT8 ONNX Runtime (setelah run penuh v10: INT8 statis MinMax/QInt8 merusak CNN & MobileViT-S)
        #   (a) int8_pp_minmax_u8 : pra-proses ORT (shape inference + optimasi graf) + MinMax + aktivasi QUInt8 (asimetris)
        #   (b) int8_pp_minmax_u8_pertensor : sama dengan (a) tetapi skala bobot per-tensor (menghindari luapan bias)
        #   (c) int8_bobot_matmul : INT8 bobot-saja (dinamis) hanya untuk MatMul/Gemm -> setara "dynamic range" untuk
        #       transformer; pada CNN hanya lapisan klasifikasi terakhir yang terkuantisasi (dicatat apa adanya)
        #   Bobot tetap INT8 per-channel; kalibrasi --n_calib2 citra train (subset dari data kalibrasi seed 42).
        def t_ort_int8_v2():
            from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                                  quantize_dynamic, quantize_static)
            from onnxruntime.quantization.shape_inference import quant_pre_process
            calib_nchw = np.ascontiguousarray(np.load(calib_path)[:a.n_calib2].transpose(0, 3, 1, 2)).astype(np.float32)

            class Pembaca(CalibrationDataReader):
                def __init__(self):
                    self.i = 0

                def get_next(self):
                    if self.i >= len(calib_nchw):
                        return None
                    self.i += 1
                    return {"input": calib_nchw[self.i - 1:self.i]}

            pp = os.path.join(a.tmpdir, f"{m}_pp.onnx")                       # model hasil pra-proses ORT
            quant_pre_process(statis, pp)
            hasil = {}
            # Catatan uji kilat v11: kalibrasi Persentil membuat proses MobileViT-S kehabisan memori (kode -9) karena
            # ORT menyimpan semua aktivasi -> diganti varian per-tensor. Log juga menunjukkan bias konvolusi meluap
            # ("Quantized bias exceeds the range") akibat skala bobot per-kanal yang sangat kecil -> per-tensor diuji.
            for v, per_kanal in [("int8_pp_minmax_u8", True), ("int8_pp_minmax_u8_pertensor", False)]:
                out = os.path.join(d, f"{m}_ort_{v}.onnx")
                try:
                    quantize_static(pp, out, Pembaca(), quant_format=QuantFormat.QDQ, per_channel=per_kanal,
                                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                                    calibrate_method=CalibrationMethod.MinMax)
                    hasil[v] = os.path.getsize(out) / 2**20
                except Exception as e:                                       # dicatat, varian lain tetap dibuat
                    hasil[v] = f"gagal: {repr(e)[:200]}"
            out = os.path.join(d, f"{m}_ort_int8_bobot_matmul.onnx")
            quantize_dynamic(statis, out, weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["MatMul", "Gemm"])
            hasil["int8_bobot_matmul"] = os.path.getsize(out) / 2**20
            os.remove(pp)
            return {"ukuran_MB": hasil, "kalibrasi": f"{len(calib_nchw)} citra train (seed 42)"}
        tahap(d, st, "ort_int8_v2", t_ort_int8_v2)

        # ---- 7) Evaluasi semua file. Setiap evaluasi dijalankan di PROSES TERPISAH (mode --eval_file) agar crash
        #   pustaka native pada satu varian (uji kilat versi 8: TFLite INT8 penuh ResNet-18 -> kode -6) tidak
        #   menghentikan evaluasi varian/model lain. Crash dicatat sebagai hasil.
        xt_path = os.path.join(a.tmpdir, f"Xt_{m}_{n}.npy")
        ref_path = os.path.join(a.tmpdir, f"ref_{m}_{n}.npy")
        np.save(xt_path, Xt)
        np.save(ref_path, ref)
        np.save(os.path.join(a.tmpdir, f"y_{n}.npy"), y)
        daftar = [(f"eval_ort_{v}", statis if v == "fp32_statis" else os.path.join(d, f"{m}_ort_{v}.onnx"))
                  for v in VARIAN_ORT] + [(f"eval_tflite_{v}", os.path.join(d, f"{m}_{v}.tflite")) for v in VARIAN_TFLITE]
        for nama, f in daftar:
            if not os.path.exists(f):
                continue

            def t_eval(f=f):
                r = subprocess.run([sys.executable, os.path.abspath(__file__), "--eval_file", f, "--xt", xt_path,
                                    "--ref", ref_path, "--y", os.path.join(a.tmpdir, f"y_{n}.npy"),
                                    "--threads", str(a.threads), "--data", "-", "--weights", "-", "--out", "-",
                                    "--train_fer", "-"], capture_output=True, text=True)
                baris = [l for l in r.stdout.splitlines() if l.startswith("HASIL_JSON ")]
                if r.returncode != 0 or not baris:
                    raise RuntimeError(f"proses evaluasi berhenti (kode {r.returncode}); stderr: {r.stderr[-300:]}")
                return json.loads(baris[-1][len("HASIL_JSON "):])
            tahap(d, st, nama, t_eval)
        for p in [xt_path, ref_path]:
            os.remove(p)


def evaluasi_satu_file(a):
    """Mode --eval_file: evaluasi satu file .onnx/.tflite (dipanggil sebagai proses terpisah).
    Mencetak 'HASIL_JSON {...}' berisi akurasi, macro-F1, kesamaan dengan PyTorch, ukuran, dan mode runtime."""
    Xt = np.load(a.xt, mmap_mode="r")
    ref = np.load(a.ref)
    y = np.load(a.y)
    f = a.eval_file
    if f.endswith(".onnx"):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        sess = ort.InferenceSession(f, so, providers=["CPUExecutionProvider"])
        logits = np.concatenate([sess.run(None, {"input": np.ascontiguousarray(Xt[i:i + 1])})[0] for i in range(len(Xt))])
        info = {"runtime": f"ONNX Runtime {ort.__version__} (CPUExecutionProvider)"}
    else:
        try:
            from ai_edge_litert.interpreter import Interpreter, OpResolverType
        except ImportError:
            import tensorflow as tf
            Interpreter, OpResolverType = tf.lite.Interpreter, tf.lite.experimental.OpResolverType
        try:                                                     # XNNPACK dulu; bila ditolak, kernel bawaan TFLite
            it = Interpreter(model_path=f, num_threads=a.threads)
            it.allocate_tensors()
            mode = "XNNPACK"
        except RuntimeError:
            it = Interpreter(model_path=f, num_threads=a.threads,
                             experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
            it.allocate_tensors()
            mode = "kernel bawaan TFLite (tanpa XNNPACK)"
        inp, out = it.get_input_details()[0], it.get_output_details()[0]
        logits = []
        for i in range(len(Xt)):
            x = np.ascontiguousarray(Xt[i:i + 1].transpose(0, 2, 3, 1))   # NCHW -> NHWC
            if inp["dtype"] in (np.int8, np.uint8):                      # input terkuantisasi -> skala ke integer
                sc, zp = inp["quantization"]
                x = np.clip(np.round(x / sc + zp), np.iinfo(inp["dtype"]).min, np.iinfo(inp["dtype"]).max).astype(inp["dtype"])
            it.set_tensor(inp["index"], x)
            it.invoke()
            o = it.get_tensor(out["index"]).astype(np.float32)
            if out["dtype"] in (np.int8, np.uint8):                      # output terkuantisasi -> kembali ke float
                sc, zp = out["quantization"]
                o = (o - zp) * sc
            logits.append(o.reshape(1, -1))
        logits = np.concatenate(logits)
        info = {"runtime": "TFLite", "mode_interpreter": mode, "dtype_input": str(np.dtype(inp["dtype"]))}
    np.save(f.rsplit(".", 1)[0] + "_logit.npy", logits)
    hasil = {**metrik(y, logits.argmax(1)), "n_eval": int(len(y)),
             "prediksi_sama_pytorch": float((logits.argmax(1) == ref.argmax(1)).mean()),
             "ukuran_MB": os.path.getsize(f) / 2**20, **info}
    print("HASIL_JSON " + json.dumps(hasil), flush=True)


if __name__ == "__main__":
    main()
