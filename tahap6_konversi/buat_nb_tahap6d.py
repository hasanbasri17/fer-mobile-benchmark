"""Membuat notebook Kaggle Tahap 6d (MobileViT-S -> TFLite dengan ai-edge-torch, langsung dari PyTorch).

Sel data (fer2013.csv + fer2013new.csv -> ferplus_majority.npz, checksum identik Tahap 2) dan sel pencarian bobot
diambil apa adanya dari notebook Tahap 6a. Lingkungan konversi: virtual env BARU berisi ai-edge-torch (versi dipilih
resolver pip agar cocok dengan torch-nya), dicatat lengkap. Skrip konversi: konversi_6d_aiedge.py.
Pemakaian (dari folder artikel2): python tahap6_konversi/buat_nb_tahap6d.py
Di Kaggle: notebook artikel2-tahap6c-mobilevit-tflite (Input lengkap) -> File > Import Notebook -> Save & Run All.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
src6a = json.load(open(os.path.join(HERE, "tahap6a_penuh_kaggle.ipynb"), encoding="utf-8"))
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": s.strip("\n").splitlines(True)})
ambil = lambda i: "".join(src6a["cells"][i]["source"])

md("""
# Artikel 2 — Tahap 6d: MobileViT-S ke TFLite dengan ai-edge-torch (langsung dari PyTorch)

**Penelitian:** *Facial Emotion Classification for Usability Evaluation of Mobile E-Learning Applications* (Hasan Basri, Universitas Terbuka, 2026).

## Latar belakang
| Tahap | Jalur | Hasil |
|---|---|---|
| 6a | ONNX opset 17 → onnx2tf | gagal (LayerNormalization) |
| 6c | ONNX opset 16 → onnx2tf (strict mode dimatikan) | file terbentuk, **akurasi rusak ±6%** (penataan ulang dimensi salah) |
| **6d** | **PyTorch → ai-edge-torch → TFLite** (tanpa ONNX) | notebook ini |

## Tujuan
TFLite FP32, FP16, dan INT8-bobot untuk MobileViT-S (bobot seed 42 sesi 2), masing-masing **diverifikasi akurasinya pada
3.153 citra test FER+** terhadap PyTorch. Hanya file yang prediksinya ≥ 99% sama dengan PyTorch yang dipakai untuk uji latensi HP.
Berjalan di CPU (tanpa kuota GPU). Hasil di `tahap6d/`.
""")
md("""
## Langkah 0 — Lingkungan ai-edge-torch (virtual env terpisah) dan catat versi
""")
code("""
import os, sys, time, json, glob, shutil, hashlib, datetime, subprocess
BASE, TMP = '/kaggle/working', '/kaggle/temp'
OUTDIR = 'tahap6d'
os.makedirs(f'{BASE}/{OUTDIR}', exist_ok=True); os.makedirs(TMP, exist_ok=True)
T_MULAI = time.time()
VENV = f'{TMP}/venv_aiedge'
PY = f'{VENV}/bin/python'

!pip -q install uv
!uv venv -q -p 3.11 {VENV}
!uv pip install -q -p {PY} --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match litert-torch torchvision timm==1.0.15 pandas scikit-learn tensorflow

cek = '''
import json, importlib.metadata as md
v = {}
for p in ['torch', 'torchvision', 'timm', 'litert-torch', 'ai-edge-torch', 'ai-edge-litert', 'tensorflow', 'tf-nightly', 'scikit-learn', 'numpy']:
    try: v[p] = md.version(p)
    except Exception: v[p] = 'tidak ada'
for mod in ['torch', 'timm', 'litert_torch', 'ai_edge_litert.interpreter']:
    try: __import__(mod); v['import_' + mod] = 'ok'
    except Exception as e: v['import_' + mod] = repr(e)[:200]
print(json.dumps(v))
'''
r = subprocess.run([PY, '-c', cek], capture_output=True, text=True)
VERSI = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else {'galat': r.stderr[-800:]}
print(json.dumps(VERSI, indent=1))
assert VERSI.get('import_litert_torch') == 'ok', 'litert-torch gagal di-import'
""")
for i in [3, 4, 5, 6, 7, 9]:                      # data FER+ identik Tahap 2 (markdown + build + pack + train_fer + cek sha)
    c = src6a["cells"][i]
    (md if c["cell_type"] == "markdown" else code)(ambil(i))
md("""
## Langkah 2 — Temukan bobot model
""")
code("""
w = glob.glob('/kaggle/input/**/hasil/runs/mobilevit_s_s42/best.pt', recursive=True)
assert w, 'bobot tidak ditemukan: tempelkan Output notebook hasan17/notebook1db2f9f12c lewat Add Input'
RUNS = os.path.dirname(os.path.dirname(w[0]))
print('Folder bobot:', RUNS)
""")
md("""
## Langkah 3 — Konversi ai-edge-torch + evaluasi akurasi setiap file TFLite
""")
code("%%writefile /kaggle/temp/konversi_6d_aiedge.py\n" + open(os.path.join(HERE, "konversi_6d_aiedge.py"), encoding="utf-8").read())
code("""
cmd = [PY, f'{TMP}/konversi_6d_aiedge.py', '--data', f'{TMP}/ferplus_majority.npz', '--weights', RUNS,
       '--train_fer', TMP, '--out', f'{BASE}/{OUTDIR}']
with open(f'{BASE}/{OUTDIR}/log_konversi_6d.txt', 'w') as log:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        log.write(line); log.flush()
        if not any(k in line for k in ['Warning', 'warn(', 'absl', 'cuInit', 'tf_tfl_flatbuffer', 'mlir_graph']):
            print(line, end='', flush=True)
    p.wait()
print('kode keluar', p.returncode)
""")
md("""
## Langkah 4 — Dokumentasi lingkungan
""")
code("""
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
dok = {'tahap': '6d', 'selesai': datetime.datetime.now().isoformat(timespec='seconds'),
       'durasi_total_menit': round((time.time() - T_MULAI) / 60, 1), 'platform': 'Kaggle Notebook (CPU)', 'versi': VERSI,
       'checksum_skrip': {f: sha(f'{TMP}/{f}') for f in ['build_ferplus.py', 'pack_npz.py', 'train_fer.py', 'konversi_6d_aiedge.py']}}
json.dump(dok, open(f'{BASE}/{OUTDIR}/dokumentasi_lingkungan.json', 'w'), indent=1); print(json.dumps(dok, indent=1))
!ls -la {BASE}/{OUTDIR}
""")
nb = {"cells": cells, "metadata": src6a["metadata"], "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "tahap6d_mobilevit_aiedge_kaggle.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Tersimpan:", out, "| jumlah sel:", len(cells))
