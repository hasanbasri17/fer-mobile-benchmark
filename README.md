# Deployment-oriented benchmark of facial expression recognition (FER) models for mobile usability evaluation

Code, notebooks, and aggregated results for the article
**"Deployment-Oriented Facial Expression Classification for Usability Evaluation of Mobile Applications:
Benchmarking CNNs, Hybrid Transformers, and Vision Transformers under Conversion and Post-Training Quantization"**
(Hasan Basri, Universitas Terbuka; manuscript in preparation for *Signal, Image and Video Processing*).

Six architectures from three families are trained with an identical recipe on FER+ (8 classes, 3 seeds), compared with
paired significance tests, converted to mobile formats (ONNX Runtime FP32/FP16/INT8, TensorFlow Lite), and measured for
latency on a desktop CPU and on an Android phone.

| Model | Params (M) | FER+ test acc. % (mean ± sd, 3 seeds) | PC latency, ORT FP32 (ms) | Phone latency, TFLite FP32 (ms) |
|---|---|---|---|---|
| ResNet-18 | 11.18 | 82.19 ± 0.30 | 5.62 | 24.13 |
| MobileNetV3-Large | 4.21 | 81.77 ± 0.70 | 2.47 | 5.52 |
| EfficientNet-B0 | 4.02 | 82.90 ± 0.50 | 3.76 | 10.62 |
| **MobileViT-S** | 4.94 | **86.15 ± 0.32** | 7.54 | **22.52** |
| DeiT-S/16 | 21.62 | 86.58 ± 0.15 | 16.49 | 57.76 |
| ViT-B/16 | 85.70 | 87.34 ± 0.11 | 62.76 | 205.88 |

PC: Intel Core i3-12100, ONNX Runtime 1.23.2, 4 threads, batch 1. Phone: Redmi Note 9 Pro (Snapdragon 720G, Android 12),
TFLite `benchmark_model`, CPU/XNNPACK, 4 threads, batch 1. Medians; full tables in `tahap6b_latensi/`.

## Repository layout
Folder names follow the original Indonesian working structure (`tahap` = stage), so every script runs without path changes.

| Folder | Stage | Main files |
|---|---|---|
| `tahap1_konsolidasi_label/` | Label consolidation of 3 annotators (validation set) — **code only** | `konsolidasi_label.py` |
| `tahap2_dataset_ferplus/` | Build FER+ (majority mode) from FER2013 + FERPlus labels | `build_ferplus.py` |
| `tahap4_training/` | Training (identical recipe, seeds 42/43/44) | `train_fer.py`, `pack_npz.py`, `DESAIN_EKSPERIMEN.md`, Colab/Kaggle notebooks, per-run `result.json` and test `probs.npz` |
| `tahap5_statistik/` | Bootstrap CI, McNemar + Holm, paired bootstrap, per-class metrics, cross-check | `analisis_statistik.py`, `verifikasi_silang.py`, `hasil/` |
| `tahap5b_zoom/` | Cross-domain evaluation on video frames — **code only** | `evaluasi_zoom.py` |
| `tahap6_konversi/` | ONNX / TFLite conversion and accuracy of every format (Kaggle CPU) | `konversi_tahap6.py`, `konversi_6d_aiedge.py` (litert-torch), notebooks 6a/6c/6d, `README_TAHAP6A.md` |
| `tahap6b_latensi/` | Latency on PC (ONNX Runtime) and phone (TFLite via ADB) | `latensi_pc.py`, `latensi_hp.sh`, `ringkas_latensi_hp.py`, `README_TAHAP6B.md`, `hasil/`, `hasil_hp/` |
| `tahap7_penulisan/gambar/` | Research-flow figure (draw.io source + PNG) | `Gambar1_alur_penelitian.drawio` |
| `requirements/` | Pinned environments per stage | |

Each stage has a README (in Indonesian) documenting the method, the results, and every problem encountered with its fix.

## Data
**Training/test data are not redistributed.** Obtain them from the original sources and verify the checksums:

| File | Source | SHA-256 |
|---|---|---|
| `fer2013.csv` | Kaggle: <https://www.kaggle.com/datasets/deadskull7/fer2013> | `3b8d9617d1017f34733c8f2474d7784c563ce86c40a86ac12c2d37cc968f871b` |
| `fer2013new.csv` (FER+ labels) | Microsoft FERPlus: <https://github.com/microsoft/FERPlus> | `9206e20d62f56475939f516847d61753e4860caeac9718b560129541b776fc2c` |

`tahap2_dataset_ferplus/build_ferplus.py` and `tahap4_training/pack_npz.py` produce `ferplus_majority.npz`
(train 25,060 / val 3,199 / test 3,153). Its content fingerprint must equal
`array_sha256 = 8374707e4ae95702091c55f15475adbbdf9124bc1f23d3397571a193eab30909` (checked automatically in the notebooks).

**Validation data (video recordings of participants, frames, annotator labels, face crops, per-frame predictions) are
confidential and are not shared**, to protect participant privacy. Only the code of the corresponding stages is published.

## Reproducing
1. **Dataset:** `python tahap2_dataset_ferplus/build_ferplus.py --fer2013 fer2013.csv --ferplus fer2013new.csv --out <dir> --no-images`,
   then `python tahap4_training/pack_npz.py fer2013.csv <dir>/labels_ferplus_majority.csv tahap4_training/ferplus_majority.npz`.
2. **Training:** `tahap4_training/training_kaggle_sesi2.ipynb` (Kaggle, Tesla T4), or
   `python tahap4_training/train_fer.py --data tahap4_training/ferplus_majority.npz --out hasil --seeds 42 43 44`.
3. **Statistics:** `python tahap5_statistik/analisis_statistik.py` and `python tahap5_statistik/verifikasi_silang.py`
   (they use the included `probs.npz`; no GPU needed).
4. **Conversion:** notebooks in `tahap6_konversi/` (Kaggle, CPU only; environments in `requirements/`).
   MobileViT-S TFLite: `tahap6d_mobilevit_aiedge_kaggle.ipynb` (litert-torch, PyTorch to TFLite directly).
5. **Latency:** PC: `python tahap6b_latensi/latensi_pc.py --models_dir <onnx dir> --akurasi_csv <ringkasan_konversi.csv>`.
   Phone: `bash tahap6b_latensi/latensi_hp.sh <adb> <dir with TFLite benchmark_model binaries> [models]`
   (official `android_aarch64_benchmark_model` and `..._plus_flex` binaries from the TensorFlow nightly bucket).

Trained weights (`best.pt`) and converted model files (ONNX/TFLite, about 2–3 GB) are not stored in this repository.

## AI assistance
An AI assistant based on a large language model (Claude, Anthropic) was used mainly for code recommendations, and also to
support manuscript drafting and to prepare the blank annotation template. All labels of the video frames were assigned directly
by the three human annotators; no labels generated by the assistant were used. All design decisions, verification of numbers,
and interpretation are the author's responsibility.

## Citation
See `CITATION.cff`. Please also cite the original works for FER2013, FER+, and each architecture used.

## License
Code: MIT (see `LICENSE`). FER2013 and FER+ remain under their original licenses and terms.
