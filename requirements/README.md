# Environments per stage

| File | Stage | Platform |
|---|---|---|
| `training.txt` | 2, 4 (dataset, training) | Kaggle/Colab, Tesla T4 (torch 2.11.0+cu130 on Kaggle) |
| `statistics.txt` | 5 (statistics) | any CPU |
| `conversion_6a_6c.txt` | 6a, 6c (ONNX, onnx2tf, ONNX Runtime quantization) | Kaggle CPU, isolated Python 3.12 venv |
| `conversion_6d_litert_torch.txt` | 6d (MobileViT-S PyTorch to TFLite) | Kaggle CPU, isolated Python 3.11 venv |
| `latency_pc.txt` | 6b (PC latency) | Windows 11, Intel Core i3-12100, Python 3.13 |

Phone latency uses the official TensorFlow Lite `benchmark_model` binaries (no Python on the phone) and Android platform-tools (adb).
