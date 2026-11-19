"""Tahap 4 artikel 2: training dan evaluasi model FER pada FER+ (mode majority).

Semua model memakai resep yang sama (lihat DESAIN_EKSPERIMEN.md):
  input 48x48 grayscale -> 3 kanal -> resize 128x128, normalisasi sesuai bobot pretrained (ImageNet),
  augmentasi GPU (flip, rotasi +-10 derajat, skala 0.9-1.1, translasi +-8%),
  AdamW lr 1e-4, weight decay 0.05, batch 128, 30 epoch, warmup 2 epoch + cosine,
  cross-entropy + label smoothing 0.1 + bobot kelas sqrt(inverse frequency),
  checkpoint terbaik dipilih dari macro-F1 validasi, test dievaluasi sekali di akhir.
Setiap run disimpan ke <out>/runs/<model>_s<seed>/ dan dilewati jika result.json sudah ada (bisa dilanjutkan).

Pemakaian:
  python train_fer.py --data ferplus_majority.npz --out hasil [--models resnet18 ...] [--seeds 42 43 44]

Keluaran per run (<out>/runs/<model>_s<seed>/):
  best.pt      bobot model pada epoch dengan macro-F1 validasi tertinggi
  probs.npz    probabilitas prediksi val & test (untuk uji statistik Tahap 5)
  result.json  metrik val & test, riwayat per epoch, konfigurasi, versi software
"""
import argparse
import json
import math
import os
import platform
import random
import time

import numpy as np
import timm                      # pustaka model pretrained (ResNet, MobileNet, EfficientNet, MobileViT, ViT, DeiT)
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

# Enam model yang dibandingkan (nama sesuai timm). Urutan: CNN standar -> CNN ringan -> hybrid -> transformer.
MODELS = ["resnet18", "mobilenetv3_large_100", "efficientnet_b0", "mobilevit_s",
          "deit_small_patch16_224", "vit_base_patch16_224"]


def seed_all(s):
    """Menyamakan semua sumber bilangan acak agar hasil bisa diulang (reproducible) untuk seed yang sama."""
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def build(name, img, nc, pretrained):
    """Membuat model timm dengan kepala klasifikasi nc kelas.

    Untuk ViT/DeiT (nama berisi 'patch16') ukuran input diset ke `img` (128) sehingga
    positional embedding diinterpolasi dari grid 14x14 (224 px) ke 8x8 (128 px).
    Mengembalikan juga mean/std normalisasi yang dipakai saat model dilatih di ImageNet.
    """
    kw = {"img_size": img} if "patch16" in name else {}
    m = timm.create_model(name, pretrained=pretrained, num_classes=nc, **kw)
    cfg = m.pretrained_cfg
    mean = torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1)
    std = torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1)
    return m, mean, std


def prep(xb, img, mean, std, train):
    """Pra-pemrosesan satu batch citra di GPU.

    xb: tensor uint8 B x 48 x 48 (grayscale). Langkah:
      1. skala piksel ke 0..1 dan tambah dimensi kanal;
      2. resize bilinear ke img x img (128);
      3. (hanya saat training) augmentasi acak per citra memakai satu transformasi affine:
         flip horizontal p=0,5, rotasi +-10 derajat, skala 0,9-1,1, translasi +-8%;
      4. salin ke 3 kanal (model pretrained ImageNet butuh RGB);
      5. normalisasi dengan mean/std pretrained.
    """
    x = xb.float().div_(255).unsqueeze(1)                       # B,1,48,48
    x = F.interpolate(x, size=(img, img), mode="bilinear", align_corners=False)
    if train:
        B = x.shape[0]
        ang = (torch.rand(B, device=x.device) * 2 - 1) * math.radians(10)       # sudut rotasi acak
        sc = 1 / (0.9 + torch.rand(B, device=x.device) * 0.2)                   # faktor skala acak
        tx = (torch.rand(B, device=x.device) * 2 - 1) * 0.08 * 2                # geser horizontal (koordinat -1..1)
        ty = (torch.rand(B, device=x.device) * 2 - 1) * 0.08 * 2                # geser vertikal
        flip = torch.where(torch.rand(B, device=x.device) < 0.5, -1.0, 1.0)     # -1 = dicerminkan
        cos, sin = torch.cos(ang) * sc, torch.sin(ang) * sc
        # matriks affine 2x3 per citra, lalu diterapkan dengan grid_sample (interpolasi bilinear)
        theta = torch.stack([torch.stack([cos * flip, -sin, tx], 1),
                             torch.stack([sin * flip, cos, ty], 1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    x = x.expand(-1, 3, -1, -1)                                  # 1 kanal -> 3 kanal
    return (x - mean) / std


@torch.no_grad()
def predict(model, X, img, mean, std, bs, dev, amp):
    """Menghitung probabilitas softmax untuk seluruh X (tanpa augmentasi), per batch berukuran bs."""
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            out.append(model(prep(X[i:i + bs], img, mean, std, False)).float().softmax(1).cpu())
    return torch.cat(out).numpy()


def metrics(y, p, classes):
    """Menghitung metrik evaluasi dari label benar y dan probabilitas p.

    macro-F1 adalah metrik utama karena kelas tidak seimbang (disgust/contempt sangat sedikit);
    balanced accuracy = rata-rata recall per kelas.
    """
    pred = p.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=range(len(classes)), zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=range(len(classes)), zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "per_class": {c: {"precision": float(a), "recall": float(b), "f1": float(d), "support": int(e)}
                      for c, a, b, d, e in zip(classes, pr, rc, f1, sup)},
        "confusion_matrix": confusion_matrix(y, pred, labels=range(len(classes))).tolist(),
    }


def run(name, seed, D, a, dev):
    """Melatih satu model dengan satu seed, memilih checkpoint terbaik, lalu mengevaluasi test sekali."""
    rdir = os.path.join(a.out, "runs", f"{name}_s{seed}")
    # Run yang sudah selesai dilewati -> training bisa dilanjutkan jika sesi terputus.
    if os.path.exists(os.path.join(rdir, "result.json")):
        print(f"[lewati] {name} seed {seed} sudah selesai")
        return
    os.makedirs(rdir, exist_ok=True)
    seed_all(seed)
    classes = [str(c) for c in D["classes"]]
    nc = len(classes)

    # ---- Data: seluruh dataset dimuat ke memori GPU sekali (kecil: 31 ribu citra 48x48)
    Xtr, ytr = D["X_train"], D["y_train"]
    if a.subset:                                   # mode uji cepat: hanya N sampel pertama
        Xtr, ytr = Xtr[:a.subset], ytr[:a.subset]
    Xtr_t = torch.from_numpy(Xtr).to(dev)
    ytr_t = torch.from_numpy(ytr).to(dev)
    Xva = torch.from_numpy(D["X_val"][:a.subset or None]).to(dev)
    yva = D["y_val"][:a.subset or None]
    Xte = torch.from_numpy(D["X_test"][:a.subset or None]).to(dev)
    yte = D["y_test"][:a.subset or None]

    # ---- Loss: bobot kelas sqrt(N / (K * n_kelas)), dinormalisasi ke rata-rata 1.
    # Versi akar dipakai agar kelas sangat kecil (disgust/contempt) tidak mendapat bobot ekstrem.
    cnt = np.bincount(D["y_train"], minlength=nc).astype(float)
    w = np.sqrt(cnt.sum() / (nc * cnt))
    w = w / w.mean()
    crit = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev), label_smoothing=0.1)

    # ---- Model, optimizer, jadwal learning rate
    model, mean, std = build(name, a.img, nc, not a.no_pretrained)
    model.to(dev)
    mean, std = mean.to(dev), std.to(dev)
    amp = dev.type == "cuda"                       # mixed precision (FP16) hanya di GPU
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    steps_per_ep = math.ceil(len(Xtr_t) / a.bs)
    total, warm = a.epochs * steps_per_ep, 2 * steps_per_ep
    # LR naik linear selama 2 epoch (warmup), lalu turun mengikuti kurva cosine sampai ~0 di akhir training.
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)   # mencegah underflow gradien pada FP16

    hist, best, t0 = [], -1.0, time.time()
    for ep in range(a.epochs):
        # ---- Satu epoch training: urutan data diacak, diproses per batch
        model.train()
        te = time.time()
        perm = torch.randperm(len(Xtr_t), device=dev)
        tl, n = 0.0, 0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            x = prep(Xtr_t[idx], a.img, mean, std, True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                loss = crit(model(x), ytr_t[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item() * len(idx)
            n += len(idx)
        # ---- Evaluasi validasi di akhir epoch (data test TIDAK disentuh di sini)
        pv = predict(model, Xva, a.img, mean, std, 256, dev, amp)
        mv = metrics(yva, pv, classes)
        hist.append({"epoch": ep + 1, "train_loss": tl / n, "val_acc": mv["accuracy"],
                     "val_macro_f1": mv["macro_f1"], "epoch_sec": time.time() - te})
        print(f"{name} s{seed} ep{ep + 1:02d} loss {tl / n:.4f} val_acc {mv['accuracy']:.4f} "
              f"val_mF1 {mv['macro_f1']:.4f} ({time.time() - te:.0f}s)", flush=True)
        # Simpan bobot hanya jika macro-F1 validasi membaik (pemilihan checkpoint)
        if mv["macro_f1"] > best:
            best = mv["macro_f1"]
            torch.save(model.state_dict(), os.path.join(rdir, "best.pt"))
            best_ep = ep + 1

    # ---- Evaluasi akhir: muat checkpoint terbaik, lalu prediksi val dan test (test hanya sekali di sini)
    model.load_state_dict(torch.load(os.path.join(rdir, "best.pt"), map_location=dev))
    pv = predict(model, Xva, a.img, mean, std, 256, dev, amp)
    pt = predict(model, Xte, a.img, mean, std, 256, dev, amp)
    np.savez_compressed(os.path.join(rdir, "probs.npz"), val=pv, test=pt, y_val=yva, y_test=yte)
    # ---- Simpan semua informasi run (metrik, riwayat, konfigurasi, versi software) untuk dokumentasi
    res = {
        "model": name, "seed": seed, "best_epoch": best_ep,
        "params_M": sum(p.numel() for p in model.parameters()) / 1e6,
        "train_minutes": (time.time() - t0) / 60,
        "mean_epoch_sec": float(np.mean([h["epoch_sec"] for h in hist])),
        "val": metrics(yva, pv, classes), "test": metrics(yte, pt, classes),
        "history": hist, "class_weights": w.tolist(), "classes": classes,
        "config": {k: v for k, v in vars(a).items()},
        "env": {"torch": torch.__version__, "timm": timm.__version__, "python": platform.python_version(),
                "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"},
    }
    with open(os.path.join(rdir, "result.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"[selesai] {name} s{seed}: test acc {res['test']['accuracy']:.4f} "
          f"macro-F1 {res['test']['macro_f1']:.4f} (epoch terbaik {best_ep})", flush=True)


def main():
    # ---- Argumen baris perintah (nilai default = resep eksperimen di DESAIN_EKSPERIMEN.md)
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)                                  # file ferplus_majority.npz
    ap.add_argument("--out", required=True)                                   # folder hasil
    ap.add_argument("--models", nargs="+", default=MODELS)                    # model yang dilatih
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])     # seed pengulangan
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--img", type=int, default=128)                           # ukuran input model (px)
    ap.add_argument("--bs", type=int, default=128)                            # batch size
    ap.add_argument("--lr", type=float, default=1e-4)                         # learning rate puncak
    ap.add_argument("--subset", type=int, default=0, help="uji cepat: pakai N sampel pertama saja")
    ap.add_argument("--no-pretrained", action="store_true")                   # (tidak dipakai di eksperimen)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    torch.backends.cudnn.benchmark = True          # cuDNN memilih algoritma konvolusi tercepat
    D = dict(np.load(a.data))
    # Urutan: semua model untuk seed pertama dulu, lalu seed berikutnya
    for s in a.seeds:
        for m in a.models:
            run(m, s, D, a, dev)


if __name__ == "__main__":
    main()
