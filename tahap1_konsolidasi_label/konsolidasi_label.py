"""Tahap 1 artikel 2: konsolidasi label 3 anotator data validasi Zoom.

Input : input_anotator/Anotator_{1,2,3}.xlsx (salinan dari <folder data validasi (rahasia, tidak dibagikan)>)
        adjudikasi_keputusan.csv (keputusan peneliti untuk frame tanpa mayoritas)
Output: label_final.csv, adjudikasi.csv, kappa.csv, laporan_tahap1.xlsx (folder ini)

Kappa Cohen dihitung dua cara (implementasi manual dan scikit-learn), kappa Fleiss
dihitung dua cara (rumus per-item dan rumus matriks); skrip berhenti jika hasilnya berbeda.
Interval kepercayaan 95% memakai bootstrap per frame (2000 ulangan, seed 42).
"""
import csv
import os
from collections import Counter

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from sklearn.metrics import cohen_kappa_score

HERE = os.path.dirname(os.path.abspath(__file__))
# Salinan beku (snapshot) file anotator yang dipakai untuk perhitungan ini.
# Asal: <folder data validasi (rahasia, tidak dibagikan)>/Anotator_{1,2,3}.xlsx
SRC = os.path.join(HERE, "input_anotator")
CLASSES = ["Netral", "Senang", "Terkejut", "Sedih", "Marah", "Jijik", "Takut", "Meremehkan", "Tidak Jelas"]
ANN = {1: "A1", 2: "A2", 3: "A3"}
PAIRS = [(1, 2), (1, 3), (2, 3)]
EXCLUDE = "Tidak Jelas"


# ------------------------------------------------------------------ baca data
def read(k):
    wb = load_workbook(os.path.join(SRC, f"Anotator_{k}.xlsx"), data_only=True)
    name = wb["Petunjuk"]["B3"].value
    rows = [r for r in wb["Label"].iter_rows(min_row=2, values_only=True) if any(v is not None for v in r)]
    return name, [(int(r[0]), r[1], r[2], r[3]) for r in rows]


data, names = {}, {}
for k in ANN:
    names[k], data[k] = read(k)

keys = [(r[0], r[1]) for r in data[1]]
for k in (2, 3):
    assert [(r[0], r[1]) for r in data[k]] == keys, f"Urutan frame Anotator_{k} berbeda"
for k in ANN:
    bad = {r[2] for r in data[k]} - set(CLASSES)
    assert not bad, f"Label tidak valid di Anotator_{k}: {bad}"
N = len(keys)
L = {k: [r[2] for r in data[k]] for k in ANN}
NOTE = {k: [r[3] for r in data[k]] for k in ANN}


# ------------------------------------------------------------------ kappa
def cohen_manual(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(a) | set(b)) / n ** 2
    return po, pe, (1.0 if pe == 1 else (po - pe) / (1 - pe))


def fleiss_items(mat):
    """mat: n_items x n_cat, isi jumlah rater per kategori (rumus Fleiss 1971)."""
    n, r = mat.shape[0], mat.sum(axis=1)[0]
    Pi = (np.sum(mat ** 2, axis=1) - r) / (r * (r - 1))
    pj = mat.sum(axis=0) / (n * r)
    Pbar, Pe = Pi.mean(), np.sum(pj ** 2)
    return Pbar, Pe, (1.0 if Pe == 1 else (Pbar - Pe) / (1 - Pe))


def fleiss_alt(labels_by_rater):
    """Rumus alternatif: rata-rata kesepakatan pasangan per item, Pe dari proporsi gabungan."""
    items = list(zip(*labels_by_rater))
    r = len(labels_by_rater)
    agree = [sum(x == y for i, x in enumerate(it) for y in it[i + 1:]) / (r * (r - 1) / 2) for it in items]
    allv = Counter(v for it in items for v in it)
    tot = sum(allv.values())
    Pe = sum((c / tot) ** 2 for c in allv.values())
    Pbar = float(np.mean(agree))
    return Pbar, Pe, (1.0 if Pe == 1 else (Pbar - Pe) / (1 - Pe))


def matrix(labels_by_rater):
    m = np.zeros((len(labels_by_rater[0]), len(CLASSES)), dtype=int)
    for lab in labels_by_rater:
        for i, v in enumerate(lab):
            m[i, CLASSES.index(v)] += 1
    return m


def boot_ci(fn, n, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        v = fn(idx)
        if not np.isnan(v):
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def interp(k):
    if k < 0: return "Buruk (poor)"
    if k <= 0.20: return "Sangat lemah (slight)"
    if k <= 0.40: return "Lemah (fair)"
    if k <= 0.60: return "Sedang (moderate)"
    if k <= 0.80: return "Substansial (substantial)"
    return "Hampir sempurna (almost perfect)"


def safe_cohen(a, b):
    if len(set(a) | set(b)) < 2:
        return np.nan
    return cohen_manual(a, b)[2]


kappa_rows = []
for i, j in PAIRS:
    a, b = L[i], L[j]
    po, pe, k_man = cohen_manual(a, b)
    k_sk = cohen_kappa_score(a, b)
    assert abs(k_man - k_sk) < 1e-9, f"Cohen {i}-{j} beda: {k_man} vs {k_sk}"
    lo, hi = boot_ci(lambda idx: safe_cohen([a[t] for t in idx], [b[t] for t in idx]), N)
    kappa_rows.append([f"Cohen {ANN[i]} vs {ANN[j]}", N, po, pe, k_man, lo, hi, interp(k_man)])

mat = matrix([L[1], L[2], L[3]])
Pb, Pe, kf = fleiss_items(mat)
Pb2, Pe2, kf2 = fleiss_alt([L[1], L[2], L[3]])
assert abs(kf - kf2) < 1e-9, f"Fleiss beda: {kf} vs {kf2}"


def fleiss_idx(idx):
    m = mat[idx]
    if np.count_nonzero(m.sum(axis=0)) < 2:
        return np.nan
    return fleiss_items(m)[2]


lo, hi = boot_ci(fleiss_idx, N)
kappa_rows.append(["Fleiss A1, A2, A3", N, Pb, Pe, kf, lo, hi, interp(kf)])

# ------------------------------------------------------------------ label final
# Keputusan adjudikasi (opsional): frame tanpa mayoritas yang sudah diputuskan peneliti.
ADJ_FILE = os.path.join(HERE, "adjudikasi_keputusan.csv")
ADJ = {}
if os.path.exists(ADJ_FILE):
    with open(ADJ_FILE, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            assert r["Label_Adjudikasi"] in CLASSES, r
            ADJ[int(r["No"])] = r["Label_Adjudikasi"]
final_rows, adj = [], []
for t, (no, f) in enumerate(keys):
    labs = [L[k][t] for k in ANN]
    c = Counter(labs).most_common()
    top, cnt = c[0]
    if cnt == 3:
        final, status = top, "Sepakat penuh (3/3)"
    elif cnt == 2:
        final, status = top, "Mayoritas (2/3)"
    elif no in ADJ:
        final, status = ADJ[no], "Adjudikasi"
    else:
        final, status = "PERLU ADJUDIKASI", "Tidak ada mayoritas"
    use = "Ya" if final not in (EXCLUDE, "PERLU ADJUDIKASI") else "Tidak"
    base = os.path.basename(f)[:-4]  # segmen_002_bottom3_f000225
    seg, rest = base[:10], base[11:]
    clip, frame = rest.rsplit("_f", 1)
    row = [no, f, seg, clip, int(frame), *labs, final, status, use,
           *[NOTE[k][t] or "" for k in ANN]]
    final_rows.append(row)
    if cnt < 3:
        adj.append(row)

HEAD = ["No", "File_Gambar", "Segmen", "Klip", "Frame", "Label_A1", "Label_A2", "Label_A3",
        "Label_Final", "Status", "Dipakai_Test_Set", "Catatan_A1", "Catatan_A2", "Catatan_A3"]


def wcsv(name, head, rows):
    with open(os.path.join(HERE, name), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)


KHEAD = ["Ukuran", "N_frame", "Po_kesepakatan_teramati", "Pe_kesepakatan_kebetulan", "Kappa",
         "CI95_bawah", "CI95_atas", "Interpretasi_Landis_Koch"]
wcsv("label_final.csv", HEAD, final_rows)
wcsv("adjudikasi.csv", HEAD, [r for r in adj if r[8] == "PERLU ADJUDIKASI"])
wcsv("kappa.csv", KHEAD, [[r[0], r[1]] + [round(x, 4) for x in r[2:7]] + [r[7]] for r in kappa_rows])

# ------------------------------------------------------------------ excel laporan
H = PatternFill("solid", fgColor="1F4E79")
HF = Font(name="Arial", bold=True, color="FFFFFF")
F = Font(name="Arial")
B = Font(name="Arial", bold=True)
RED = PatternFill("solid", fgColor="F8CBAD")
YEL = PatternFill("solid", fgColor="FFF2CC")
GRN = PatternFill("solid", fgColor="E2EFDA")


def table(ws, r0, head, rows, widths=None, fmt=None):
    for j, h in enumerate(head, 1):
        c = ws.cell(r0, j, h)
        c.font, c.fill = HF, H
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for i, row in enumerate(rows, r0 + 1):
        for j, v in enumerate(row, 1):
            c = ws.cell(i, j, v)
            c.font = F
            if fmt and isinstance(v, float):
                c.number_format = fmt
    if widths:
        for j, w in enumerate(widths, 1):
            ws.column_dimensions[ws.cell(1, j).column_letter].width = w
    return r0 + len(rows) + 1


wb = Workbook()
ws = wb.active
ws.title = "Ringkasan"
dist_final = Counter(r[8] for r in final_rows)
stat = Counter(r[9] for r in final_rows)
n_use = sum(r[10] == "Ya" for r in final_rows)
lines = [
    ("Tahap 1 — Konsolidasi Label Data Validasi (Zoom)", True),
    ("", False),
    (f"Jumlah frame: {N} (1 frame per klip, 127 klip)", False),
    (f"Anotator 1: {names[1]} | Anotator 2: {names[2]} | Anotator 3: {names[3]} (template anotasi disiapkan dengan bantuan AI; semua label diisi langsung oleh anotator)", False),
    ("Skema label: 8 kelas FER+ + 'Tidak Jelas'", False),
    ("Aturan label final: majority vote (minimal 2 dari 3 anotator). Tanpa mayoritas = perlu adjudikasi.", False),
    ("Frame berlabel final 'Tidak Jelas' dikeluarkan dari test set.", False),
    ("", False),
    (f"Sepakat penuh (3/3): {stat['Sepakat penuh (3/3)']}  |  Mayoritas (2/3): {stat['Mayoritas (2/3)']}  |  Diputuskan lewat adjudikasi: {stat['Adjudikasi']}  |  Belum diputuskan: {stat['Tidak ada mayoritas']}", True),
    ("Kappa dihitung dari label independen sebelum adjudikasi (praktik standar).", False),
    (f"Frame yang dipakai sebagai test set: {n_use} dari {N}", True),
    ("", False),
    ("Verifikasi perhitungan: Cohen kappa dicocokkan dengan scikit-learn; Fleiss kappa dihitung dengan dua rumus berbeda; keduanya identik.", False),
    ("CI 95%: bootstrap per frame, 2000 ulangan, seed 42. Interpretasi: Landis & Koch (1977).", False),
]
for i, (t, b) in enumerate(lines, 1):
    ws.cell(i, 1, t).font = Font(name="Arial", bold=b, size=14 if i == 1 else 11)
ws.column_dimensions["A"].width = 120

k = wb.create_sheet("Kappa")
table(k, 1, KHEAD, kappa_rows, [22, 9, 14, 14, 10, 11, 11, 30], "0.000")

d = wb.create_sheet("Distribusi")
rows = []
for c in CLASSES + ["PERLU ADJUDIKASI"]:
    rows.append([c, *[L[a].count(c) for a in ANN], dist_final.get(c, 0)])
rows.append(["Total", N, N, N, N])
table(d, 1, ["Kelas", "A1", "A2", "A3", "Label final"], rows, [22, 8, 8, 8, 12])

for i, j in PAIRS:
    cm = wb.create_sheet(f"CM {ANN[i]}-{ANN[j]}")
    cm.cell(1, 1, f"Baris = {ANN[i]} ({names[i]}), kolom = {ANN[j]} ({names[j]})").font = B
    present = [c for c in CLASSES if c in L[i] or c in L[j]]
    rws = [[r] + [sum(1 for x, y in zip(L[i], L[j]) if x == r and y == c) for c in present] for r in present]
    table(cm, 3, [f"{ANN[i]} \\ {ANN[j]}"] + present, rws, [16] + [12] * len(present))
    for t, r in enumerate(present):
        cm.cell(4 + t, 2 + t).fill = GRN

lf = wb.create_sheet("Label_Final")
table(lf, 1, HEAD, final_rows, [6, 40, 12, 10, 8, 12, 12, 12, 18, 20, 10, 30, 30, 30])
for i, r in enumerate(final_rows, 2):
    if r[8] == "PERLU ADJUDIKASI":
        for j in range(1, len(HEAD) + 1):
            lf.cell(i, j).fill = RED
    elif r[9].startswith("Mayoritas"):
        for j in range(1, len(HEAD) + 1):
            lf.cell(i, j).fill = YEL
lf.freeze_panes = "C2"
lf.auto_filter.ref = f"A1:N{N + 1}"

ad = wb.create_sheet("Perlu_Ditinjau")
ad.cell(1, 1, "Frame yang tidak disepakati penuh (merah = tanpa mayoritas, kuning = mayoritas 2/3)").font = B
table(ad, 2, HEAD, adj, [6, 40, 12, 10, 8, 12, 12, 12, 18, 20, 10, 30, 30, 30])
for i, r in enumerate(adj, 3):
    fill = RED if r[8] == "PERLU ADJUDIKASI" else YEL
    for j in range(1, len(HEAD) + 1):
        ad.cell(i, j).fill = fill

wb.save(os.path.join(HERE, "laporan_tahap1.xlsx"))

# ------------------------------------------------------------------ cetak ringkasan
print("Nama anotator:", names)
print("N frame:", N)
for r in kappa_rows:
    print(f"{r[0]:<20} Po={r[2]:.4f} Pe={r[3]:.4f} kappa={r[4]:.4f} CI95=[{r[5]:.4f}, {r[6]:.4f}] {r[7]}")
print("Status:", dict(stat))
print("Distribusi per anotator:")
for c in CLASSES:
    print(f"  {c:<12} A1={L[1].count(c):>3} A2={L[2].count(c):>3} A3={L[3].count(c):>3} final={dist_final.get(c, 0):>3}")
print("  PERLU ADJUDIKASI final=", dist_final.get("PERLU ADJUDIKASI", 0))
print("Dipakai test set:", n_use)
print("Frame tidak sepakat penuh:")
for r in adj:
    print(f"  #{r[0]:>3} {r[3]:<8} {r[2]}  A1={r[5]:<11} A2={r[6]:<11} A3={r[7]:<11} -> {r[8]}")
