"""Membuat laporan_tahap2.xlsx dari dataset/ringkasan_dataset.json."""
import json
import os

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill

HERE = os.path.dirname(os.path.abspath(__file__))
s = json.load(open(os.path.join(HERE, "dataset", "ringkasan_dataset.json"), encoding="utf-8"))
EMO = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
ID = ["Netral", "Senang", "Terkejut", "Sedih", "Marah", "Jijik", "Takut", "Meremehkan"]
F, B = Font(name="Arial"), Font(name="Arial", bold=True)
HF, HFILL = Font(name="Arial", bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F4E79")


def head(ws, r, names):
    for j, n in enumerate(names, 1):
        c = ws.cell(r, j, n)
        c.font, c.fill = HF, HFILL


wb = Workbook()
ws = wb.active
ws.title = "Distribusi"
ws["A1"] = "Dataset FER+ (mode majority) — jumlah citra per kelas dan split"
ws["A1"].font = Font(name="Arial", bold=True, size=13)
head(ws, 3, ["Kelas (FER+)", "Kelas (ID)", "Train", "Val", "Test", "Total", "% Train", "% Test",
             "Bobot kelas (train)"])
for i, (e, t) in enumerate(zip(EMO, ID), 4):
    ws.cell(i, 1, e)
    ws.cell(i, 2, t)
    for j, sp in enumerate(["train", "val", "test"], 3):
        ws.cell(i, j, s["distribusi"][sp][e])
    ws.cell(i, 6, f"=SUM(C{i}:E{i})")
    ws.cell(i, 7, f"=C{i}/C$12").number_format = "0.0%"
    ws.cell(i, 8, f"=E{i}/E$12").number_format = "0.0%"
    ws.cell(i, 9, f"=C$12/(8*C{i})").number_format = "0.00"
ws.cell(12, 1, "Total").font = B
for j, col in enumerate("CDEF", 3):
    ws.cell(12, j, f"=SUM({col}4:{col}11)").font = B
ws["A14"] = "Rasio ketidakseimbangan train (terbanyak / tersedikit)"
ws["C14"] = "=MAX(C4:C11)/MIN(C4:C11)"
ws["C14"].number_format = "0.0"
ws["A15"] = "Bobot kelas = N_train / (8 × n_kelas), dipakai sebagai class weight pada loss saat training."
ws["A16"] = "Split mengikuti FER+: Training → train, PublicTest → val, PrivateTest → test."
for c, w in zip("ABCDEFGHI", [16, 14, 9, 9, 9, 9, 10, 10, 18]):
    ws.column_dimensions[c].width = w

d = wb.create_sheet("Dibuang")
d["A1"] = "Citra yang dibuang dan alasannya"
d["A1"].font = Font(name="Arial", bold=True, size=13)
head(d, 3, ["Split | alasan", "Jumlah"])
r = 4
for k, v in s["dibuang"].items():
    d.cell(r, 1, k)
    d.cell(r, 2, v)
    r += 1
d.cell(r, 1, "Total dibuang").font = B
d.cell(r, 2, f"=SUM(B4:B{r - 1})").font = B
d.cell(r + 1, 1, "Total dipakai")
d.cell(r + 1, 2, sum(s["dipakai"].values()))
d.cell(r + 2, 1, "Total baris fer2013")
d.cell(r + 2, 2, s["total_baris"])
d.column_dimensions["A"].width = 45
d.column_dimensions["B"].width = 10

v = wb.create_sheet("Verifikasi")
lines = [
    "Sumber citra: fer2013.csv (Kaggle dataset deadskull7/fer2013, CC0), sha256 3b8d9617d1017f34733c8f2474d7784c563ce86c40a86ac12c2d37cc968f871b",
    "Sumber label: fer2013new.csv (Microsoft FERPlus, Barsoum et al., ICMI 2016)",
    "Cek 1: jumlah baris kedua file = 35.887 (lolos).",
    "Cek 2: kolom Usage identik pada seluruh 35.887 baris (lolos).",
    "Cek 3: kesesuaian label lama FER2013 vs label FER+ = 67,9% pada urutan asli, 19,1% jika diacak — membuktikan baris selaras.",
    "Cek 4: jumlah file PNG = jumlah citra dipakai = 31.412 (lolos, setelah nama file diganti ke indeks baris).",
    "Catatan: kolom 'Image name' FER+ adalah nomor urut dan memuat 3 nama ganda (fer0006953, fer0008403, fer0011785); nama file memakai indeks baris (rowXXXXX.png).",
    "Cek visual: 8 sampel acak per kelas dari split test sesuai labelnya (contoh_per_kelas_test.png).",
]
for i, t in enumerate(lines, 1):
    v.cell(i, 1, t)
v.column_dimensions["A"].width = 140

for w in wb.worksheets:
    for row in w.iter_rows():
        for c in row:
            if c.font != HF and not c.font.bold:
                c.font = Font(name="Arial", size=c.font.size)
wb.save(os.path.join(HERE, "laporan_tahap2.xlsx"))
print("ok")
