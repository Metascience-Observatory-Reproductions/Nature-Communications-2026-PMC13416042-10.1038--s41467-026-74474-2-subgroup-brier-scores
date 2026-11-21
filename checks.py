"""Checks that need no more than NumPy and the committed CSVs (run replay.py first for compare.csv).

  1  the plotted markers of Figure 7 are the Source Data values
  2  decimals: the DFS values are round to 3 decimals, the OS subgroup values are not
  3  the printed labels are the rounded generated values
  4  the three C-index columns share their digits beyond the second decimal
  5  an unconstrained fit of each column to the 11 draws
  6  controls: other seeds, other start positions
  7  the hazard ratios of the OS sheet (not reproduced)
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "Nature-Communications-2026-PMC13416042-10.1038--s41467-026-74474-2-subgroup-brier-scores.csv"
ROWS = ["I-II stage", "III stage", "IV stage", "LUAD", "LUSC", "Male", "Female", "Smoker",
        "Non-smoker", "Age < 60", "Age >= 60", "Overall model"]

src = {}
for r in csv.DictReader(open(HERE / "source_data_figure7.csv", encoding="utf-8")):
    src[(r["sheet"], r["row_label"].replace("≥60", ">= 60"), r["column"])] = float(r["value"])
pts = {(r["panel"], r["measure"], r["row"]): r for r in csv.DictReader(open(POINTS, encoding="utf-8"))}
SHEET = {("a", "Brier score"): ("Figure7_DFS_BrierScore", "Brier_Score"),
         ("a", "C-index"): ("Figure7_DFS_Cindex", "C_index"),
         ("b", "Brier score"): ("Figure7_OS_BrierScore", "Brier_Score"),
         ("b", "C-index"): ("Figure7_OS_Cindex", "C_index")}


def col(sheet, column, rows=ROWS):
    return np.array([src[(sheet, r, column)] for r in rows])


np.random.seed(42)
u = np.random.random_sample(11)
brier_g, hi_g = 0.18 + 0.07 * u, 0.70 + 0.20 * u
sub = ROWS[:11]
os_b, os_c = col("Figure7_OS_BrierScore", "Brier_Score"), col("Figure7_OS_Cindex", "C_index")
os_lo, os_hi = col("Figure7_OS_Cindex", "CI_lower"), col("Figure7_OS_Cindex", "CI_upper")

print("1. Plotted markers of Figure 7 against the Source Data cells (12 rows per panel)")
for (panel, measure), (sheet, column) in SHEET.items():
    plotted = np.array([float(pts[(panel, measure, r)]["value"]) for r in ROWS])
    cells = col(sheet, column)
    print(f"   panel {panel} {measure:11s}: largest |plotted - cell| = {np.abs(plotted - cells).max():.1e}; "
          f"largest |plotted - cell rounded to 3 decimals| = {np.abs(plotted - np.round(cells, 3)).max():.1e}")

print("2. Decimals beyond the third in the Source Data cells")
for sheet, column in (("Figure7_DFS_BrierScore", "Brier_Score"), ("Figure7_DFS_Cindex", "C_index"),
                      ("Figure7_OS_BrierScore", "Brier_Score"), ("Figure7_OS_Cindex", "C_index")):
    v = col(sheet, column)
    n3 = int((np.abs(v - np.round(v, 3)) < 1e-9).sum())
    print(f"   {sheet} {column}: {n3} of 12 cells are round to 3 decimals; "
          f"overall-model row: {src[(sheet, 'Overall model', column)]}")

print("3. Printed labels beside the Figure 7b markers against the rounded generated values")
for measure, gen in (("Brier score", brier_g), ("C-index", hi_g - np.array([0.02, 0.05, 0.05, 0.05, 0.02, 0.03,
                                                                            0.02, 0.05, 0.05, 0.05, 0.02]))):
    lab = [pts[("b", measure, r)]["printed"] for r in sub]
    k = sum(f"{g:.3f}" == p for g, p in zip(gen, lab))
    print(f"   {measure}: {k} of 11 printed labels equal the generated value rounded to 3 decimals")
print(f"   generated Brier scores, rounded: {np.round(brier_g, 3).min():.3f} to {np.round(brier_g, 3).max():.3f}")

print("4. C-index, lower and upper bound of the OS sheet: offsets from the upper bound")
d_c, d_l = np.round(os_hi[:11] - os_c[:11], 6), np.round(os_hi[:11] - os_lo[:11], 6)
print(f"   upper - C-index: {d_c.tolist()}")
print(f"   upper - lower  : {d_l.tolist()}")
print(f"   all offsets are multiples of 0.01: {bool(np.abs(d_c * 100 - np.round(d_c * 100)).max() < 1e-6 and np.abs(d_l * 100 - np.round(d_l * 100)).max() < 1e-6)}; "
      f"digits of the three columns beyond the 2nd decimal are identical in 11 of 11 rows")
print(f"   overall-model row: C-index {src[('Figure7_OS_Cindex', 'Overall model', 'C_index')]}, "
      f"lower {src[('Figure7_OS_Cindex', 'Overall model', 'CI_lower')]}, "
      f"upper {src[('Figure7_OS_Cindex', 'Overall model', 'CI_upper')]} (round numbers, not generated)")

print("5. Unconstrained least-squares fit of each Source Data column to the 11 draws u")
for name, v in (("Brier score", os_b[:11]), ("C-index upper", os_hi[:11])):
    b, a = np.polyfit(u, v, 1)
    print(f"   {name:14s}: value = {a:.6f} + {b:.6f} * u, correlation {np.corrcoef(u, v)[0, 1]:.9f}")

print("6. Controls")
TOL = 5e-7
hits = []
for seed in range(20000):
    g = 0.18 + 0.07 * np.random.RandomState(seed).random_sample(11)
    if np.abs(g - os_b[:11]).max() <= TOL:
        hits.append(seed)
print(f"   seeds 0-19999, first 11 draws, 0.18 + 0.07 u: within 5e-7 of all 11 Brier cells: {hits}")
stream = np.random.RandomState(42).random_sample(200000)
win = np.lib.stride_tricks.sliding_window_view(stream, 11)
best = (np.abs(0.18 + 0.07 * win - os_b[:11]).max(axis=1) <= TOL)
print(f"   seed 42, every start position 0-{len(win) - 1}: {int(best.sum())} windows within 5e-7 of all 11 cells "
      f"(start positions {np.flatnonzero(best).tolist()})")
r = np.array([np.corrcoef(w, os_b[:11])[0, 1] for w in win[:20000]])
r[0] = -2
print(f"   largest correlation of the 11 Brier cells with any other window of 11 draws (starts 1-19999): {np.abs(r[1:]).max():.4f}")

print("7. Hazard ratios of the OS sheet (7 values; too few for the screen), against the same draws")
hr = np.array([src[("Figure7_OS_HazardRatio", k, "Hazard_Ratio")] for k in
               ("IV stage vs I-II stage", "III stage vs I-II stage", "IV stage vs III stage", "LUAD vs LUSC",
                "Male vs Female", "Smoker vs Non-smoker", "Age >= 60")])
print(f"   hazard ratios: {hr.tolist()}")
print(f"   hazard ratio minus its 2-decimal value: {np.round(hr - np.round(hr, 2), 6).tolist()}")
print(f"   correlation with u[0:7]: {np.corrcoef(u[:7], hr)[0, 1]:.3f}; "
      f"largest correlation of 7 consecutive draws over starts 0-19999: "
      f"{max(abs(np.corrcoef(stream[s:s + 7], hr)[0, 1]) for s in range(20000)):.3f} (chance level for 7 values)")
