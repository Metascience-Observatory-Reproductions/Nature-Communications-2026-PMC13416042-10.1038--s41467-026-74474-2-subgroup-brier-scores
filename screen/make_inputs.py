"""Build screen/os_columns.csv (the OS columns of Fig. 7 for `rngdetect screen`) from source_data_figure7.csv.

Columns: Brier score, C-index, C-index minus its 3-decimal value, lower and upper bound; 11 subgroup rows
(the overall-model row is left out).
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
cells = {}
for r in csv.DictReader(open(HERE.parent / "source_data_figure7.csv", encoding="utf-8")):
    cells[(r["sheet"], r["cell"])] = float(r["value"])
with open(HERE / "os_columns.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["os_brier", "os_cindex", "os_cindex_minus_3dp", "os_cindex_lower", "os_cindex_upper"])
    for k in range(2, 13):          # rows 2-12 of the sheets: the 11 subgroups
        c = cells[("Figure7_OS_Cindex", f"B{k}")]
        w.writerow([cells[("Figure7_OS_BrierScore", f"B{k}")], c, round(c - round(c, 3), 6),
                    cells[("Figure7_OS_Cindex", f"C{k}")], cells[("Figure7_OS_Cindex", f"D{k}")]])

# DFS columns (screen/dfs_columns.csv): the same layout for the DFS sheets, overall-model row kept
with open(HERE / "dfs_columns.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dfs_brier", "dfs_cindex", "dfs_lower", "dfs_upper"])
    for k in range(2, 14):
        c = [cells.get((s, f"{col}{k}")) for s, col in (("Figure7_DFS_BrierScore", "B"), ("Figure7_DFS_Cindex", "B"),
                                                         ("Figure7_DFS_Cindex", "C"), ("Figure7_DFS_Cindex", "D"))]
        w.writerow(c)
