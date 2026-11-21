"""Transcribe the six Figure 7 sheets of the article's Source Data file into source_data_figure7.csv.

Needs openpyxl and the open-access Source Data workbook saved as
sources/supp/41467_2026_74474_MOESM4_ESM.xlsx (supplementary file MOESM4 of the article, from the
PMC Open Access bucket; not redistributed with this repository).

Output (long form, every cell of the six sheets): sheet, cell, row label (the sheet's first column),
column name (the sheet's header), value as stored in the workbook.

Run:  python extract_source_data.py
"""
import csv
import sys
from pathlib import Path

import openpyxl

HERE = Path(__file__).resolve().parent
XLSX = HERE / "sources" / "supp" / "41467_2026_74474_MOESM4_ESM.xlsx"
OUT = HERE / "source_data_figure7.csv"
SHEETS = ["Figure7_DFS_BrierScore", "Figure7_DFS_Cindex", "Figure7_DFS_HazardRatio",
          "Figure7_OS_BrierScore", "Figure7_OS_Cindex", "Figure7_OS_HazardRatio"]


def main():
    if not XLSX.exists():
        sys.exit(f"missing {XLSX}: save the open-access Source Data workbook there first")
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    rows = []
    for name in SHEETS:
        ws = wb[name]
        header = [c.value for c in ws[1]]
        for r in ws.iter_rows(min_row=2):
            label = r[0].value
            for c, col in zip(r[1:], header[1:]):
                rows.append({"sheet": name, "cell": c.coordinate, "row_label": label, "column": col,
                             "value": repr(c.value)})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sheet", "cell", "row_label", "column", "value"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT.name}: {len(rows)} cells of {len(SHEETS)} sheets")


if __name__ == "__main__":
    main()
