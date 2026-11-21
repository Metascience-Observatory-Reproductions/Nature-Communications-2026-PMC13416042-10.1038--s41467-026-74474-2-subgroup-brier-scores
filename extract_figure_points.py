"""Read the plotted markers of Figure 7 (page 9 of the article PDF) and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.1038--s41467-026-74474-2.pdf (open access, not redistributed with this repository).
Writes the two CSV files that the other scripts read:

  axes.csv     the x-axis tick marks used for each calibration (PDF x coordinate and tick label)
  <name>.csv   one row per plotted marker: panel, measure, subgroup row, drawing order, PDF x and y
               coordinates (pt), the value read off the x axis, and the number printed beside it

How it works: Figure 7 has two panel rows (a: DFS, y < 300 pt; b: OS, y > 300 pt). In each, the
"Brier Score" panel draws one triangle per row (a filled path of three line segments, about 5.2 pt
wide) and the "C-index" panel one circle per row (four Bezier curves). A marker's position is the
centre of its bounding box. The x axis of each panel is calibrated from its tick marks (a short
vertical line with a numeric label below it): value = a + b * x_pt, fitted by least squares
(the largest tick residual is printed). Rows are numbered from the bottom, in the order in which the
PDF draws them (I-II stage first, the overall model last).

Run:  python extract_figure_points.py
"""

import csv
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1038--s41467-026-74474-2.pdf"
OUT = HERE / "Nature-Communications-2026-PMC13416042-10.1038--s41467-026-74474-2-subgroup-brier-scores.csv"
AXES = HERE / "axes.csv"
PAGE = 9
# subgroup rows from the bottom of each panel to the top (the order the PDF draws them)
ROWS = ["I-II stage", "III stage", "IV stage", "LUAD", "LUSC", "Male", "Female", "Smoker",
        "Non-smoker", "Age < 60", "Age >= 60", "Overall model"]
PANELS = {"a": ("DFS", 0, 300), "b": ("OS", 300, 800)}      # panel row -> (endpoint, y range in pt)
MEASURES = {"Brier score": (265, 365), "C-index": (110, 215)}   # x range (pt) of the panel column


def markers(page):
    """Triangles (Brier) and circles (C-index) in drawing order, with the tick marks."""
    tri, circ, ticks = [], [], []
    order = 0
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group"):
            continue
        order += 1
        r, ops = d["rect"], [it[0] for it in d["items"]]
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if d.get("type") == "fs" and ops == ["l"] * 3 and 5.0 < r.width < 5.4:
            tri.append((order, cx, cy))
        elif d.get("type") == "fs" and ops == ["c"] * 8 and 5.0 < r.width < 5.4:
            circ.append((order, cx, cy))
        elif d.get("type") == "fs" and ops == ["l"] and r.width == 0 and 1 < r.height < 3:
            ticks.append((r.x0, r.y0))
    return tri, circ, ticks


def calibrate(words, ticks, y_axis, x_lo, x_hi):
    """Tick marks at height y_axis between x_lo and x_hi, paired in order with the numbers printed
    just below the axis (in the OS C-index panel the labels sit up to 4 pt off their tick marks,
    so they are paired by order, not by position)."""
    xs = sorted(x for x, y in ticks if abs(y - y_axis) < 3 and x_lo < x < x_hi)
    labs = sorted((w for w in words if re.fullmatch(r"\d\.\d+", w[4]) and 0 < w[1] - y_axis < 12
                   and x_lo - 10 < (w[0] + w[2]) / 2 < x_hi + 10), key=lambda w: w[0])
    assert len(xs) == len(labs), (len(xs), len(labs))
    return [(x, float(w[4])) for x, w in zip(xs, labs)]


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    words = page.get_text("words")
    tri, circ, ticks = markers(page)
    out, axes = [], []
    for panel, (endpoint, y0, y1) in PANELS.items():
        for measure, (x_lo, x_hi) in MEASURES.items():
            # the tick row of this panel (the topmost tick marks in the panel column)
            axis_y = min(t[1] for t in ticks if y0 < t[1] < y1 and x_lo < t[0] < x_hi)
            pts = calibrate(words, ticks, axis_y, x_lo, x_hi)
            xs = np.array([p[0] for p in pts])
            vs = np.array([p[1] for p in pts])
            b, a = np.polyfit(xs, vs, 1)
            print(f"panel {panel} ({endpoint}) {measure}: {len(pts)} ticks, value = {a:.6f} + {b:.8f} * x, "
                  f"largest tick residual {np.abs(a + b * xs - vs).max():.2e}")
            for x, v in pts:
                axes.append({"panel": panel, "measure": measure, "tick_x_pt": f"{x:.3f}", "tick_label": f"{v:g}"})
            src = tri if measure == "Brier score" else circ
            mk = [m for m in src if y0 < m[2] < y1 and x_lo < m[1] < x_hi]
            mk.sort(key=lambda m: m[0])
            assert len(mk) == len(ROWS), (panel, measure, len(mk))
            for i, (order, x, y) in enumerate(mk):
                # printed number: the word to the right of the marker on the same line
                near = [w for w in words if abs((w[1] + w[3]) / 2 - y) < 3 and 0 < w[0] - x < 40
                        and re.match(r"\d\.\d{3}", w[4])]
                printed = re.match(r"\d\.\d{3}", near[0][4]).group(0) if near else ""
                out.append({"figure": "Figure 7", "page": PAGE, "panel": panel, "endpoint": endpoint,
                            "measure": measure, "row": ROWS[i], "draw_index": i, "draw_order": order,
                            "x_pt": f"{x:.4f}", "y_pt": f"{y:.4f}", "value": f"{a + b * x:.7f}",
                            "printed": printed})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(axes[0]))
        w.writeheader()
        w.writerows(axes)
    print(f"wrote {OUT.name}: {len(out)} markers; wrote {AXES.name}")


if __name__ == "__main__":
    main()
