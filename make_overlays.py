"""Overlay the generated values on Figure 7 of the article PDF.

Left: the figure as published. Right: the same figure with
  - a red ring around every plotted marker that replay.py reproduces (OS panel row: the Brier-score
    triangles and the C-index circles of the 11 subgroups),
  - a black + at the generated value, at the marker's own height and the x position of the
    generated value,
  - a grey ring around every other marker read from the figure (the whole DFS panel row and the
    "Overall model" markers),
  - a label on each reproduced group with its stream positions and constants.
Writes overlays/figure_7_overlay.png and a close-up, overlays/figure_7_zoom_os_brier.png.
Needs PyMuPDF, NumPy and matplotlib; run replay.py (writes compare.csv) and extract_figure_points.py first.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.1038--s41467-026-74474-2.pdf"
POINTS = HERE / "Nature-Communications-2026-PMC13416042-10.1038--s41467-026-74474-2-subgroup-brier-scores.csv"
OUT = HERE / "overlays"
ZOOM = 6          # render scale (pixels per pt)
TOL_PDF = 1e-5    # axis units; the same tolerance as replay.py
PAGE = 9
LABELS = {"Brier score": "draws 0-10\n0.18 + 0.07 u", "C-index": "draws 0-10\n0.70 + 0.20 u - offset"}


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    gen = {}
    for r in csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")):
        if r["source"].startswith("Figure 7b"):
            gen[(r["quantity"], r["subgroup"])] = (float(r["generated"]), float(r["diff"]))
    pts = []
    for r in csv.DictReader(open(POINTS, encoding="utf-8")):
        pts.append({"panel": r["panel"], "measure": r["measure"], "row": r["row"], "x": float(r["x_pt"]),
                    "y": float(r["y_pt"]), "value": float(r["value"])})
    # x position (pt) of a value: linear within a panel and measure
    for panel in "ab":
        for measure in ("Brier score", "C-index"):
            grp = [p for p in pts if p["panel"] == panel and p["measure"] == measure]
            slope, icpt = np.polyfit([p["value"] for p in grp], [p["x"] for p in grp], 1)
            for p in grp:
                g = gen.get((measure, p["row"])) if panel == "b" else None
                p["ok"] = g is not None and abs(g[1]) <= TOL_PDF
                p["x_gen"] = slope * g[0] + icpt if g else None
    ok = [p for p in pts if p["ok"]]
    other = [p for p in pts if not p["ok"]]
    maxdiff = max(abs(gen[(p["measure"], p["row"])][1]) for p in ok)

    doc = fitz.open(PDF)
    page = doc[PAGE - 1]
    clip = fitz.Rect(40, 45, 560, 532)
    img = render(page, clip)
    ext = [clip.x0, clip.x1, clip.y1, clip.y0]
    xy = lambda rows, k="x": ([p[k] for p in rows], [p["y"] for p in rows])
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec="#d62728", label="published marker, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published marker, not reproduced"),
    ]

    def draw(ax, rows_ok, rows_other, s_ring, s_plus, label_fs):
        ax.scatter(*xy(rows_other), s=s_ring, facecolors="none", edgecolors="0.55", linewidths=0.7)
        ax.scatter(*xy(rows_ok), s=s_ring, facecolors="none", edgecolors="#d62728", linewidths=0.9)
        ax.scatter(*xy([dict(p, x=p["x_gen"]) for p in rows_ok]), s=s_plus, marker="+", color="black", linewidths=0.8)
        for measure, text in LABELS.items():
            grp = [p for p in rows_ok if p["measure"] == measure]
            ax.annotate(text, (np.mean([p["x"] for p in grp]), clip.y1 + 3), ha="center", annotation_clip=False,
                        va="top", fontsize=label_fs, color="#d62728",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#d62728", lw=0.4, alpha=0.9))

    # whole figure
    w_in = 8.0
    h_in = w_in * clip.height / clip.width + 1.0
    fig, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=110)
    for ax in axes:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axes[0].set_title("Figure 7 as published", fontsize=11)
    axes[1].set_title(f"Figure 7: {len(ok)} of {len(pts)} markers reproduced by np.random.seed(42); uniform draws",
                      fontsize=11)
    draw(axes[1], ok, other, 26, 12, 6)
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.text(0.5, 0.06, f"largest |published - generated| in this figure: {maxdiff:.1e} axis units",
             ha="center", fontsize=7.5, color="0.3")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.15, wspace=0.03)
    fig.savefig(OUT / "figure_7_overlay.png")
    plt.close(fig)

    # close-up of the OS Brier-score column
    col = [p for p in ok if p["measure"] == "Brier score"]
    zc = fitz.Rect(222, 325, 375, 530)
    zimg = render(page, zc)
    fz, axz = plt.subplots(1, 2, figsize=(9, 9 * zc.height / zc.width / 2 + 0.9), dpi=130)
    for a in axz:
        a.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
        a.set_xlim(zc.x0, zc.x1)
        a.set_ylim(zc.y1, zc.y0)
        a.axis("off")
    axz[0].set_title("Figure 7b, Brier score: as published", fontsize=8)
    axz[1].set_title("red ring = published triangle, black + = 0.18 + 0.07 u (draws 0-10)", fontsize=8)
    axz[1].scatter(*xy(col), s=150, facecolors="none", edgecolors="#d62728", linewidths=0.9)
    axz[1].scatter(*xy([dict(p, x=p["x_gen"]) for p in col]), s=60, marker="+", color="black", linewidths=0.8)
    fz.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01, wspace=0.03)
    fz.savefig(OUT / "figure_7_zoom_os_brier.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")), f"{len(ok)} of {len(pts)} markers reproduced")


if __name__ == "__main__":
    main()
