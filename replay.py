"""Regenerate the OS (overall survival) values of Figure 7 from NumPy's seeded generator and compare.

The program is the one in README.md ("Finding"). It draws 11 uniform numbers after
np.random.seed(42), one per subgroup (I-II stage first), and builds

    Brier score          = 0.18 + 0.07 * u
    C-index upper bound  = 0.70 + 0.20 * u
    C-index              = upper bound - a round constant per subgroup (0.02 or 0.05 ...)
    C-index lower bound  = upper bound - a round constant per subgroup (0.03 or 0.10 ...)

and compares them with (1) the cells of the article's Source Data workbook (transcribed in
source_data_figure7.csv, six decimals; a cell is reproduced if it equals the generated value at
that precision) and (2) the markers of Figure 7b as read from the article PDF
(<name>.csv: the Brier-score triangles and the C-index circles of the OS panel row; a marker is
reproduced if its position, converted to axis units, is within TOL_PDF of the generated value).

Writes compare.csv (published, generated = the generator's exact output, diff = published - generated)
and exits non-zero unless every compared value is reproduced. NumPy and the standard library only.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "Nature-Communications-2026-PMC13416042-10.1038--s41467-026-74474-2-subgroup-brier-scores.csv"
SOURCE = HERE / "source_data_figure7.csv"
TOL_SOURCE = 5e-7      # half the last printed digit (six decimals) of the Source Data cells
TOL_PDF = 1e-5         # axis units; the PDF stores positions to 0.001 pt (about 2e-6 on these axes)

ROWS = ["I-II stage", "III stage", "IV stage", "LUAD", "LUSC", "Male", "Female", "Smoker",
        "Non-smoker", "Age < 60", "Age >= 60"]

# --- the generating program -------------------------------------------------------------
np.random.seed(42)
u = np.random.random_sample(11)          # same as np.random.uniform(0, 1, 11); stream positions 0-10
brier = 0.18 + 0.07 * u                  # = np.random.uniform(0.18, 0.25, 11)
c_upper = 0.70 + 0.20 * u                # = np.random.uniform(0.70, 0.90, 11)
c_index = c_upper - np.array([0.02, 0.05, 0.05, 0.05, 0.02, 0.03, 0.02, 0.05, 0.05, 0.05, 0.02])
c_lower = c_upper - np.array([0.03, 0.10, 0.10, 0.10, 0.05, 0.08, 0.04, 0.10, 0.10, 0.10, 0.04])
# ------------------------------------------------------------------------------------------

GEN = {("Brier score", "Brier_Score"): brier, ("C-index", "C_index"): c_index,
       ("C-index lower", "CI_lower"): c_lower, ("C-index upper", "CI_upper"): c_upper}


def main():
    out, bad, n = [], 0, 0
    # (1) Source Data cells
    cells = {(r["sheet"], r["row_label"].replace("≥60", ">= 60"), r["column"]): r
             for r in csv.DictReader(open(SOURCE, encoding="utf-8"))}
    for (quantity, column), gen in GEN.items():
        sheet = "Figure7_OS_BrierScore" if column == "Brier_Score" else "Figure7_OS_Cindex"
        for i, row in enumerate(ROWS):
            r = cells[(sheet, row, column)]
            pub, g = float(r["value"]), float(gen[i])
            d = pub - g
            ok = abs(d) <= TOL_SOURCE
            n += 1
            bad += not ok
            out.append({"source": "Source Data " + sheet, "cell": r["cell"], "subgroup": row, "quantity": quantity,
                        "stream_position": i, "published": repr(pub), "generated": repr(g),
                        "diff": "0" if d == 0 else f"{d:.2e}"})
    # (2) Figure 7b markers read from the PDF
    pts = {(r["measure"], r["row"]): r for r in csv.DictReader(open(POINTS, encoding="utf-8")) if r["panel"] == "b"}
    for quantity, measure, gen in (("Brier score", "Brier score", brier), ("C-index", "C-index", c_index)):
        for i, row in enumerate(ROWS):
            r = pts[(measure, row)]
            pub, g = float(r["value"]), float(gen[i])
            d = pub - g
            ok = abs(d) <= TOL_PDF
            n += 1
            bad += not ok
            out.append({"source": "Figure 7b marker (PDF)", "cell": f"x = {r['x_pt']} pt", "subgroup": row,
                        "quantity": quantity, "stream_position": i, "published": repr(pub), "generated": repr(g),
                        "diff": "0" if d == 0 else f"{d:.2e}"})
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(out[0]))
        w.writeheader()
        w.writerows(out)
    for name, rs, tol in (("Source Data cells (six decimals)", out[:44], TOL_SOURCE),
                          ("Figure 7b markers", out[44:], TOL_PDF)):
        k = sum(abs(float(r["diff"])) <= tol for r in rs)
        print(f"{name}: {k} of {len(rs)} reproduced; "
              f"largest |published - generated| = {max(abs(float(r['diff'])) for r in rs):.2e} (tolerance {tol:g})")
    print(f"\n{n - bad} of {n} values reproduced (44 Source Data cells and 22 Figure 7b markers, "
          f"np.random.seed(42), 11 uniform draws).")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
