"""Extract the soft-disc lid-driven-cavity centroid curves from Casquero et al. (2018), Fig. 2(f).

H. Casquero, Y.J. Zhang, C. Bona-Casas, L. Dalcin, H. Gomez, J. Comput. Phys. 374 (2018) 625-653,
doi:10.1016/j.jcp.2018.07.020.
Their Fig. 2(f) is vector graphics (page 639 of the journal = page index 14 of the PDF), so the curves are
read from the drawing paths exactly, not digitized by eye. Axis calibration from the plot frame:
x 0.2..0.8 and y 0.45..1.25. The legend lies above y = 0.9 and is dropped.

Writes data/Casquero2018_fig2f_<curve>.csv (cx, cy, no time stamps):
  dcib1024   their converged DCIB curve, 1024^2 elements, to t = 50 (dotted line: gaps of up to 0.015)
  sugiyama1024, sugiyama256, sugiyama64   Sugiyama et al. (2011) data that Sugiyama supplied to them (markers)
Usage: python benchmarks/extract_casquero2018_fig2f.py <casquero2018.pdf>
"""
import os, sys
import numpy as np
import fitz

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X = lambda px: 0.2 + (px - 308.8) * 0.6 / (474.4 - 308.8)
Y = lambda py: 0.45 + (504.5 - py) * 0.8 / (504.5 - 393.6)
LINES = {(0.0, 0.5, 0.5): "dcib1024"}
MARKS = {(0.0, 0.0, 0.5): "sugiyama1024", (0.86, 0.08, 0.24): "sugiyama256", (0.55, 0.27, 0.07): "sugiyama64"}

if __name__ == "__main__":
    page = fitz.open(sys.argv[1])[14]
    out = {k: [] for k in list(LINES.values()) + list(MARKS.values())}
    for dr in page.get_drawings():
        r = dr["rect"]
        if not (r.x0 > 300 and r.y0 > 385 and r.x1 < 480 and r.y1 < 510):
            continue
        col = tuple(round(c, 2) for c in (dr.get("color") or ())); fil = tuple(round(c, 2) for c in (dr.get("fill") or ()))
        if dr["type"] == "s" and col in LINES:
            for it in dr["items"]:
                pts = (it[1], it[2]) if it[0] == "l" else (it[1], it[4]) if it[0] == "c" else ()
                out[LINES[col]] += [(X(q.x), Y(q.y)) for q in pts]
        elif dr["type"] == "f" and fil in MARKS:
            out[MARKS[fil]].append((X((r.x0 + r.x1) / 2), Y((r.y0 + r.y1) / 2)))
    for k, v in out.items():
        a = np.array(v); a = a[a[:, 1] < 0.9]
        fn = os.path.join(ROOT, "data", f"Casquero2018_fig2f_{k}.csv")
        np.savetxt(fn, a, delimiter=",", header="cx,cy", comments="", fmt="%.6f"); print(fn, len(a))
