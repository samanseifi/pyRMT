"""Extract the soft-disc lid-driven-cavity centroid curves from Casquero et al. (2018), Fig. 2(f).

H. Casquero, Y.J. Zhang, C. Bona-Casas, L. Dalcin, H. Gomez, J. Comput. Phys. 374 (2018) 625-653,
doi:10.1016/j.jcp.2018.07.020.
Their Fig. 2(f) is vector graphics (page 639 of the journal = page index 14 of the PDF), so the curves are
read from the drawing paths exactly, not digitized by eye. Axis calibration from the plot frame:
x 0.2..0.8 and y 0.45..1.25. The legend lies above y = 0.9 and is dropped.

Writes data/Casquero2018_fig2f_<curve>.csv (cx, cy, no time stamps):
  dcib1024   their converged DCIB curve, 1024^2 elements, to t = 50 (dotted line: gaps of up to 0.015)
  sugiyama1024, sugiyama256, sugiyama64   Sugiyama et al. (2011) data that Sugiyama supplied to them (markers)
Usage: python scripts/paper/extract_casquero2018_fig2f.py <casquero2018.pdf>
"""
import os, sys
import numpy as np
import fitz

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
X = lambda px: 0.2 + (px - 308.8) * 0.6 / (474.4 - 308.8)
Y = lambda py: 0.45 + (504.5 - py) * 0.8 / (504.5 - 393.6)
LINES = {(0.0, 0.5, 0.5): "dcib1024"}
MARKS = {(0.0, 0.0, 0.5): "sugiyama1024", (0.86, 0.08, 0.24): "sugiyama256", (0.55, 0.27, 0.07): "sugiyama64"}

if __name__ == "__main__" and len(sys.argv) == 2:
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


def extract_fig2d(pdf):
    """Fig. 2(d) of the same paper: elastic energy E_psi(t), 0 <= t <= 50, of the 256^2 and 512^2 runs
    (indistinguishable at the plot scale). Frame: x 313.0 -> t = 0, 474.4 -> 50; y 338.2 -> 0,
    227.3 -> 0.01. Writes data/Casquero2018_fig2d_energy{256,512}.csv (t, E)."""
    page = fitz.open(pdf)[14]
    T = lambda px: (px - 313.0) * 50.0 / (474.4 - 313.0)
    E = lambda py: (338.2 - py) * 0.01 / (338.2 - 227.3)
    cols = {(0.5, 0.0, 0.5): "256", (0.0, 0.5, 0.5): "512"}
    out = {k: [] for k in cols.values()}
    for dr in page.get_drawings():
        r = dr["rect"]; col = tuple(round(c, 2) for c in (dr.get("color") or ()))
        if dr["type"] != "s" or col not in cols or not (r.x0 > 300 and r.y0 > 200 and r.y1 < 345):
            continue
        for it in dr["items"]:
            pts = (it[1], it[2]) if it[0] == "l" else (it[1], it[4]) if it[0] == "c" else ()
            out[cols[col]] += [(T(q.x), E(q.y)) for q in pts]
    for k, v in out.items():
        a = np.array(v); a = a[~((a[:, 0] > 8.0) & (a[:, 1] > 0.005))]       # drop the legend samples
        a = a[np.argsort(a[:, 0], kind="stable")]
        fn = os.path.join(ROOT, "data", f"Casquero2018_fig2d_energy{k}.csv")
        np.savetxt(fn, a, delimiter=",", header="t,E", comments="", fmt="%.6f"); print(fn, len(a), "E max %.5f at t=%.2f" % (a[:, 1].max(), a[a[:, 1].argmax(), 0]))


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "fig2d":
    extract_fig2d(sys.argv[1])


def extract_fig5a(pdf):
    """Fig. 5(a): inclination angle of the hollow disc in shear vs time, 1024x512 and 512x256 curves.
    Frame: x 83.9 -> t = 0, 253.7 -> 0.5; y 171.5 -> 0 deg, 60.6 -> 50 deg.
    Writes data/Casquero2018_fig5a_angle{512,1024}.csv (t, angle)."""
    page = fitz.open(pdf)[20]
    T = lambda px: (px - 83.9) * 0.5 / (253.7 - 83.9)
    A = lambda py: (171.5 - py) * 50.0 / (171.5 - 60.6)
    cols = {(0.5, 0.0, 0.5): "512", (0.0, 0.5, 0.5): "1024"}
    out = {k: [] for k in cols.values()}
    for dr in page.get_drawings():
        r = dr["rect"]; col = tuple(round(c, 2) for c in (dr.get("color") or ()))
        if dr["type"] != "s" or col not in cols or not (r.x0 > 80 and r.x1 < 260 and r.y0 > 55 and r.y1 < 175):
            continue
        for it in dr["items"]:
            pts = (it[1], it[2]) if it[0] == "l" else (it[1], it[4]) if it[0] == "c" else ()
            out[cols[col]] += [(T(q.x), A(q.y)) for q in pts]
    for k, v in out.items():
        a = np.array(v); a = a[~((a[:, 0] > 0.1) & (a[:, 1] > 20.0))]     # drop the legend samples
        a = a[np.argsort(a[:, 0], kind="stable")]
        fn = os.path.join(ROOT, "data", f"Casquero2018_fig5a_angle{k}.csv")
        np.savetxt(fn, a, delimiter=",", header="t,angle_deg", comments="", fmt="%.6f")
        late = a[a[:, 0] > 0.2, 1]
        print(fn, len(a), "min %.2f at t=%.3f, steady %.2f" % (a[:, 1].min(), a[a[:, 1].argmin(), 0], late.mean()))


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "fig5a":
    extract_fig5a(sys.argv[1])
