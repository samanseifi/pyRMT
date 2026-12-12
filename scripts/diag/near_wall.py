"""Reproduction of the near-wall failure: a soft disc a given number of cells from the bottom wall of
the sheared channel (iim_ring_shear machinery with RI = 0). Unit-height channel 2 x 1, walls at +-1,
mu = 0.1, G = 1. Reports, per initial gap, whether the run survives to t_end and the minimum gap.
Usage: python scripts/diag/near_wall.py <Ny> <gap cells ...>
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "benchmarks")); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import iim_ring_shear as R


def trial(Ny, gap, t_end=0.6):
    h = 1.0 / Ny
    R.LX, R.LY, R.RI, R.RO, R.XC, R.YC = 2.0, 1.0, 0.0, 0.25, 1.0, 0.25 + gap * h
    R.U, R.MU, R.G, R.RHO = 1.0, 0.1, 1.0, 1.0
    gaps = []; orig = R.inclination
    def spy(w, Xc, Yc):
        s = w > 0.5
        if s.any():
            gaps.append((Yc[s].min() - 0.5 * h) / h)
            return orig(w, Xc, Yc)
        gaps.append(np.nan); return np.nan
    R.inclination = spy
    try:
        hst = R.run(Ny, t_end)
    finally:
        R.inclination = orig
    ok = np.isfinite(hst[-1, 1]) and hst[-1, 3] > 0.5 * hst[0, 3]
    g = np.array(gaps)
    return ok, np.nanmin(g), hst[-1, 0] if ok else hst[np.argmax(~np.isfinite(hst[:, 1])), 0]


if __name__ == "__main__":
    Ny = int(sys.argv[1])
    for gap in map(float, sys.argv[2:]):
        ok, gmin, tf = trial(Ny, gap)
        print(f"Ny={Ny} initial gap {gap:.1f} cells: {'survives' if ok else 'FAILS at t=%.3f' % tf}; min gap {gmin:.2f} cells", flush=True)
