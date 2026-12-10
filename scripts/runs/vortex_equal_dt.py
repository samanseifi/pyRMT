"""Spatial convergence of the disc in the Taylor-Green vortex with the temporal error taken out:
every grid is run at the default step of N = 512, and the orders are measured from successive-grid
differences. The N = 512 run is the cached dt ~ h run (same step).
Usage: python scripts/runs/vortex_equal_dt.py"""
import os, sys, time, shutil
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
import iim_vortex_disc as V

NS = [32, 64, 128, 256, 512]


def load():
    F = {}
    for N in NS:
        if N == 512:
            F[N] = V.cached("sharp", N, model="gform")            # dt ~ h at N = 512 is the common step
        else:
            t0 = time.time(); F[N] = V.cached("sharp", N, model="gform", dt_power="eq512")
            print(f"N={N} KE {float(F[N]['KE']):.8f} {time.time() - t0:.0f}s", flush=True)
    return F


if __name__ == "__main__":
    F = load(); D = [V.differences(F[a], F[2 * a], a) for a in NS[:-1]]
    for q in ("vel_L2", "vel_bulk", "vel_max", "p_off", "p_bulk", "KE", "W", "centroid"):
        d = [x[q] for x in D]
        print(f"  {q:9s} " + " ".join(f"{x:.2e}" for x in d) + "  orders "
              + " ".join(f"{np.log2(d[i] / d[i + 1]):.2f}" for i in range(len(d) - 1)))
