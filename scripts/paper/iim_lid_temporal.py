"""Temporal self-convergence of the sharp scheme on the lid-driven soft disc (N=96, t<=1.5):
runs of iim_lid_disc.py at 8, 4, 2, 1 and 1/2 times the explicit step; the maximum time-matched
centroid difference between successive steps, and its order. Writes <png>.
Usage: python scripts/paper/iim_lid_temporal.py <png>
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
HERE = os.path.join(ROOT, "benchmarks"); sys.path[:0] = [ROOT, HERE]
from iim_lid_disc import cached

if __name__ == "__main__":
    fs = [8.0, 4.0, 2.0, 1.0, 0.5]; R = {f: cached("sharp", 96, f, 1.5) for f in fs}
    d = []
    for a, b in zip(fs[:-1], fs[1:]):
        A, B = R[a], R[b]
        d.append(np.hypot(A[:, 1] - np.interp(A[:, 0], B[:, 0], B[:, 1]), A[:, 2] - np.interp(A[:, 0], B[:, 0], B[:, 2])).max())
    d = np.array(d); print("successive max differences", d, "orders", np.log2(d[:-1] / d[1:]))
    import matplotlib; matplotlib.use("Agg")
    from _plotstyle import apply as _s; _s()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 4.2)); f = np.array(fs[:-1])
    ax.loglog(f, d, "o-", color="red", label="$N=96$")
    ax.loglog(f, d[-1] * f / f[-1], "k--", lw=1, label=r"$O(\Delta t)$")
    ax.loglog(f, d[-1] * (f / f[-1]) ** 2, "k:", lw=1, label=r"$O(\Delta t^2)$")
    ax.set_xlabel(r"$\Delta t$ / explicit step"); ax.set_ylabel(r"max $|\mathbf{x}_c(\Delta t)-\mathbf{x}_c(\Delta t/2)|$")
    ax.legend(fontsize=10); fig.tight_layout(); fig.savefig(sys.argv[1], dpi=200); print("saved", sys.argv[1])
