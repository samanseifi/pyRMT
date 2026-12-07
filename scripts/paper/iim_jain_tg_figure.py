"""Disc in the four-cell Taylor-Green vortex (Jain, Kamrin & Mani 2019, Fig. 14): kinetic and strain
energy of the sharp-interface runs (iim_tg_cases.py, case jain_rm: neo-Hookean mu_s = 1 from the
reference map) at N = 128 (the resolution of the references), against Jain et al., Zhao et al. and Robinson-Mosher et al.
(curves extracted from Jain et al. Fig. 14b, benchmarks/data/jain2019_fig14b_*.csv; bin-averaged and
PCHIP-smoothed as in disc_tg_energy_figure.py). Writes <png>.
Usage: python scripts/paper/iim_jain_tg_figure.py <png>
"""
import os, sys
import numpy as np
from scipy.interpolate import PchipInterpolator
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
HERE = os.path.join(ROOT, "benchmarks"); sys.path[:0] = [ROOT, HERE]
from iim_tg_cases import cached
DD = os.path.join(HERE, "data")


def smooth(t, y, n=400):
    o = np.argsort(t); t, y = np.asarray(t)[o], np.asarray(y)[o]; k = np.concatenate(([True], np.diff(t) > 1e-9))
    t, y = t[k], y[k]; tt = np.linspace(t.min(), t.max(), n); return tt, PchipInterpolator(t, y)(tt)


def ref(m, comp):
    d = np.loadtxt(os.path.join(DD, f"jain2019_fig14b_{m}_{comp}.csv"), delimiter=",", skiprows=1); t, y = d[:, 0], d[:, 1]
    if comp == "se":
        return smooth(t, y)
    bins = np.linspace(t.min(), t.max(), 61); idx = np.digitize(t, bins)
    tb = [t[idx == b].mean() for b in range(1, 61) if (idx == b).any()]; yb = [y[idx == b].mean() for b in range(1, 61) if (idx == b).any()]
    return smooth(tb, yb)


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    from _plotstyle import apply as _s; _s()
    import matplotlib.pyplot as plt
    refs = {"Jain": ("black", "--", "Jain et al. (2019)"), "Zhao": ("blue", "-.", "Zhao et al. (2008)"),
            "Mosher": ("green", ":", "Robinson-Mosher et al. (2011)")}
    runs = {N: cached("jain_rm", N)[0] for N in (128,)}          # the resolution of the references
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.2))
    for j, (comp, col) in enumerate((("ke", 1), ("se", 2))):
        for m, (c, ls, lab) in refs.items():
            r = ref(m, comp); ax[j].plot(r[0], r[1], color=c, ls=ls, lw=1.5, label=lab)
        h = runs[128]; ax[j].plot(h[:, 0], h[:, col], color="red", ls="-", lw=2.0, label="present, $N=128$")
        ax[j].set_xlabel("time $t$"); ax[j].set_xlim(0, 1)
    ax[0].set_ylabel("kinetic energy"); ax[0].set_ylim(0.010, 0.026); ax[0].set_title("(a) kinetic energy"); ax[0].legend(loc="upper right", fontsize=10)
    ax[1].set_ylabel("strain energy"); ax[1].set_ylim(0, 0.011); ax[1].set_title("(b) strain energy")
    fig.tight_layout(); fig.savefig(sys.argv[1], dpi=300); print("saved", sys.argv[1])
    for m in refs:
        r = ref(m, "ke"); i = (r[0] > 0.1) & (r[0] < 0.35); s = ref(m, "se")
        print(f"{m}: KE dip {r[1][i].min():.4f} at {r[0][i][r[1][i].argmin()]:.3f}; SE peak {s[1].max():.4f} at {s[0][s[1].argmax()]:.3f}")
