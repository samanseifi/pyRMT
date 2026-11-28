"""Paper figures for the standard-linear-solid disc in the four-cell Taylor-Green vortex, sharp
interface (runs of iim_tg_cases.py, N=128): stored elastic energy for tau = 1e3, 1, 1/4 with the
neo-Hookean (mu_s = 2) check, and snapshots of the tau = 1 disc.
Writes <outdir>/sharp_sls_energy.png and <outdir>/sharp_ve_snapshots.png.
Usage: python benchmarks/iim_sls_figures.py <outdir>
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iim_tg_cases import cached

if __name__ == "__main__":
    out = sys.argv[1]
    import matplotlib; matplotlib.use("Agg")
    from _plotstyle import apply as _s; _s()
    import matplotlib.pyplot as plt
    H = {tau: cached("sls", 128, tau) for tau in (1000.0, 1.0, 0.25)}; neo = cached("neo", 128)[0]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for tau, c, lab in ((1000.0, "k", r"$\tau=10^{3}$ (elastic limit)"), (1.0, "blue", r"$\tau=1$"), (0.25, "red", r"$\tau=0.25$")):
        h = H[tau][0]; ax.plot(h[:, 0], h[:, 2], "-", color=c, lw=1.8 if tau > 1 else 1.5, label=lab)
    ax.plot(neo[::12, 0], neo[::12, 2], "o", mfc="none", mec="0.45", ms=4, label=r"neo-Hookean, $\mu_s=2$")
    ax.set_xlabel("time $t$"); ax.set_ylabel(r"stored elastic energy"); ax.set_xlim(0, 2); ax.legend(fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "sharp_sls_energy.png"), dpi=200); plt.close(fig)
    snaps = H[1.0][1]; ts = sorted(snaps); N = snaps[ts[0]]["phi"].shape[0]; xc = (np.arange(N) + 0.5) / N
    fig, axes = plt.subplots(1, len(ts), figsize=(2.4 * len(ts), 2.7))
    for ax, t in zip(axes, ts):
        s = snaps[t]; sp = np.hypot(s["uc"], s["vc"])
        ax.contourf(xc, xc, s["phi"], levels=[-10, 0.0], colors=["#f2c0c0"])
        ax.streamplot(xc, xc, s["uc"], s["vc"], color=sp, cmap="viridis", linewidth=0.5, density=0.9,
                      arrowsize=0.5, arrowstyle="->")
        ax.contour(xc, xc, s["phi"], levels=[0.0], colors="k", linewidths=1.6)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(rf"$t={t:.1f}$", fontsize=12)
        for spn in ax.spines.values(): spn.set_edgecolor("0.6")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.02, wspace=0.06)
    fig.savefig(os.path.join(out, "sharp_ve_snapshots.png"), dpi=200, bbox_inches="tight"); print("saved", out)
