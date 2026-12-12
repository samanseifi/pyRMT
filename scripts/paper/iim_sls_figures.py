"""Paper figures for the standard-linear-solid disc in the four-cell Taylor-Green vortex, sharp
interface (runs of iim_tg_cases.py, N=128): stored elastic energy for tau = 1e3, 1, 1/4 with the
neo-Hookean (mu_s = 2) check, and snapshots of the tau = 1 disc.
Writes <outdir>/sharp_sls_energy.png and <outdir>/sharp_ve_snapshots.png.
Usage: python scripts/paper/iim_sls_figures.py <outdir>
"""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
HERE = os.path.join(ROOT, "benchmarks"); sys.path[:0] = [ROOT, HERE]
from iim_tg_cases import cached

if __name__ == "__main__":
    out = sys.argv[1]
    import matplotlib; matplotlib.use("Agg")
    from _plotstyle import apply as _s; _s()
    import matplotlib.pyplot as plt
    H = {tau: cached("sls", 128, tau, "gform") for tau in (1.0, 0.25)}; neo = cached("neo", 128)[0]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot(neo[:, 0], neo[:, 2], "-", color="k", lw=1.8, label=r"$\tau\to\infty$ (elastic)")
    for tau, c, ls, lab in ((1.0, "blue", "--", r"$\tau=1$"), (0.25, "red", "-.", r"$\tau=0.25$")):
        h = H[tau][0]; ax.plot(h[:, 0], h[:, 2], ls, color=c, lw=1.6, label=lab)
    ax.set_xlabel("time $t$"); ax.set_ylabel(r"stored elastic energy"); ax.set_xlim(0, 2); ax.legend(fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "sharp_sls_energy.png"), dpi=200); plt.close(fig)
    runs = [(r"elastic ($\tau\to\infty$)", cached("neo", 128), "k", "-", 1.8),
            (r"$\tau=1$", H[1.0], "blue", "--", 1.6), (r"$\tau=0.25$", H[0.25], "red", "-.", 1.6)]
    ts = sorted(runs[0][1][1]); N = runs[0][1][1][ts[0]]["phi"].shape[0]; xc = (np.arange(N) + 0.5) / N
    lv = np.linspace(0.32, 0.68, 10)
    import matplotlib.gridspec as gs
    fig = plt.figure(figsize=(12.0, 6.0)); g = gs.GridSpec(2, len(ts), height_ratios=[1.0, 0.9], hspace=0.12, wspace=0.06)
    for c, t in enumerate(ts):
        ax = fig.add_subplot(g[0, c]); s0 = runs[2][1][1][t]; ins = s0["phi"] <= 0
        ax.contourf(xc, xc, s0["phi"], levels=[-10, 0.0], colors=["#f2c0c0"], alpha=0.45)
        ax.contour(xc, xc, np.where(ins, s0["X1"], np.nan), levels=lv, colors="0.35", linewidths=0.5, linestyles="--")
        ax.contour(xc, xc, np.where(ins, s0["X2"], np.nan), levels=lv, colors="0.35", linewidths=0.5, linestyles="--")
        for lab, (h_, sn), col, ls, lw in runs:
            ax.contour(xc, xc, sn[t]["phi"], levels=[0.0], colors=col, linestyles=ls, linewidths=lw)
        ax.set_xlim(0.12, 0.88); ax.set_ylim(0.12, 0.88); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(rf"$t={t:g}$", fontsize=12)
    ax = fig.add_subplot(g[1, :])
    for lab, (h_, sn), col, ls, lw in runs:
        ax.plot(h_[:, 0], h_[:, 4], ls, color=col, lw=lw, label=lab)
    for t in ts: ax.axvline(t, color="0.8", lw=0.8, zorder=0)
    ax.set_xlabel("time $t$"); ax.set_ylabel(r"Taylor deformation $D$"); ax.set_xlim(0, 2); ax.legend(fontsize=11, ncol=3, loc="upper right")
    fig.savefig(os.path.join(out, "sharp_ve_snapshots.png"), dpi=200, bbox_inches="tight"); print("saved", out)
