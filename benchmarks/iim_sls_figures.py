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
    H = {tau: cached("sls", 128, tau, "gform") for tau in (1.0, 0.25)}; neo = cached("neo", 128)[0]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot(neo[:, 0], neo[:, 2], "-", color="k", lw=1.8, label=r"$\tau\to\infty$ (elastic)")
    for tau, c, ls, lab in ((1.0, "blue", "--", r"$\tau=1$"), (0.25, "red", "-.", r"$\tau=0.25$")):
        h = H[tau][0]; ax.plot(h[:, 0], h[:, 2], ls, color=c, lw=1.6, label=lab)
    ax.set_xlabel("time $t$"); ax.set_ylabel(r"stored elastic energy"); ax.set_xlim(0, 2); ax.legend(fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "sharp_sls_energy.png"), dpi=200); plt.close(fig)
    rows = ((r"elastic ($\tau\to\infty$)", cached("neo", 128)[1]), (r"$\tau=1$", H[1.0][1]))
    ts = sorted(rows[0][1]); N = rows[0][1][ts[0]]["phi"].shape[0]; xc = (np.arange(N) + 0.5) / N
    lv = np.linspace(0.32, 0.68, 10)                              # material lines of the disc (centre 0.5, R 0.2)
    fig, axes = plt.subplots(2, len(ts), figsize=(2.4 * len(ts), 5.2))
    for r, (lab, sn) in enumerate(rows):
        for c, t in enumerate(ts):
            ax = axes[r, c]; s_ = sn[t]; ins = s_["phi"] <= 0; sp = np.hypot(s_["uc"], s_["vc"])
            ax.streamplot(xc, xc, s_["uc"], s_["vc"], color=sp, cmap="viridis", linewidth=0.5, density=0.9,
                          arrowsize=0.5, arrowstyle="->", zorder=1)
            ax.contourf(xc, xc, s_["phi"], levels=[-10, 0.0], colors=["#f2c0c0"], alpha=0.55, zorder=2)
            ax.contour(xc, xc, np.where(ins, s_["X1"], np.nan), levels=lv, colors="k", linewidths=0.6, linestyles="--", zorder=3)
            ax.contour(xc, xc, np.where(ins, s_["X2"], np.nan), levels=lv, colors="k", linewidths=0.6, linestyles="--", zorder=3)
            ax.contour(xc, xc, s_["phi"], levels=[0.0], colors="k", linewidths=1.6, zorder=4)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            if r == 0: ax.set_title(rf"$t={t:.1f}$", fontsize=12)
            if c == 0: ax.set_ylabel(lab, fontsize=12)
            for spn in ax.spines.values(): spn.set_edgecolor("0.6")
    fig.subplots_adjust(left=0.04, right=0.995, top=0.93, bottom=0.02, wspace=0.06, hspace=0.06)
    fig.savefig(os.path.join(out, "sharp_ve_snapshots.png"), dpi=200, bbox_inches="tight"); print("saved", out)
