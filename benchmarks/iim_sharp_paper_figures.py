"""Figures of the sharp-interface paper (sharp results only).

  conv_fields.png      disc in the TG vortex: successive-grid differences of the velocity (whole domain,
                       bulk) and of the pressure (off the interface, bulk) against the grid spacing
  conv_energy.png      the same runs: kinetic and strain energy histories on N = 32..256, and the
                       successive differences of the energies at t = 0.6
  static_sharp.png     exact static test (eigenstress ellipse): errors vs N, and the pressure on the
                       line through the centre at N = 64 with the exact pressure
  lid_centroid.png     lid-driven soft disc: centroid trajectory, sharp N = 128 and 192, against
                       Casquero et al. (2018), Sugiyama et al. (2011) 1024^2 and Jain et al. (2019) 128^2
  lid_snapshots.png    lid-driven soft disc, sharp N = 192: interface, deformed reference-map grid,
                       streamlines coloured by speed (cached snapshots of iim_lid_snapshots.py)
Usage: python benchmarks/iim_sharp_paper_figures.py <outdir> [which ...]
"""
import os, sys
import numpy as np
from scipy import ndimage as ndi
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CS = "red"
OD = lambda e: " ".join(f"{np.log2(e[i] / e[i + 1]):.2f}" for i in range(len(e) - 1))


def vortex():
    import iim_vortex_disc as V
    NS = [32, 64, 128, 256]; F = {N: V.cached("sharp", N) for N in NS}
    D = [V.differences(F[a], F[2 * a], a) for a in NS[:-1]]
    d = {q: np.array([x[q] for x in D]) for q in D[0]}
    for q in ("vel_L2", "vel_bulk", "p_off", "p_bulk", "KE", "W", "centroid"):
        print(f"  {q:9s} " + " ".join(f"{x:.2e}" for x in d[q]) + "  orders " + OD(d[q]))
    return NS, F, d


def fig_conv(out):
    import matplotlib.pyplot as plt
    NS, F, d = vortex(); h = 1.0 / np.array(NS[:-1])
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.3))
    for a, items, ttl in ((ax[0], (("vel_L2", "o-", "whole domain"), ("vel_bulk", "s--", "bulk")), "(a) velocity"),
                          (ax[1], (("p_off", "o-", "outside the cut cells"), ("p_bulk", "s--", "bulk")), "(b) pressure")):
        for q, sty, nm in items:
            a.loglog(h, d[q], sty, color=CS, mfc=("none" if "--" in sty else None), label=nm)
        r = d[items[0][0]][0]; a.loglog(h, 1.4 * r * (h / h[0]) ** 2, "k:", lw=1, label="second order")
        a.invert_xaxis(); a.set_xlabel(r"$\Delta x$ of the coarser grid"); a.set_title(ttl); a.legend(fontsize=9)
    ax[0].set_ylabel(r"$\|f_N-f_{2N}\|$")
    fig.tight_layout(); fig.savefig(os.path.join(out, "conv_fields.png"), dpi=200); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.3)); sty = {32: ":", 64: "-.", 128: "--", 256: "-"}
    for N in NS:
        H = F[N]["hist"]
        ax[0].plot(H[:, 0], H[:, 1], sty[N], color=CS, lw=1.0 + 0.3 * NS.index(N), label=f"$N={N}$")
        ax[1].plot(H[:, 0], H[:, 2], sty[N], color=CS, lw=1.0 + 0.3 * NS.index(N), label=f"$N={N}$")
    ax[0].set_ylabel("kinetic energy"); ax[1].set_ylabel("strain energy")
    for a, t in zip(ax, ("(a) kinetic energy", "(b) strain energy")):
        a.set_xlabel("time $t$"); a.set_title(t); a.legend(fontsize=9); a.set_xlim(0, 0.6)
    fig.tight_layout(); fig.savefig(os.path.join(out, "conv_energy.png"), dpi=200); plt.close(fig)


def fig_static(out):
    import matplotlib.pyplot as plt
    import iim_eigenstress as E, iim_eigenstress_pressure as EP
    ur, vr = E.reference(); ur -= ur.mean(); vr -= vr.mean(); pr = EP.reference_p(); M = E.M; rows = []
    for N in (32, 64, 128, 256):
        u, v, p, phi = EP.steady(N, "sharp"); st = M // N
        e = np.concatenate([(u - ur[st // 2::st, 0::st]).ravel(), (v - vr[0::st, st // 2::st]).ravel()])
        pex = pr[st // 2::st, st // 2::st]; s = phi <= 0
        dist = np.where(s, ndi.distance_transform_edt(s), ndi.distance_transform_edt(~s)) / N
        far = dist > 0.04; near = (dist > 1.5 / N) & (dist > 6 * EP.SIGMA)
        dd = (p - p[far].mean()) - (pex - pex[far].mean()); rows.append((N, np.abs(e).max(), np.abs(dd[near]).max()))
        if N == 64:
            j = N // 2; line = ((np.arange(N) + 0.5) / N, (p - p[far].mean())[j, :]); ex = (np.arange(M) / M, (pr - pex[far].mean())[st // 2 + j * st, :])
    r = np.array(rows); print("static: u max", r[:, 1], OD(r[:, 1]), "| p near", r[:, 2], OD(r[:, 2]))
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.3)); h = 1.0 / r[:, 0]
    ax[0].loglog(h, r[:, 1], "o-", color=CS, label="velocity"); ax[0].loglog(h, r[:, 2], "s--", color=CS, mfc="none", label="pressure, 1.5 cells from the interface")
    ax[0].loglog(h, 0.6 * r[0, 1] * (h / h[0]) ** 2, "k:", lw=1, label="second order")
    ax[0].invert_xaxis(); ax[0].set_xlabel(r"$\Delta x$"); ax[0].set_ylabel("maximum error"); ax[0].set_title("(a) errors"); ax[0].legend(fontsize=9)
    ax[1].plot(*ex, "k-", lw=1.0, label="exact"); ax[1].plot(*line, "s", color=CS, ms=3.6, mfc="none", label="sharp interface, $N=64$")
    ax[1].set_xlim(0.2, 0.8); ax[1].set_xlabel("$x$"); ax[1].set_ylabel("$p$ on the line through the centre"); ax[1].set_title("(b) pressure across the solid"); ax[1].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(out, "static_sharp.png"), dpi=200); plt.close(fig)


def fig_lid(out):
    import matplotlib.pyplot as plt
    from scipy.spatial import cKDTree
    from iim_lid_disc import OUT as LO
    rd = lambda f, **k: np.loadtxt(os.path.join(ROOT, "data", f), delimiter=",", **k)
    cq = rd("Casquero2018_fig2f_dcib1024.csv", skiprows=1); s1024 = rd("Casquero2018_fig2f_sugiyama1024.csv", skiprows=1)
    jain = rd("Jain2019_fig17_jain128.csv", skiprows=1)[:, :2]
    R = {N: np.load(os.path.join(LO, f"sharp_N{N}_f4_t24_area.npy"))[:, 1:3] for N in (128, 192)}
    T = cKDTree(cq)
    for N in R: print(f"  sharp {N}: to Casquero mean {T.query(R[N])[0].mean():.2e}")
    print(f"  Jain 128 points: to Casquero mean {T.query(jain)[0].mean():.2e};  Sugiyama 1024: {T.query(s1024)[0].mean():.2e}")
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 5.4))
    for a, lims in ((ax[0], None), (ax[1], ((0.45, 0.64), (0.63, 0.81)))):
        a.plot(cq[:, 0], cq[:, 1], ".", color="k", ms=0.5); a.plot([], [], "-", color="k", lw=1, label=r"Casquero et al., $1024^2$")
        a.plot(s1024[:, 0], s1024[:, 1], "o", mfc="none", mec="0.45", ms=4.5, label=r"Sugiyama et al., $1024^2$")
        a.plot(jain[:, 0], jain[:, 1], "-", color="blue", lw=1.0, label=r"Jain et al., $128^2$")
        a.plot(R[128][:, 0], R[128][:, 1], ":", color=CS, lw=1.5, label=r"present, $N=128$")
        a.plot(R[192][:, 0], R[192][:, 1], "-", color=CS, lw=1.5, label=r"present, $N=192$")
        a.set_aspect("equal"); a.set_xlabel("centroid $x$"); a.set_ylabel("centroid $y$")
        if lims: a.set_xlim(*lims[0]); a.set_ylim(*lims[1])
    ax[0].set_title(r"(a) centroid trajectory, $0\le t\le24$"); ax[1].set_title("(b) inner turns"); ax[1].legend(fontsize=9, loc="lower left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "lid_centroid.png"), dpi=200); plt.close(fig)


def fig_snaps(out):
    import matplotlib.pyplot as plt
    from iim_lid_disc import OUT as LO
    snaps = list(np.load(os.path.join(LO, "snaps_sharp_N192.npz"), allow_pickle=True)["snaps"])
    fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.8)); axes = axes.ravel()
    lv1 = np.linspace(0.42, 0.78, 10); lv2 = np.linspace(0.32, 0.68, 10)
    vmax = max(np.hypot(s["uc"], s["vc"]).max() for s in snaps)
    for ax, s in zip(axes, snaps):
        xc = s["Xc"][0, :]; yc = s["Yc"][:, 0]; ins = s["phi"] <= 0; sp = np.hypot(s["uc"], s["vc"])
        sm = ax.streamplot(xc, yc, s["uc"], s["vc"], color=sp, cmap="viridis", norm=plt.Normalize(0, vmax),
                           linewidth=0.5, density=0.9, arrowsize=0.5, arrowstyle="->", zorder=1)
        ax.contourf(xc, yc, s["phi"], levels=[-10, 0.0], colors=["#f2c0c0"], zorder=2)
        ax.contour(xc, yc, np.where(ins, s["X1"], np.nan), levels=lv1, colors="k", linewidths=0.6, linestyles="--", zorder=3)
        ax.contour(xc, yc, np.where(ins, s["X2"], np.nan), levels=lv2, colors="k", linewidths=0.6, linestyles="--", zorder=3)
        ax.contour(xc, yc, s["phi"], levels=[0.0], colors="k", linewidths=1.6, zorder=4)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(rf"$t={s['t']:.2f}$", fontsize=12)
        for spn in ax.spines.values(): spn.set_edgecolor("0.6")
    axes[-1].axis("off")
    cb = fig.colorbar(sm.lines, ax=axes[-1], fraction=0.5, shrink=0.8, location="left"); cb.set_label(r"$|\mathbf{u}|$")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.02, wspace=0.06, hspace=0.12)
    fig.savefig(os.path.join(out, "lid_snapshots.png"), dpi=200, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    from _plotstyle import apply as _s; _s()
    out = sys.argv[1]; which = sys.argv[2:] or ["conv", "static", "lid", "snaps"]
    for w in which:
        print(w); {"conv": fig_conv, "static": fig_static, "lid": fig_lid, "snaps": fig_snaps}[w](out)
    print("saved", out)
