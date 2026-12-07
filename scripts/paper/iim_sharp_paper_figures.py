"""Figures of the sharp-interface paper (sharp results only).

  conv.png             disc in the TG vortex: successive-grid differences of (a) the velocity and the
                       pressure, (b) the kinetic and strain energy histories (time-L2), against dx
  static_sharp.png     exact static test (eigenstress ellipse): errors vs N, and the pressure on the
                       line through the centre at N = 64 with the exact pressure
  lid_centroid.png     lid-driven soft disc: centroid trajectory, sharp N = 128 and 192, against
                       Casquero et al. (2018), Sugiyama et al. (2011) 1024^2 and Jain et al. (2019) 128^2
  lid_snapshots.png    lid-driven soft disc, sharp N = 192: interface, deformed reference-map grid,
                       streamlines coloured by speed (cached snapshots of iim_lid_snapshots.py)
Usage: python scripts/paper/iim_sharp_paper_figures.py <outdir> [which ...]
"""
import os, sys
import numpy as np
from scipy import ndimage as ndi
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
HERE = os.path.join(ROOT, "benchmarks"); sys.path[:0] = [ROOT, HERE]
CS = "red"
FIG2, FIG1, LEG = (10.0, 4.2), (5.2, 4.2), 11      # standard sizes of two- and one-panel figures; legend font
OD = lambda e: " ".join(f"{np.log2(e[i] / e[i + 1]):.2f}" for i in range(len(e) - 1))


def vortex():
    import iim_vortex_disc as V
    NS = [32, 64, 128, 256, 512]; F = {N: V.cached("sharp", N, model="gform") for N in NS}
    D = [V.differences(F[a], F[2 * a], a) for a in NS[:-1]]
    d = {q: np.array([x[q] for x in D]) for q in D[0]}
    for q in ("vel_L2", "vel_bulk", "p_off", "p_bulk", "KE", "W", "centroid"):
        print(f"  {q:9s} " + " ".join(f"{x:.2e}" for x in d[q]) + "  orders " + OD(d[q]))
    return NS, F, d


def fig_conv(out):
    import matplotlib.pyplot as plt
    NS, F, d = vortex(); h = 1.0 / np.array(NS[:-1])
    E = {}
    for k, nm in ((1, "KE"), (2, "W")):          # time-L2 successive differences of the energy histories
        e = []
        for a in NS[:-1]:
            A, B = F[a]["hist"], F[2 * a]["hist"]; e.append(np.sqrt(np.mean((A[:, k] - np.interp(A[:, 0], B[:, 0], B[:, k])) ** 2)))
        E[nm] = np.array(e); print(f"  energy {nm} time-L2 " + " ".join(f"{x:.2e}" for x in e) + "  orders " + OD(E[nm]))
    fig, ax = plt.subplots(1, 2, figsize=FIG2)
    a = ax[0]
    a.loglog(h, d["vel_L2"], "o-", color="blue", label="velocity, whole domain")
    a.loglog(h, d["vel_bulk"], "o--", color="blue", mfc="none", label="velocity, bulk")
    a.loglog(h, d["p_off"], "s-", color="red", label="pressure, outside cut cells")
    a.loglog(h, d["p_bulk"], "s--", color="red", mfc="none", label="pressure, bulk")
    a.loglog(h, 0.5 * d["vel_L2"][-1] * (h / h[-1]) ** 2, "k:", lw=1.2, label=r"$O(\Delta x^2)$")
    a.set_title("(a) velocity and pressure")
    a = ax[1]
    a.loglog(h, E["KE"], "^-", color="green", label="kinetic energy")
    a.loglog(h, E["W"], "v-", color="black", label="strain energy")
    a.loglog(h, 0.5 * E["KE"][-1] * (h / h[-1]) ** 2, "k:", lw=1.2, label=r"$O(\Delta x^2)$")
    a.set_title("(b) energies")
    for a in ax:
        a.set_xlabel(r"$\Delta x$ of the coarser grid"); a.legend(fontsize=LEG - 1.5)
    ax[0].set_ylabel(r"$\|f_N-f_{2N}\|$")
    fig.tight_layout(); fig.savefig(os.path.join(out, "conv.png"), dpi=200); plt.close(fig)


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
    fig, ax = plt.subplots(1, 2, figsize=FIG2); h = 1.0 / r[:, 0]
    ax[0].loglog(h, r[:, 1], "o-", color="blue", label="velocity"); ax[0].loglog(h, r[:, 2], "s-", color="red", label="pressure, 1.5 cells from $\\Gamma$")
    ax[0].loglog(h, 0.6 * r[0, 1] * (h / h[0]) ** 2, "k:", lw=1.2, label=r"$O(\Delta x^2)$")
    ax[0].set_xlabel(r"$\Delta x$"); ax[0].set_ylabel("maximum error"); ax[0].set_title("(a) errors"); ax[0].legend(fontsize=LEG - 1)
    ax[1].plot(*ex, "k-", lw=1.2, label="exact"); ax[1].plot(*line, "s", color="red", ms=4, mfc="none", label="present, $N=64$")
    ax[1].set_xlim(0.2, 0.8); ax[1].set_xlabel("$x$"); ax[1].set_ylabel("$p$ on the line through the centre"); ax[1].set_title("(b) pressure across the solid"); ax[1].legend(fontsize=LEG - 1)
    fig.tight_layout(); fig.savefig(os.path.join(out, "static_sharp.png"), dpi=200); plt.close(fig)


def _thin(P, ds):
    """Points of a dense curve P spaced at least ds apart along it (for markers)."""
    keep = [0]
    for i in range(1, len(P)):
        if np.hypot(*(P[i] - P[keep[-1]])) >= ds: keep.append(i)
    return P[keep]


def fig_lid(out):
    import matplotlib.pyplot as plt
    from scipy.spatial import cKDTree
    from iim_lid_disc import cache_file
    rd = lambda f, **k: np.loadtxt(os.path.join(ROOT, "data", f), delimiter=",", **k)
    def run24(N):                                          # the t <= 24 part of the t <= 50 run
        a = np.load(cache_file("sharp", N, 4, 50)); return a[a[:, 0] <= 24.0]
    cq = rd("Casquero2018_fig2f_dcib1024.csv", skiprows=1); s1024 = rd("Casquero2018_fig2f_sugiyama1024.csv", skiprows=1)
    jain = rd("Jain2019_fig17_jain128.csv", skiprows=1)[:, :2]
    R = {N: run24(N)[:, 1:3] for N in (128, 192)}
    T = cKDTree(cq)
    for N in R: print(f"  present {N}: to Casquero mean {T.query(R[N])[0].mean():.2e}")
    cq = cq[cKDTree(R[192]).query(cq)[0] < 4e-3]          # the part of the t <= 50 curve that t <= 24 covers
    print(f"  Jain 128: {T.query(jain)[0].mean():.2e};  Sugiyama 1024: {T.query(s1024)[0].mean():.2e}")
    tr = run24(128); tt, P = tr[:, 0], tr[:, 1:3]
    order = lambda Q: Q[np.argsort(tt[cKDTree(P).query(Q)[1]], kind="stable")]   # order a curve along our trajectory
    cqo, s1o, jo = order(cq), order(s1024), order(jain)
    fig, ax = plt.subplots(1, 2, figsize=FIG2)
    for a, lims in ((ax[0], None), (ax[1], ((0.45, 0.64), (0.63, 0.81)))):
        a.plot(P[:, 0], P[:, 1], "-", color="red", lw=2.4, label=r"present, $N=128$")      # under the references
        a.plot(cqo[:, 0], cqo[:, 1], "--", color="black", lw=1.2, label=r"Casquero et al. (2018), $1024^2$")
        a.plot(s1o[:, 0], s1o[:, 1], "-.", color="blue", lw=1.3, label=r"Sugiyama et al. (2011), $1024^2$")
        a.plot(jo[:, 0], jo[:, 1], ":", color="green", lw=1.6, label=r"Jain et al. (2019), $128^2$")
        a.set_aspect("equal"); a.set_xlabel("centroid $x$"); a.set_ylabel("centroid $y$")
        if lims: a.set_xlim(*lims[0]); a.set_ylim(*lims[1])
    ax[0].set_title(r"(a) centroid trajectory, $0\le t\le24$"); ax[1].set_title("(b) inner turns")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=LEG - 1, frameon=False, handlelength=2.6)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(out, "lid_centroid.png"), dpi=200); plt.close(fig)


def fig_snaps(out):
    import matplotlib.pyplot as plt
    from iim_lid_disc import OUT as LO, XI_VELOCITY
    xv = "" if XI_VELOCITY == "grid" else "_" + XI_VELOCITY
    snaps = list(np.load(os.path.join(LO, f"snaps_gform{xv}_N192.npz"), allow_pickle=True)["snaps"])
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
    fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.02, wspace=0.06, hspace=0.12)
    fig.savefig(os.path.join(out, "lid_snapshots.png"), dpi=200, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    from _plotstyle import apply as _s; _s()
    out = sys.argv[1]; which = [w for w in (sys.argv[2:] or ["conv", "static", "lid", "snaps"]) if w != "lid_energy"]
    for w in which:
        print(w); {"conv": fig_conv, "static": fig_static, "lid": fig_lid, "snaps": fig_snaps}[w](out)
    print("saved", out)


def fig_lid_energy(out):
    """Elastic energy of the lid-driven disc to t = 50 against Casquero et al. (2018), Fig. 2(d)."""
    import matplotlib.pyplot as plt
    from iim_lid_disc import cache_file
    E = np.loadtxt(os.path.join(ROOT, "data", "Casquero2018_fig2d_energy256.csv"), delimiter=",", skiprows=1)
    fig, ax = plt.subplots(figsize=(10.0, 3.8))
    for N, ls, lw in ((128, "--", 1.4), (192, "-", 1.8)):
        a = np.load(cache_file("sharp", N, 4, 50))
        ax.plot(a[:, 0], a[:, 8], ls, color="red", lw=lw, label=f"present, $N={N}$", zorder=3)
    ax.plot(E[::12, 0], E[::12, 1], ":", color="black", lw=1.6, label="Casquero et al. (2018), $256^2$", zorder=4)
    ax.set_xlabel("time $t$"); ax.set_ylabel("elastic energy"); ax.set_xlim(0, 50); ax.set_ylim(0, 0.008)
    ax.legend(fontsize=LEG - 1)
    fig.tight_layout(); fig.savefig(os.path.join(out, "lid_energy.png"), dpi=200); plt.close(fig)


if __name__ == "__main__" and "lid_energy" in sys.argv:
    import matplotlib; matplotlib.use("Agg")
    from _plotstyle import apply as _s2; _s2()
    fig_lid_energy(sys.argv[1]); print("saved lid_energy")
