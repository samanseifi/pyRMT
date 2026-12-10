"""Figures of the sharp-interface paper (sharp results only).

  conv.png             disc in the TG vortex: successive-grid differences of (a) the velocity and the
                       pressure, (b) the kinetic and strain energy histories (time-L2), against dx
  static_sharp.png     exact static test (eigenstress ellipse): pressure, speed and velocity error at
                       N = 64, and the maximum errors on N = 32 to 1024
  lid_centroid.png     lid-driven soft disc: centroid trajectory, sharp N = 128 and 192, against
                       Casquero et al. (2018), Sugiyama et al. (2011) 1024^2 and Jain et al. (2019) 128^2
  lid_snapshots.png    lid-driven soft disc, sharp N = 192: interface, deformed reference-map grid,
                       streamlines coloured by speed (cached snapshots of iim_lid_snapshots.py)
  lid_energy.png, lid_sls.png, transport.png, tg_snapshots.png: see the functions below
Usage: python scripts/paper/iim_sharp_paper_figures.py <outdir> [which ...]
       which: conv static lid snaps (default), lid_energy, lid_sls, transport, tg_snaps
"""
import os, sys
import numpy as np
from scipy import ndimage as ndi
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
HERE = os.path.join(ROOT, "benchmarks"); sys.path[:0] = [ROOT, HERE]
CS = "red"
FIG2, FIG1, LEG = (10.0, 4.2), (5.2, 4.2), 11      # standard sizes of two- and one-panel figures; legend font
OD = lambda e: " ".join(f"{np.log2(e[i] / e[i + 1]):.2f}" for i in range(len(e) - 1))


def vortex(equal_dt=True):
    """Successive-grid differences of the disc in the TG vortex. equal_dt: every grid at the default step
    of N = 512 (scripts/runs/vortex_equal_dt.py), so that the temporal error cancels; else dt ~ h."""
    import iim_vortex_disc as V
    NS = [32, 64, 128, 256, 512]
    F = {N: V.cached("sharp", N, model="gform", dt_power=("eq512" if equal_dt and N < 512 else 1)) for N in NS}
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
    a.loglog(h, 0.5 * d["vel_bulk"][-1] * (h / h[-1]) ** 2, "k:", lw=1.2, label=r"$O(\Delta x^2)$")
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
    """Exact Stokes test (stressed ellipse). Fields at N = 64: (a) pressure, (b) speed and streamlines,
    (c) pointwise velocity error; (d) maximum errors on N = 32 to 1024. The velocity error is taken at
    the points farther than 0.006 from the interface, where the reference (iim_eigenstress.reference_far)
    is exact; reference(), valid at every point, has an error of about 4e-5 next to the interface."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    import iim_eigenstress as E, iim_eigenstress_pressure as EP
    ur, vr = E.reference_far(EP.SIGMA); ur -= ur.mean(); vr -= vr.mean()
    ua, va = E.reference(); ua -= ua.mean(); va -= va.mean(); pr = EP.reference_p(); M = E.M; rows = []
    for N in (32, 64, 128, 256, 512, 1024):
        u, v, p, phi = EP.steady(N, "sharp"); st = M // N; h = 1.0 / N
        xc = (np.arange(N) + 0.5) * h; xf = np.arange(N) * h; Xu, Yu = np.meshgrid(xf, xc); Xv, Yv = np.meshgrid(xc, xf)
        eu, ev = u - ur[st // 2::st, 0::st], v - vr[0::st, st // 2::st]
        e = np.concatenate([eu[E.distance(Xu, Yu) > 6 * EP.SIGMA], ev[E.distance(Xv, Yv) > 6 * EP.SIGMA]])
        e_all = max(np.abs(u - ua[st // 2::st, 0::st]).max(), np.abs(v - va[0::st, st // 2::st]).max())
        pex = pr[st // 2::st, st // 2::st]; s = phi <= 0
        dist = np.where(s, ndi.distance_transform_edt(s), ndi.distance_transform_edt(~s)) / N
        far = dist > 0.04; near = (dist > 1.5 / N) & (dist > 6 * EP.SIGMA)
        dd = (p - p[far].mean()) - (pex - pex[far].mean()); rows.append((N, np.abs(e).max(), np.abs(dd[near]).max(), e_all))
        if N == 64:
            eu, ev = u - ua[st // 2::st, 0::st], v - va[0::st, st // 2::st]
            F = dict(p=p - p[far].mean(), phi=phi, uc=0.5 * (u + np.roll(u, -1, 1)), vc=0.5 * (v + np.roll(v, -1, 0)),
                     err=np.hypot(0.5 * (eu + np.roll(eu, -1, 1)), 0.5 * (ev + np.roll(ev, -1, 0))))
    r = np.array(rows); print("static: u max", r[:, 1], OD(r[:, 1]), "| p near", r[:, 2], OD(r[:, 2]))
    for i, (N, eu_, ep_, ea_) in enumerate(r):
        o = "" if i == 0 else f"  orders {np.log2(r[i-1, 1] / eu_):.2f} {np.log2(r[i-1, 2] / ep_):.2f}"
        print(f"  N={int(N):4d}  velocity {eu_:.2e} (all points, reference(): {ea_:.2e})  pressure {ep_:.2e}{o}")
    N = F["p"].shape[0]; xe = np.linspace(0, 1, N + 1); xc = (np.arange(N) + 0.5) / N
    fig, axs = plt.subplots(2, 2, figsize=(10.0, 8.6)); ax = axs.ravel()
    panels = ((F["p"], "RdBu_r", None, "(a) pressure $p$"), (np.hypot(F["uc"], F["vc"]), "viridis", None, r"(b) speed $|\mathbf{u}|$"),
              (F["err"], "magma", LogNorm(1e-7, F["err"].max()), r"(c) velocity error"))
    for a, (q, cm, nm, tl) in zip(ax, panels):
        if nm is None and cm == "RdBu_r":
            vm = np.abs(q).max(); m = a.pcolormesh(xe, xe, q, cmap=cm, vmin=-vm, vmax=vm, rasterized=True)
        else:
            m = a.pcolormesh(xe, xe, q, cmap=cm, norm=nm, rasterized=True)
        a.contour(xc, xc, F["phi"], levels=[0.0], colors="k", linewidths=1.4)
        if tl.startswith("(b)"):
            a.streamplot(xc, xc, F["uc"], F["vc"], color="w", linewidth=0.6, density=1.0, arrowsize=0.6)
        a.set_aspect("equal"); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_title(tl); a.set_xlabel("$x$"); a.set_ylabel("$y$")
        cb = fig.colorbar(m, ax=a, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=9)
    a = ax[3]; h = 1.0 / r[:, 0]
    a.loglog(h, r[:, 1], "o-", color="blue", label="velocity")
    a.loglog(h, r[:, 2], "s-", color="red", label="pressure")
    a.loglog(h, 0.4 * r[-1, 1] * (h / h[-1]) ** 2, "k:", lw=1.2, label=r"$O(\Delta x^2)$")
    a.set_xlabel(r"$\Delta x$"); a.set_ylabel("maximum error"); a.set_title("(d) convergence, $N=32$ to $1024$")
    a.legend(fontsize=LEG - 1.5)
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
    out = sys.argv[1]; which = [w for w in (sys.argv[2:] or ["conv", "static", "lid", "snaps"]) if w not in ("lid_energy", "lid_sls", "transport", "tg_snaps")]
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


def fig_transport(out):
    """Transport of the reference map alone (iim_transport_tests.py): (a) Zalesak's slotted disc
    after one revolution, N = 50, 100, 200, on the exact shape; (b) disc in the time-reversed single
    vortex (T = 2) at the largest stretch, t = 1, N = 128; (c) the same at t = T, N = 64 and 128."""
    import matplotlib.pyplot as plt
    import iim_transport_tests as TT
    def contour(a, X1, X2, phi0, N, **kw):
        p, _, da = TT.chi_sub(X1, X2, phi0, N); s = (np.arange(p.shape[0]) + 0.5) * da
        # drop subgrid points whose 4 x 4 interpolation stencil reaches outside the extension band
        # (xi = 0 there): at a thin tip the band is narrow and such points map back into the shape
        bad = ndi.maximum_filter((X1 == 0) & (X2 == 0), size=5, mode="wrap")
        bad = np.repeat(np.repeat(bad, TT.SUB, 0), TT.SUB, 1)
        return a.contour(s, s, np.where(np.isfinite(p) & ~bad, p, 1.0), levels=[0.0], **kw)
    def exact(a, phi0):
        s = np.linspace(0, 1, 2001); xs, ys = np.meshgrid(s, s)
        a.contour(s, s, phi0(xs, ys), levels=[0.0], colors="k", linewidths=2.6, zorder=1)
    fig, ax = plt.subplots(1, 3, figsize=(12.0, 4.4))
    sty = {50: ("blue", (0, (4, 2)), 1.4), 64: ("blue", (0, (4, 2)), 1.4), 100: ("red", "-", 1.2), 128: ("red", "-", 1.2), 200: ("orange", ":", 1.6)}
    exact(ax[0], TT.phi_zalesak)
    for N in (50, 100, 200):
        r = TT.cached("zalesak", N); c, ls, lw = sty[N]
        contour(ax[0], r["X1"], r["X2"], TT.phi_zalesak, N, colors=c, linestyles=[ls], linewidths=lw, zorder=3)
        print(f"  zalesak N={N}: E {float(r['E']):.2e}  dA {100 * float(r['dA']):+.4f}%")
    ax[0].set_xlim(0.32, 0.68); ax[0].set_ylim(0.57, 0.93); ax[0].set_title("(a) slotted disc, one revolution")
    N = 128; r = TT.run("vortex", N, 2.0, snap=1.0)
    contour(ax[1], r["X1s"], r["X2s"], TT.phi_disc, N, colors="red", linewidths=1.4)
    h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; Xc, Yc = np.meshgrid(xc, xc); ins = TT.phi_disc(r["X1s"], r["X2s"]) <= 0
    ax[1].contour(xc, xc, np.where(ins, r["X1s"], np.nan), levels=np.linspace(0.36, 0.64, 8), colors="0.5", linewidths=0.4, linestyles="--")
    ax[1].contour(xc, xc, np.where(ins, r["X2s"], np.nan), levels=np.linspace(0.61, 0.89, 8), colors="0.5", linewidths=0.4, linestyles="--")
    ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1); ax[1].set_title(r"(b) single vortex, $t=T/2$, $N=128$")
    exact(ax[2], TT.phi_disc)
    for N in (64, 128):
        r = TT.cached("vortex2", N); c, ls, lw = sty[N]
        contour(ax[2], r["X1"], r["X2"], TT.phi_disc, N, colors=c, linestyles=[ls], linewidths=lw, zorder=3)
        print(f"  vortex2 N={N}: E {float(r['E']):.2e}  dA {100 * float(r['dA']):+.4f}%  max {100 * float(r['amax']):.3f}%")
    ax[2].set_xlim(0.32, 0.68); ax[2].set_ylim(0.57, 0.93); ax[2].set_title(r"(c) single vortex, $t=T$")
    for a in ax: a.set_aspect("equal"); a.set_xlabel("$x$")
    ax[0].set_ylabel("$y$")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color="k", lw=2.6, label="exact"), Line2D([], [], color="blue", ls=(0, (4, 2)), lw=1.4, label="$N=50$ (a), $64$ (c)"),
          Line2D([], [], color="red", lw=1.2, label="$N=100$ (a), $128$ (b, c)"), Line2D([], [], color="orange", ls=":", lw=1.6, label="$N=200$ (a)")]
    fig.legend(handles=hs, loc="lower center", ncol=4, fontsize=LEG - 1, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(out, "transport.png"), dpi=200); plt.close(fig)


if __name__ == "__main__" and "transport" in sys.argv:
    import matplotlib; matplotlib.use("Agg")
    from _plotstyle import apply as _s4; _s4()
    fig_transport(sys.argv[1]); print("saved transport")


def fig_lid_sls(out):
    """Lid-driven standard-linear-solid disc (mu_s = G = 0.05, N = 128): centroid trajectory for
    several relaxation times; tau -> infinity is the elastic disc of lid_centroid.png."""
    import matplotlib.pyplot as plt
    import iim_lid_disc as L
    runs = ((np.inf, "black", "-", 2.0, r"$\tau\to\infty$ (elastic)"), (10.0, "green", ":", 1.8, r"$\tau=10$"),
            (3.0, "magenta", (0, (5, 1.5, 1, 1.5)), 1.5, r"$\tau=3$"), (1.0, "blue", "--", 1.5, r"$\tau=1$"),
            (0.3, "red", "-.", 1.5, r"$\tau=0.3$"))
    L.MU_S, L.G = 0.05, 0.05
    fig, ax = plt.subplots(1, 2, figsize=FIG2)
    for tau, c, ls, lw, lab in runs:
        L.TAU = tau; tr = np.load(L.cache_file("sharp", 128, 4, 24))
        for a in ax: a.plot(tr[:, 1], tr[:, 2], linestyle=ls, color=c, lw=lw, label=lab)
    for a, lims in ((ax[0], None), (ax[1], ((0.45, 0.64), (0.63, 0.81)))):
        a.set_aspect("equal"); a.set_xlabel("centroid $x$"); a.set_ylabel("centroid $y$")
        if lims: a.set_xlim(*lims[0]); a.set_ylim(*lims[1])
    ax[0].set_title(r"(a) centroid trajectory, $0\le t\le24$"); ax[1].set_title("(b) inner turns")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=LEG - 1, frameon=False, handlelength=2.6)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(out, "lid_sls.png"), dpi=200); plt.close(fig)


if __name__ == "__main__" and "lid_sls" in sys.argv:
    import matplotlib; matplotlib.use("Agg")
    from _plotstyle import apply as _s3; _s3()
    fig_lid_sls(sys.argv[1]); print("saved lid_sls")


def fig_tg_snaps(out):
    """Disc in the four-cell Taylor-Green vortex (jain_rm, N = 128): interface, deformed reference grid
    and streamlines at t = 0, 0.2, ..., 1.0 (scripts/runs/tg_snapshots.py writes the snapshots)."""
    import matplotlib.pyplot as plt
    import iim_tg_cases as T
    c = T.CASES["jain_rm"]; R, psi0, k = c["R"], c["psi0"], c["kw"] * np.pi
    snaps = np.load(os.path.join(T.OUT, "jain_rm_kink_snaps_N128.npz"), allow_pickle=True)["snaps"].item()
    N = 128; h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; Xc, Yc = np.meshgrid(xc, xc)
    frames = [(0.0, Xc, Yc, psi0 * k * np.sin(k * Xc) * np.cos(k * Yc), -psi0 * k * np.cos(k * Xc) * np.sin(k * Yc))]
    frames += [(t, snaps[t]["X1"], snaps[t]["X2"], snaps[t]["uc"], snaps[t]["vc"]) for t in sorted(snaps)]
    vmax = max(np.hypot(f[3], f[4]).max() for f in frames)
    lv = 0.5 + np.linspace(-R, R, 9)[1:-1]
    fig, axes = plt.subplots(1, len(frames), figsize=(12.0, 2.3))
    for ax, (t, X1, X2, uc, vc) in zip(axes, frames):
        phi = np.hypot(X1 - 0.5, X2 - 0.5) - R; ins = phi <= 0
        ax.streamplot(xc, xc, uc, vc, color=np.hypot(uc, vc), cmap="viridis", norm=plt.Normalize(0, vmax),
                      linewidth=0.45, density=0.8, arrowsize=0.45, arrowstyle="->", zorder=1)
        ax.contourf(xc, xc, phi, levels=[-10, 0.0], colors=["#f2c0c0"], zorder=2)
        for X in (X1, X2):
            ax.contour(xc, xc, np.where(ins, X, np.nan), levels=lv, colors="k", linewidths=0.5, linestyles="--", zorder=3)
        ax.contour(xc, xc, phi, levels=[0.0], colors="k", linewidths=1.4, zorder=4)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(rf"$t={t:.1f}$", fontsize=12)
        for spn in ax.spines.values(): spn.set_edgecolor("0.6")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.01, wspace=0.05)
    fig.savefig(os.path.join(out, "tg_snapshots.png"), dpi=200, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__" and "tg_snaps" in sys.argv:
    import matplotlib; matplotlib.use("Agg")
    from _plotstyle import apply as _s5; _s5()
    fig_tg_snaps(sys.argv[1]); print("saved tg_snaps")
