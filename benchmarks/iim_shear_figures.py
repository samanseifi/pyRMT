"""Figures of the two shear examples of the sharp paper (cached runs only).

  layer_shear.png  oscillatory shear of a solid layer between two fluid layers: (a) velocity profiles
                   against the exact solution, (b) maximum error against N, (c) response at a probe in
                   the solid against the Deborah number, with the exact curve
  disc_shear.png   (visco)elastic disc in plane shear: Taylor deformation and inclination against Ca
                   (elastic) and Wi (standard linear solid), with the unbounded steady-state theory
Runs: benchmarks/runs_new_examples.sh. Usage: python benchmarks/iim_shear_figures.py <outdir>
"""
import os, sys, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
FIG2, LEG = (10.0, 4.2), 11


def fig_layer(out):
    import matplotlib.pyplot as plt
    import iim_layer_shear as L
    D = os.path.join(ROOT, "outputs", "iim_layer")
    ld = lambda c, p, N: np.load(os.path.join(D, f"{c}_dt{p}_N{N}.npz"))
    fig, ax = plt.subplots(1, 3, figsize=(12.0, 4.0))
    a = ax[0]
    for c, col, lab in (("elastic", "blue", "neo-Hookean"), ("sls", "red", r"SLS, $\mathrm{De}=1$")):
        d = ld(c, 2, 64); yf = np.linspace(0, 1, 801)
        U, _ = L.exact(**L.CASES[c]); t = 2 * np.pi / L.OMEGA
        a.plot(np.real(U(yf) * np.exp(1j * L.OMEGA * t)), yf, "-", color=col, lw=1.4, label=f"exact, {lab}")
        a.plot(d["u"][::2], d["y"][::2], "o", color=col, mfc="none", ms=4.5, label=f"present, {lab}")
    a.axhspan(L.A, L.B, color="#f2c0c0", alpha=0.45, lw=0)
    a.set_xlabel(r"$u$ at $t=T$"); a.set_ylabel("$y$"); a.set_ylim(0, 1); a.set_title("(a) velocity, $N=64$")
    a.legend(fontsize=LEG - 3, loc="lower right")
    a = ax[1]
    for c, col, mk in (("elastic", "blue", "o"), ("sls", "red", "s")):
        for p, NS, ls in ((1, (32, 64, 128, 256), "--"), (2, (32, 64, 128), "-")):
            e = [float(ld(c, p, N)["emax"]) for N in NS]
            a.loglog(1.0 / np.array(NS), e, mk + ls, color=col, mfc="none" if p == 1 else col,
                     label=("neo-Hookean" if c == "elastic" else "SLS") + (r", $\Delta t\propto\Delta x$" if p == 1 else r", $\Delta t\propto\Delta x^2$"))
    h = 1.0 / np.array([32, 256]); a.loglog(h, 1.2e-3 * (h / h[-1]), "k:", lw=1.1, label=r"$O(\Delta x)$")
    h = 1.0 / np.array([32, 128]); a.loglog(h, 2.0e-4 * (h / h[-1]) ** 2, "k-.", lw=1.1, label=r"$O(\Delta x^2)$")
    a.set_xlabel(r"$\Delta x$"); a.set_ylabel(r"$\max|u-u_{\rm exact}|$"); a.set_title("(b) error at $t=T$"); a.legend(fontsize=LEG - 3)
    a = ax[2]; S = np.load(os.path.join(D, "sweep_N128.npy"))
    De = np.logspace(-1.3, 1.7, 200); ze = []
    for de in De:
        U, _ = L.exact(L.CASES["sls"]["mu_s"], L.CASES["sls"]["G"], de / L.OMEGA); ze.append(U(np.array([0.6]))[0])
    ze = np.array(ze)
    a.semilogx(De, np.abs(ze), "-", color="black", lw=1.4, label="exact")
    a.semilogx(S[:, 0], S[:, 1], "o", color="red", ms=6, mfc="none", label="present, $N=128$")
    a.set_xlabel(r"$\mathrm{De}=\omega\tau$"); a.set_ylabel(r"velocity amplitude at $y=0.6$")
    a.set_title("(c) response of the SLS layer"); a.legend(fontsize=LEG - 2, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "layer_shear.png"), dpi=200); plt.close(fig)


def fig_disc(out):
    import matplotlib.pyplot as plt
    import iim_disc_shear as S
    D = os.path.join(ROOT, "outputs", "iim_shear")
    el = []
    for f in glob.glob(os.path.join(D, "elastic_Ca*_N96.npy")):
        Ca = float(os.path.basename(f)[len("elastic_Ca"):-len("_N96.npy")]); d, _, th, _ = S.steady(np.load(f)); el.append((Ca, d, th))
    el = np.array(sorted(el))
    ve = []
    for f in glob.glob(os.path.join(D, "sls_Ca0.4_Wi*_N96.npy")):
        Wi = float(os.path.basename(f)[len("sls_Ca0.4_Wi"):-len("_N96.npy")]); d, _, th, _ = S.steady(np.load(f)); ve.append((Wi, d, th))
    ve = np.array(sorted(ve))
    Cs = np.linspace(0.01, 0.65, 120); TE = np.array([S.theory(c)[:2] for c in Cs])
    Ws = np.logspace(-1.3, 1.3, 120); TV = np.array([S.theory(0.4, w)[:2] for w in Ws])
    fig, ax = plt.subplots(1, 2, figsize=FIG2)
    a = ax[0]; b = a.twinx()
    a.plot(Cs, TE[:, 0], "-", color="blue", lw=1.4); a.plot(el[:, 0], el[:, 1], "o", color="blue", mfc="none", ms=6)
    b.plot(Cs, TE[:, 1], "--", color="red", lw=1.4); b.plot(el[:, 0], el[:, 2], "s", color="red", mfc="none", ms=6)
    a.set_xlabel(r"$\mathrm{Ca}=\mu_f\dot\gamma/\mu_s$"); a.set_ylabel("Taylor deformation $D$", color="blue")
    b.set_ylabel(r"inclination $\theta$ (deg)", color="red"); a.set_title("(a) neo-Hookean disc")
    a = ax[1]; c = a.twinx()
    a.semilogx(Ws, TV[:, 0], "-", color="blue", lw=1.4); a.semilogx(ve[:, 0], ve[:, 1], "o", color="blue", mfc="none", ms=6)
    c.semilogx(Ws, TV[:, 1], "--", color="red", lw=1.4); c.semilogx(ve[:, 0], ve[:, 2], "s", color="red", mfc="none", ms=6)
    a.set_xlabel(r"$\mathrm{Wi}=\dot\gamma\tau$"); a.set_ylabel("Taylor deformation $D$", color="blue")
    c.set_ylabel(r"inclination $\theta$ (deg)", color="red"); a.set_title(r"(b) SLS disc, $\mathrm{Ca}_{\rm eq}=0.4$, $G=\mu_s$")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color="k", lw=1.4, label="unbounded theory"), Line2D([], [], color="k", marker="o", ls="", mfc="none", label="present, $N=96$")]
    fig.legend(handles=hs, loc="lower center", ncol=2, fontsize=LEG, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(out, "disc_shear.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    from _plotstyle import apply as _s; _s()
    out = sys.argv[1]; fig_layer(out); fig_disc(out); print("saved", out)
