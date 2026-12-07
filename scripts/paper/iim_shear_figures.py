"""Figures of the two shear examples of the sharp paper (cached runs only).

  layer_shear.png  oscillatory shear of a solid layer between two fluid layers: (a) velocity profiles
                   against the exact solution, (b) maximum error against N, (c) response at a probe in
                   the solid against the Deborah number, with the exact curve
  disc_shear.png   (visco)elastic disc in plane shear: Taylor deformation and inclination against Ca
                   (elastic) and Wi (standard linear solid, Ca_eq = 0.2 and 0.4), with the unbounded
                   steady-state theory; two confinements 2R/H = 1/8 (main) and 1/4
Runs: scripts/runs/runs_new_examples.sh. Usage: python scripts/paper/iim_shear_figures.py <outdir>
"""
import os, sys, glob
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
HERE = os.path.join(ROOT, "benchmarks"); sys.path[:0] = [ROOT, HERE]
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
    """2 x 2: Taylor deformation and inclination of the steady disc against Ca (neo-Hookean) and Wi
    (standard linear solid, G = mu_s, two values of Ca_eq), against the steady state in unbounded shear.
    Main data: R = 0.0625 in a 1 x 1 channel (2R/H = 1/8, N = 192, 12 cells across the radius); small grey
    markers: R = 0.125 in a 2 x 1 channel (2R/H = 1/4, N = 96), whose 10-12% offset is the wall
    confinement. Filled markers: the two extrapolated to 2R/H -> 0 assuming the cubic wall effect,
    q_inf = q_{1/8} - (q_{1/4} - q_{1/8}) / 7 -- the quantity the (unbounded) theory predicts.
    Points appear as their runs finish."""
    import matplotlib.pyplot as plt
    import iim_disc_shear as S
    D = os.path.join(ROOT, "outputs", "iim_shear")
    SMALL, LARGE = "_N192_R0.0625_L1.npy", "_N96.npy"

    def collect(prefix, suffix):
        rows = []
        for f in glob.glob(os.path.join(D, prefix + "*" + suffix)):
            x = float(os.path.basename(f)[len(prefix):-len(suffix)])
            d, _, th, _ = S.steady(np.load(f)); rows.append((x, d, th))
        return np.array(sorted(rows)).reshape(-1, 3)

    def extrap(sm, lg):
        """cubic-in-R/H extrapolation to 2R/H -> 0 where both confinements exist"""
        out = [(x, s1 - (l1 - s1) / 7.0, s2 - (l2 - s2) / 7.0) for x, s1, s2 in sm for xl, l1, l2 in lg if abs(x - xl) < 1e-9]
        return np.array(out).reshape(-1, 3)
    fig, ax = plt.subplots(2, 2, figsize=(10.0, 7.6))
    # (a, b) neo-Hookean disc against Ca
    Cs = np.linspace(0.01, 0.65, 120); TE = np.array([S.theory(c)[:2] for c in Cs])
    sm, lg = collect("elastic_Ca", SMALL), collect("elastic_Ca", LARGE)
    for k, (a, lab) in enumerate(((ax[0, 0], "Taylor deformation $D$"), (ax[0, 1], r"inclination $\theta$ (deg)"))):
        a.plot(Cs, TE[:, k], "--", color="black", lw=1.4)
        a.plot(lg[:, 0], lg[:, 1 + k], "s", color="0.6", ms=4.5, mfc="none")
        a.plot(sm[:, 0], sm[:, 1 + k], "o", color="blue", ms=7, mfc="none", mew=1.4)
        ex = extrap(sm, lg); a.plot(ex[:, 0], ex[:, 1 + k], "o", color="blue", ms=3.6)
        a.set_xlabel(r"$\mathrm{Ca}=\mu_f\dot\gamma/\mu_s$"); a.set_ylabel(lab)
    ax[0, 0].set_title("(a) neo-Hookean disc: deformation"); ax[0, 1].set_title("(b) neo-Hookean disc: inclination")
    # (c, d) standard linear solid against Wi, two Ca_eq
    Ws = np.logspace(-1.3, 1.3, 120)
    for ca, col in ((0.4, "blue"), (0.2, "red")):
        TV = np.array([S.theory(ca, w)[:2] for w in Ws])
        sm, lg = collect(f"sls_Ca{ca:g}_Wi", SMALL), collect(f"sls_Ca{ca:g}_Wi", LARGE)
        for k, a in enumerate((ax[1, 0], ax[1, 1])):
            a.semilogx(Ws, TV[:, k], "--", color=col, lw=1.4)
            if len(lg): a.semilogx(lg[:, 0], lg[:, 1 + k], "s", color="0.6", ms=4.5, mfc="none")
            if len(sm): a.semilogx(sm[:, 0], sm[:, 1 + k], "o", color=col, ms=7, mfc="none", mew=1.4)
            ex = extrap(sm, lg)
            if len(ex): a.semilogx(ex[:, 0], ex[:, 1 + k], "o", color=col, ms=3.6)
    for a, lab in ((ax[1, 0], "Taylor deformation $D$"), (ax[1, 1], r"inclination $\theta$ (deg)")):
        a.set_xlabel(r"$\mathrm{Wi}=\dot\gamma\tau$"); a.set_ylabel(lab)
    ax[1, 0].set_title(r"(c) SLS disc ($G=\mu_s$): deformation"); ax[1, 1].set_title(r"(d) SLS disc ($G=\mu_s$): inclination")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color="k", ls="--", lw=1.4, label=r"theory, unbounded ($2R/H\to0$)"),
          Line2D([], [], color="k", marker="o", ls="", mfc="none", ms=7, mew=1.4, label=r"present, $2R/H=1/8$"),
          Line2D([], [], color="0.6", marker="s", ls="", mfc="none", ms=4.5, label=r"present, $2R/H=1/4$"),
          Line2D([], [], color="k", marker="o", ls="", ms=3.6, label=r"extrapolated to $2R/H\to0$"),
          Line2D([], [], color="blue", lw=3, label=r"$\mathrm{Ca}_{\rm eq}=0.4$"),
          Line2D([], [], color="red", lw=3, label=r"$\mathrm{Ca}_{\rm eq}=0.2$")]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=LEG - 1, frameon=False)
    fig.tight_layout(rect=(0, 0.085, 1, 1)); fig.savefig(os.path.join(out, "disc_shear.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg")
    from _plotstyle import apply as _s; _s()
    out = sys.argv[1]; fig_layer(out); fig_disc(out); print("saved", out)
