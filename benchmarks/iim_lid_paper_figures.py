"""Paper figures for the soft disc in the lid-driven cavity (sharp vs blended, against the references).

Reads the *_area runs of iim_lid_disc.py and the curves of Casquero et al. (2018), Fig. 2(f)
(data/Casquero2018_fig2f_*.csv, from extract_casquero2018_fig2f.py). Distances are nearest-point
distances to Casquero's converged 1024^2 curve, which carries no time stamps; the smooth-weight
centroid is used for every run.

Writes <outdir>/lid_trajectory.png and <outdir>/lid_area.png and prints the numbers quoted in the paper.
Usage: python benchmarks/iim_lid_paper_figures.py <outdir>
"""
import os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iim_lid_disc import OUT, ROOT

CS, CB, CG = "red", "blue", "green"
RUNS = [("sharp_N192", CS, "-", r"sharp, $N=192$"), ("sharp_N128", CS, ":", r"sharp, $N=128$"),
        ("blended_N192", CB, "-", r"blended, $N=192$"), ("blended_N128", CB, ":", r"blended, $N=128$")]


def load(f):
    a = np.load(os.path.join(OUT, f + "_f4_t24_area.npy"))
    cen = a[:, 1:3] if f.startswith("sharp") else a[:, 6:8]     # smooth-weight centroid
    return dict(t=a[:, 0], c=cen, A=a[:, 5], Jmin=a[:, 3], Jmax=a[:, 4])


def ref(k):
    return np.loadtxt(os.path.join(ROOT, "data", f"Casquero2018_fig2f_{k}.csv"), delimiter=",", skiprows=1)


def main(outdir):
    import matplotlib; matplotlib.use("Agg")
    from _plotstyle import apply as _s; _s()
    import matplotlib.pyplot as plt
    cq, s1024, s256 = ref("dcib1024"), ref("sugiyama1024"), ref("sugiyama256")
    tree = cKDTree(cq); R = {f: load(f) for f, *_ in RUNS}
    print("mean / 90th-percentile distance to Casquero 1024^2 (nearest point)")
    for f, *_ in RUNS:
        d = tree.query(R[f]["c"])[0]; print(f"  {f:14s} {d.mean():.2e} / {np.percentile(d, 90):.2e}")
    for nm, P in (("Sugiyama 1024", s1024), ("Sugiyama 256", s256)):
        d = tree.query(P)[0]; print(f"  {nm:14s} {d.mean():.2e} / {np.percentile(d, 90):.2e}")
    s = R["sharp_N192"]
    def tm(a, b):
        x = np.interp(a["t"], b["t"], b["c"][:, 0]); y = np.interp(a["t"], b["t"], b["c"][:, 1])
        d = np.hypot(a["c"][:, 0] - x, a["c"][:, 1] - y); return d.mean(), d.max()
    print("time-matched to sharp N=192: sharp128 %.2e/%.2e  blended192 %.2e/%.2e  blended128 %.2e/%.2e"
          % (*tm(R["sharp_N128"], s), *tm(R["blended_N192"], s), *tm(R["blended_N128"], s)))

    fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.3), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    for a, lims in ((ax[0], None), (ax[1], ((0.45, 0.64), (0.63, 0.81)))):
        a.plot(cq[:, 0], cq[:, 1], ".", color="k", ms=0.5)
        a.plot([], [], "-", color="k", lw=1, label=r"Casquero et al., $1024^2$")
        a.plot(s1024[:, 0], s1024[:, 1], "o", mfc="none", mec="0.4", ms=4.5, label=r"Sugiyama et al., $1024^2$")
        a.plot(s256[:, 0], s256[:, 1], "s", mfc="none", mec="0.7", ms=3.5, label=r"Sugiyama et al., $256^2$")
        for f, c, ls, lab in RUNS:
            a.plot(R[f]["c"][:, 0], R[f]["c"][:, 1], ls, color=c, lw=1.3, label=lab)
        a.set_aspect("equal"); a.set_xlabel("centroid $x$"); a.set_ylabel("centroid $y$")
        if lims: a.set_xlim(*lims[0]); a.set_ylim(*lims[1])
    ax[0].set_title("(a) centroid trajectory, $0\\le t\\le 24$"); ax[1].set_title("(b) inner turns")
    ax[0].legend(fontsize=8, loc="lower left")
    a = ax[2]
    for f, c, ls, lab in RUNS:
        d = tree.query(R[f]["c"])[0]; k = 40                         # running mean over 40 steps: the
        a.semilogy(R[f]["t"], np.convolve(d, np.ones(k) / k, "same"), ls, color=c, lw=1.3, label=lab)  # reference is dotted
    ts = s["t"][cKDTree(s["c"]).query(s1024)[1]]
    a.semilogy(ts, tree.query(s1024)[0], "o", mfc="none", mec="0.4", ms=4, label=r"Sugiyama et al., $1024^2$")
    a.set_xlabel("time"); a.set_ylabel("distance to the Casquero et al. curve"); a.set_ylim(5e-5, 3e-2)
    a.set_title("(c) distance to the converged reference"); a.legend(fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "lid_trajectory.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for f, c, ls, lab in RUNS:
        r = R[f]; ax[0].plot(r["t"], 100 * (r["A"] / r["A"][0] - 1), ls, color=c, lw=1.3, label=lab)
        ax[1].plot(r["t"], r["Jmin"], ls, color=c, lw=1.0); ax[1].plot(r["t"], r["Jmax"], ls, color=c, lw=1.0)
        print(f"  {f:14s} area change at t=24 {100 * (r['A'][-1] / r['A'][0] - 1):+.2f}%  max |change| "
              f"{100 * np.abs(r['A'] / r['A'][0] - 1).max():.2f}%  J in [{r['Jmin'].min():.2f},{r['Jmax'].max():.2f}]")
    ax[0].axhline(0, color="k", lw=0.6); ax[0].set_xlabel("time"); ax[0].set_ylabel(r"area change $A/A_0-1$ (\%)")
    ax[0].set_title("(a) solid area"); ax[0].legend(fontsize=8.5, loc="lower left")
    ax[1].axhline(1, color="k", lw=0.6); ax[1].set_xlabel("time"); ax[1].set_ylabel(r"min and max of $J$ in the solid")
    ax[1].set_title("(b) local volume ratio")
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "lid_area.png"), dpi=200); plt.close(fig)
    print("saved", outdir)


if __name__ == "__main__":
    main(sys.argv[1])
