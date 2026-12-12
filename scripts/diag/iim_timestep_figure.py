"""Separate temporal and spatial effects in the gform timestep sweep.

Use the nine runs of iim_timestep_sweep.py along three refinement paths:
  dt ~ h:   (64, 1),   (128, 1),   (256, 1)
  dt ~ h^2: (64, 1),   (128, 1/2), (256, 1/4)
  fixed dt: (64, 1/4), (128, 1/2), (256, 1)
The fixed-dt path has exactly 580 steps on every grid. Its spatial differences
approach a time-discrete solution, not necessarily the exact continuous solution.
Also report bulk velocity after first-order time extrapolation from f=1/2,1/4.

Usage: python scripts/diag/iim_timestep_figure.py
Reads outputs/iim_timestep_sweep/runs; writes refinement_paths.json and
diagnostics.{png,pdf} there. Includes additional timestep factors when available.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iim_timestep_sweep as S
import numpy as np

PATHS = {
    "dt_h": ((64, 1.0), (128, 1.0), (256, 1.0)),
    "dt_h2": ((64, 1.0), (128, 0.5), (256, 0.25)),
    "fixed_dt": ((64, 0.25), (128, 0.5), (256, 1.0)),
}
KEYS = ("velocity", "velocity_bulk", "pressure_bulk", "kinetic", "strain")


def shared_masks(a, b):
    m, mu, mv = S.masks(a["phi"])
    fine = S.masks(b["phi"])[0]
    m = m & (S.restrict(fine.astype(float)) == 1.0)
    mu &= np.concatenate((m[:, :1], m[:, :-1] & m[:, 1:], m[:, -1:]), axis=1)
    mv &= np.concatenate((m[:1], m[:-1] & m[1:], m[-1:]), axis=0)
    return m, mu, mv


def analyse():
    F = {}
    for filename in sorted(os.listdir(os.path.join(S.OUT, "runs"))):
        if not filename.endswith(".npz") or filename.endswith(".tmp.npz"):
            continue
        with np.load(os.path.join(S.OUT, "runs", filename)) as d:
            F[int(d["N"]), float(d["factor"])] = dict(d)
    for key in ("source_sha", "driver_sha"):
        if len({str(d[key]) for d in F.values()}) != 1:
            raise RuntimeError(f"Mixed {key} in sweep")
    grids = sorted({n for n, f in F})
    ref = {n: F[n, min(f for nn, f in F if nn == n)] for n in grids}
    mask = {n: shared_masks(ref[n], ref[2*n]) for n in grids if 2*n in grids}
    temporal, paths = {}, {}
    for n in grids:
        factors = sorted((f for nn, f in F if nn == n), reverse=True)
        rows = []
        for a, b in zip(factors, factors[1:]):
            rows.append(dict(factor=a, next_factor=b, dt=float(F[n,a]["dt"]),
                             **S.metrics(F[n,a], F[n,b], S.masks(ref[n]["phi"]))))
        orders = [{k:float(np.log2(a[k]/b[k])) for k in KEYS} for a,b in zip(rows, rows[1:])]
        temporal[n] = dict(differences=rows, apparent_orders=orders)
    for name, points in PATHS.items():
        variants = {}
        for corrected in (False, True):
            rows = []
            for (n, f), (nn, ff) in zip(points, points[1:]):
                rows.append(dict(N=n, factor=f, next_factor=ff,
                                 **S.metrics(F[n,f], F[nn,ff], mask[n], True, corrected)))
            orders = {k:float(np.log2(rows[0][k]/rows[1][k])) for k in KEYS}
            variants["corrected" if corrected else "ordinary"] = dict(differences=rows, orders=orders)
        variants["timesteps"] = [float(F[p]["dt"]) for p in points]
        paths[name] = variants
    # Extrapolate smooth bulk fields only: across a moving interface this is not
    # a uniformly valid pointwise time expansion. Use a fixed common bulk mask.
    zero = {}
    for n in grids:
        a, b = F[n,0.5], F[n,0.25]; da, db = float(a["dt"]), float(b["dt"])
        zero[n] = dict(b)
        for k in ("u", "v"):
            zero[n][k] = (da*b[k] - db*a[k])/(da-db)
    ex = []
    for n in grids:
        if 2*n in grids:
            ex.append(S.metrics(zero[n], zero[2*n], mask[n], True)["velocity_bulk"])
    summary = dict(source_sha=str(next(iter(F.values()))["source_sha"]), temporal=temporal, paths=paths,
                   extrapolated_bulk_velocity=dict(differences=ex, order=float(np.log2(ex[0]/ex[1]))))
    with open(os.path.join(S.OUT, "refinement_paths.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for n, data in temporal.items():
        print(f"N={n} temporal orders:")
        for order in data["apparent_orders"]:
            print("  " + " ".join(f"{k}={order[k]:.3f}" for k in KEYS))
    for name, variants in paths.items():
        print(name, "timesteps", variants["timesteps"])
        for kind in ("ordinary", "corrected"):
            print("  " + kind + ": " + " ".join(f"{k}={variants[kind]['orders'][k]:.3f}" for k in KEYS))
    print("Time-extrapolated bulk velocity:", summary["extrapolated_bulk_velocity"])
    return summary


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.5))
    for n, data in summary["temporal"].items():
        rows = data["differences"]; dt = [r["dt"] for r in rows]
        for a, key in zip(ax[0], ("velocity", "pressure_bulk")):
            a.loglog(dt, [r[key] for r in rows], "o-", label=f"N={n}")
    names = {"dt_h": r"$\Delta t\propto h$", "dt_h2": r"$\Delta t\propto h^2$", "fixed_dt": r"fixed $\Delta t$"}
    for name, color in zip(PATHS, ("tab:blue", "tab:orange", "tab:green")):
        variants = summary["paths"][name]
        for kind, style in (("ordinary", "o--"), ("corrected", "o-")):
            rows = variants[kind]["differences"]; h = [1/r["N"] for r in rows]
            ax[1,0].loglog(h, [r["velocity"] for r in rows], style, color=color,
                          label=names[name] if kind == "corrected" else None)
        rows = variants["corrected"]["differences"]
        ax[1,1].loglog(h, [r["velocity_bulk"] for r in rows], "o-", color=color, label=names[name])
    # Reference slopes anchored below the measured errors.
    rows = summary["temporal"][max(summary["temporal"])]["differences"]
    dt = np.array([r["dt"] for r in rows]); guide = 0.7*rows[-1]["velocity"]*dt/dt[-1]
    ax[0,0].loglog(dt, guide, "k:", label=r"$O(\Delta t)$")
    for a in ax[1]:
        h = np.array([1/64, 1/128]); base = min(line.get_ydata()[-1] for line in a.lines)*0.7
        a.loglog(h, base*(h/h[-1])**2, "k:", label=r"$O(h^2)$")
    ax[0,0].set(title="(a) Temporal: native velocity", ylabel="Successive-step difference")
    ax[0,1].set(title="(b) Temporal: bulk pressure", ylabel="Successive-step difference")
    ax[1,0].set(title="(c) Spatial: native velocity", ylabel="Successive-grid difference")
    ax[1,1].set(title="(d) Spatial: bulk velocity", ylabel="Successive-grid difference")
    for a in ax[0]:
        a.set_xlabel(r"$\Delta t$ of the larger step")
        a.set_xticks([0.0005, 0.001, 0.002, 0.004],
                     labels=[r"$5\times10^{-4}$", r"$10^{-3}$", r"$2\times10^{-3}$", r"$4\times10^{-3}$"])
    for a in ax[1]:
        a.set_xlabel(r"$h$ of the coarser grid")
        a.set_xticks([1/128, 1/64], labels=["1/128", "1/64"])
    for a in ax.flat:
        a.xaxis.set_minor_formatter(NullFormatter())
        a.legend(fontsize=8); a.grid(True, which="both", alpha=0.2)
    fig.text(0.5, 0.01, "Panel (c): solid = jump-corrected comparison; dashed = ordinary comparison. Solver unchanged.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0,0.035,1,1))
    fig.savefig(os.path.join(S.OUT, "diagnostics.png"), dpi=180)
    fig.savefig(os.path.join(S.OUT, "diagnostics.pdf")); plt.close(fig)


if __name__ == "__main__":
    plot(analyse())
