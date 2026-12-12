"""Timestep refinement of the sharp paper's gform Taylor--Green disc.

Reuse iim_vortex_disc.run_sharp from this repository (or another checkout, --solver-root) without changing
its update. Save native MAC velocities and final derivative jumps as well as the
usual cell-centred fields. Each cache records the numerical-source hash and actual
step size; existing paper caches are never read or overwritten.

Usage: python scripts/diag/iim_timestep_sweep.py [--solver-root <another checkout>]
       python scripts/diag/iim_timestep_sweep.py --grids 64 128 --factors 1 .5 .25
       python scripts/diag/iim_timestep_sweep.py --analyse-only
       python scripts/diag/iim_timestep_sweep.py --check
Outputs: outputs/iim_timestep_sweep/{runs,summary.json,convergence.png}.
"""
import os, sys, time, json, hashlib, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "outputs", "iim_timestep_sweep")
# Small dense extension solves should not launch a full BLAS thread pool.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(OUT, "numba_cache"))
sys.dont_write_bytecode = True

import numpy as np
from scipy import ndimage as ndi

NS, FACTORS, T_END = (64, 128, 256), (1.0, 0.5, 0.25), 0.6
rms = lambda x: float(np.sqrt(np.mean(x * x)))
restrict = lambda f: 0.25 * (f[::2, ::2] + f[1::2, ::2] + f[::2, 1::2] + f[1::2, 1::2])


def source_hash(root):
    paths = [os.path.join(root, "benchmarks", "iim_vortex_disc.py")]
    paths += sorted(os.path.join(root, "pyRMT", f) for f in os.listdir(os.path.join(root, "pyRMT")) if f.endswith(".py"))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(os.path.relpath(path, root).encode())
        with open(path, "rb") as f:
            digest.update(f.read())
    return digest.hexdigest()


def faces(f, ax):
    """Cell-to-face average, with linear extrapolation at the two domain walls."""
    q = np.moveaxis(f, ax, -1)
    out = np.concatenate(((1.5 * q[:, :1] - 0.5 * q[:, 1:2]),
                          0.5 * (q[:, :-1] + q[:, 1:]),
                          (1.5 * q[:, -1:] - 0.5 * q[:, -2:-1])), axis=1)
    return np.moveaxis(out, -1, ax)


def midpoint(a, b, pa, pb, ga, gb, h, corrected):
    """Interpolate across half a coarse cell; remove a known derivative kink.

    g is the outside-minus-inside derivative jump along the interpolation axis.
    For a continuous piecewise-linear field, the ordinary midpoint excess is
    h * jump_left_to_right * min(theta, 1-theta) / 2.
    """
    q = 0.5 * (a + b)
    if corrected:
        cut = (pa <= 0) != (pb <= 0)
        theta = np.where(cut, pa / np.where(cut, pa - pb, 1.0), 0.0)
        jump = np.where(pa <= 0, 1.0, -1.0) * ((1 - theta) * ga + theta * gb)
        q -= np.where(cut, 0.5 * h * jump * np.minimum(theta, 1 - theta), 0.0)
    return q


def restrict_faces(f, corrected=False):
    """Fine MAC faces to coarse MAC faces (no face-to-cell averaging).

    u shares x coordinates and interpolates only in y; v shares y coordinates and
    interpolates only in x. The corrected form uses final reconstructed jumps.
    """
    h = 1.0 / f["phi"].shape[0]
    u, v = f["u"], f["v"]
    pu, pv = faces(f["phi"], 1), faces(f["phi"], 0)
    gu, gv = faces(f["uy_jump"], 1), faces(f["vx_jump"], 0)
    ur = midpoint(u[::2, ::2], u[1::2, ::2], pu[::2, ::2], pu[1::2, ::2],
                  gu[::2, ::2], gu[1::2, ::2], h, corrected)
    vr = midpoint(v[::2, ::2], v[::2, 1::2], pv[::2, ::2], pv[::2, 1::2],
                  gv[::2, ::2], gv[::2, 1::2], h, corrected)
    return ur, vr


def masks(phi, width=0.06):
    """Fixed physical bulk band; both cells adjoining a face must be in the bulk."""
    s = phi <= 0; n = len(phi)
    dist = np.where(s, ndi.distance_transform_edt(s), ndi.distance_transform_edt(~s)) / n
    m = dist > width
    mu = np.concatenate((m[:, :1], m[:, :-1] & m[:, 1:], m[:, -1:]), axis=1)
    mv = np.concatenate((m[:1], m[:-1] & m[1:], m[-1:]), axis=0)
    return m, mu, mv


def metrics(a, b, mask, spatial=False, corrected=False):
    m, mu, mv = mask
    u, v = restrict_faces(b, corrected) if spatial else (b["u"], b["v"])
    du, dv = a["u"] - u, a["v"] - v
    p = restrict(b["p"]) if spatial else b["p"]
    dp = a["p"] - p; dp -= dp[m].mean()
    ac, bc = a["hist"], b["hist"]
    return dict(velocity=float(np.sqrt(np.mean(du ** 2) + np.mean(dv ** 2))),
                velocity_bulk=float(np.sqrt(np.mean(du[mu] ** 2) + np.mean(dv[mv] ** 2))),
                pressure_bulk=rms(dp[m]),
                kinetic=rms(ac[:, 1] - np.interp(ac[:, 0], bc[:, 0], bc[:, 1])),
                strain=rms(ac[:, 2] - np.interp(ac[:, 0], bc[:, 0], bc[:, 2])))


def run(root, grids, factors):
    sys.path.insert(0, root); sys.path.insert(0, os.path.join(root, "benchmarks"))
    import iim_vortex_disc as V
    from pyRMT import iim, functions, refconf
    if os.path.realpath(V.ROOT) != os.path.realpath(root):
        raise RuntimeError("Imported benchmark from the wrong worktree")
    sha = source_hash(root)
    with open(__file__, "rb") as f:
        driver_sha = hashlib.sha256(f.read()).hexdigest()
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    pack, energies = V._pack, V._energies

    def pack_faces(u, v, p, phi, X1, X2, p11, p12, p22, model, G, h, Xc, Yc):
        out = pack(u, v, p, phi, X1, X2, p11, p12, p22, model, G, h, Xc, Yc)
        b = refconf.finger(p11, p12, p22, X1, X2, h)
        b11, b12, b22 = V._extend(list(b), V._nb(phi <= 0, False), h)
        tr = 0.5 * (b11 + b22); near = phi < (V.NL - 1) * h
        stress = [np.where(near, G * x, 0.0) for x in (b11 - tr, b12, b22 - tr)]
        jumps = V.traction_jumps(phi, *stress, V.P["mu_f"])
        out.update(u=u.copy(), v=v.copy(), uy_jump=jumps["uy"], vx_jump=jumps["vx"])
        return out

    V._pack = pack_faces
    try:
        for n in grids:
            for factor in factors:
                path = os.path.join(OUT, "runs", f"gform_N{n}_f{factor:g}.npz")
                if os.path.isfile(path):
                    with np.load(path) as d:
                        if str(d["source_sha"]) != sha or str(d["driver_sha"]) != driver_sha:
                            raise RuntimeError(f"Source hash mismatch: {path}")
                    print(f"cached N={n} factor={factor:g}", flush=True); continue
                if source_hash(root) != sha:
                    raise RuntimeError("Numerical sources changed during the sweep")
                started = time.monotonic(); count = 0

                def progress(*args):
                    nonlocal count
                    count += 1
                    if count % 100 == 0:
                        print(f"  N={n} f={factor:g} step={count} elapsed={time.monotonic()-started:.0f}s", flush=True)
                    return energies(*args)

                V._energies = progress
                print(f"run N={n} factor={factor:g}", flush=True)
                d = V.run_sharp(n, T_END, model="gform", tau=np.inf, dt_scale=factor, history=True)
                V._energies = energies
                if source_hash(root) != sha:
                    raise RuntimeError("Numerical sources changed during the run")
                for key in ("u", "v", "p", "phi", "hist", "uy_jump", "vx_jump"):
                    if not np.isfinite(d[key]).all():
                        raise FloatingPointError(f"Nonfinite {key}, N={n}, factor={factor}")
                np.testing.assert_allclose(d["uc"], 0.5 * (d["u"][:, :-1] + d["u"][:, 1:]), atol=0, rtol=0)
                np.testing.assert_allclose(d["vc"], 0.5 * (d["v"][:-1] + d["v"][1:]), atol=0, rtol=0)
                np.testing.assert_allclose(d["hist"][-1, 0], T_END, atol=1e-14, rtol=0)
                d.update(N=n, factor=factor, dt=d["hist"][0, 0], t_end=T_END,
                         source_sha=sha, driver_sha=driver_sha, solver_root=root,
                         parameters=json.dumps(V.P, sort_keys=True), model="gform", tau=np.inf,
                         div_second=iim.DIV_SECOND, div_centre_side=iim.DIV_CENTRE_SIDE,
                         extrap_order=functions.EXTRAP_ORDER, wall_seconds=time.monotonic()-started)
                np.savez_compressed(path + ".tmp.npz", **d); os.replace(path + ".tmp.npz", path)
                print(f"done N={n} factor={factor:g}: {len(d['hist'])} steps, {d['wall_seconds']:.1f}s", flush=True)
    finally:
        V._pack, V._energies = pack, energies


def analyse(grids, factors):
    F = {}
    for n in grids:
        for f in factors:
            with np.load(os.path.join(OUT, "runs", f"gform_N{n}_f{f:g}.npz")) as d:
                F[n, f] = dict(d)
    for key in ("source_sha", "driver_sha"):
        if len({str(d[key]) for d in F.values()}) != 1:
            raise RuntimeError(f"Mixed {key} in sweep")
    temporal, spatial = [], []
    for n in grids:
        mask = masks(F[n, min(factors)]["phi"])
        for a, b in zip(factors, factors[1:]):
            row = dict(N=n, factor=a, next_factor=b, dt=float(F[n, a]["dt"]),
                       next_dt=float(F[n, b]["dt"]), **metrics(F[n, a], F[n, b], mask))
            temporal.append(row)
    for n in grids:
        if 2*n not in grids:
            continue
        mask = masks(F[n, min(factors)]["phi"])
        # Use the same bulk region at every step size, excluding both grids' interfaces.
        fine = masks(F[2*n, min(factors)]["phi"])[0]
        shared = mask[0] & (restrict(fine.astype(float)) == 1.0)
        mask = (shared,
                mask[1] & np.concatenate((shared[:, :1], shared[:, :-1] & shared[:, 1:], shared[:, -1:]), axis=1),
                mask[2] & np.concatenate((shared[:1], shared[:-1] & shared[1:], shared[-1:]), axis=0))
        for factor in factors:
            for corrected in (False, True):
                row = dict(N=n, factor=factor, corrected=corrected,
                           **metrics(F[n, factor], F[2*n, factor], mask, True, corrected))
                spatial.append(row)
    summary = dict(source_sha=str(next(iter(F.values()))["source_sha"]),
                   grids=list(grids), factors=list(factors), temporal=temporal, spatial=spatial)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    for n in grids:
        rows = [r for r in temporal if r["N"] == n]
        print(f"N={n}: timestep differences (native velocity, bulk velocity, bulk pressure)")
        for r in rows:
            print(f"  {r['factor']:g}->{r['next_factor']:g}: " + " ".join(f"{r[k]:.5e}" for k in ("velocity", "velocity_bulk", "pressure_bulk")))
        for a, b in zip(rows, rows[1:]):
            print("  apparent orders: " + " ".join(f"{np.log2(a[k]/b[k]):.3f}" for k in ("velocity", "velocity_bulk", "pressure_bulk")))
    for factor in factors:
        for corrected in (False, True):
            rows = [r for r in spatial if r["factor"] == factor and r["corrected"] == corrected]
            print(f"Spatial differences f={factor:g}, corrected={corrected}")
            for r in rows:
                print(f"  {r['N']}/{2*r['N']}: " + " ".join(f"{r[k]:.5e}" for k in ("velocity", "velocity_bulk", "pressure_bulk")))
            for a, b in zip(rows, rows[1:]):
                print("  orders: " + " ".join(f"{np.log2(a[k]/b[k]):.3f}" for k in ("velocity", "velocity_bulk", "pressure_bulk")))
    plot(summary)


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for n in summary["grids"]:
        rows = [r for r in summary["temporal"] if r["N"] == n]
        ax[0].loglog([r["dt"] for r in rows], [r["velocity"] for r in rows], "o-", label=f"N={n}")
    for factor in summary["factors"]:
        for corrected in (False, True):
            rows = [r for r in summary["spatial"] if r["factor"] == factor and r["corrected"] == corrected]
            ax[1].loglog([1/r["N"] for r in rows], [r["velocity"] for r in rows],
                         "o-" if corrected else "o--", label=f"f={factor:g}, " + ("jump-corrected" if corrected else "ordinary"))
    ax[0].set(xlabel=r"$\Delta t$", ylabel="Native velocity difference", title="Fixed-grid timestep refinement")
    ax[1].set(xlabel=r"$h$ of coarse grid", ylabel="Native velocity difference", title="Spatial comparison operators")
    for a in ax:
        a.legend(fontsize=8); a.grid(True, which="both", alpha=0.2)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "convergence.png"), dpi=180)
    fig.savefig(os.path.join(OUT, "convergence.pdf")); plt.close(fig)


def check():
    # Exact continuous piecewise-linear fields, either interface orientation.
    for theta in (0.1, 0.4, 0.6, 0.9):
        for sign in (-1, 1):
            pa, pb = np.array([-sign*theta]), np.array([sign*(1-theta)])
            a = np.array([0.0]); b = np.array([1 + 3*(1-theta)])
            actual = 0.5 + 3*max(0.5-theta, 0)
            q = midpoint(a, b, pa, pb, np.array([sign*3.0]), np.array([sign*3.0]), 1.0, True)
            np.testing.assert_allclose(q, actual, atol=1e-14, rtol=0)
    n = 16; xc = (np.arange(n)+0.5)/n; xf = np.arange(n+1)/n
    u = 2*xf[None, :] + 3*xc[:, None]; v = 2*xc[None, :] + 3*xf[:, None]
    f = dict(u=u, v=v, phi=np.ones((n, n)), uy_jump=np.zeros((n,n)), vx_jump=np.zeros((n,n)))
    ur, vr = restrict_faces(f, True); c=(np.arange(n//2)+.5)/(n//2); e=np.arange(n//2+1)/(n//2)
    np.testing.assert_allclose(ur, 2*e[None, :]+3*c[:, None], atol=1e-14, rtol=0)
    np.testing.assert_allclose(vr, 2*c[None, :]+3*e[:, None], atol=1e-14, rtol=0)
    print("Diagnostic checks passed: kink correction and staggered-grid alignment.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver-root", default=ROOT)
    parser.add_argument("--grids", nargs="+", type=int, default=NS)
    parser.add_argument("--factors", nargs="+", type=float, default=FACTORS)
    parser.add_argument("--analyse-only", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    grids = sorted(set(args.grids)); factors = sorted(set(args.factors), reverse=True)
    if min(grids) < 8 or min(factors) <= 0:
        parser.error("grids must be >=8 and timestep factors positive")
    if args.check:
        check()
    else:
        if not args.analyse_only:
            run(os.path.abspath(args.solver_root), grids, factors)
        analyse(grids, factors)
