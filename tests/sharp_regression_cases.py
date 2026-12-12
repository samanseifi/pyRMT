"""Short runs of the sharp-interface drivers, for the regression test (tests/test_sharp_regression.py).

Each case runs a validated driver on a coarse grid for a few steps and returns a few numbers that
depend on every part of the step (velocity, pressure, solid map, energies). The values recorded in
tests/data/sharp_regression.json come from the code before the solver refactor; the refactor must
reproduce them. Regenerate only for an intended change of the results:
    python tests/sharp_regression_cases.py --write
"""
import io, os, sys, json, contextlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "benchmarks")]
for k in [k for k in os.environ if k.startswith("PYRMT_")]:      # the defaults only
    del os.environ[k]
DATA = os.path.join(ROOT, "tests", "data", "sharp_regression.json")


def _quiet(f, *a, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **kw)


def _norms(*arrs):
    return [float(np.sqrt(np.mean(np.asarray(a, float) ** 2))) for a in arrs]


def case_tg_jain():
    import iim_tg_cases as T
    T.CASES["reg"] = dict(T.CASES["jain_rm"], t_end=0.05)
    h, _ = _quiet(T.run, "reg", 32)
    return [float(x) for x in h[-1]]


def case_tg_sls():
    import iim_tg_cases as T
    T.CASES["reg_sls"] = dict(T.CASES["sls"], t_end=0.03, snaps=())
    h, _ = _quiet(T.run, "reg_sls", 32, 1.0, branch="gform")
    return [float(x) for x in h[-1]]


def case_vortex():
    import iim_vortex_disc as V
    d = _quiet(V.run_sharp, 32, 0.05, model="gform")
    return [float(d["KE"]), float(d["W"])] + _norms(d["uc"], d["vc"], d["p"])


def case_lid():
    import iim_lid_disc as L
    tr = _quiet(L.run_sharp, 32, 4, t_end=0.2, log_every=1e9)
    return [float(x) for x in tr[-1]]


def case_layer():
    import iim_layer_shear as L
    r = _quiet(L.run, 32, "sls", periods=0.05)
    return [r["emax"], r["el2"]] + _norms(r["u"])


def case_disc_shear():
    import iim_disc_shear as S
    h = _quiet(S.run, 32, 0.5, G=0.5, tau=1.0, t_end=0.1)
    return [float(x) for x in np.asarray(h)[-1]]


def case_moving():
    import iim_moving_disc as M
    M.T_END = 0.05
    h = _quiet(M.run, 32, "sharp")
    return [float(x) for x in h[-1]]


def case_static():
    import iim_eigenstress_pressure as EP
    u, v, p, phi = _quiet(EP.steady, 32, "sharp")
    return _norms(u, v, p)


CASES = {k[5:]: f for k, f in sorted(globals().items()) if k.startswith("case_")}


if __name__ == "__main__":
    out = {}
    for name, f in CASES.items():
        out[name] = f(); print(name, ["%.12e" % x for x in out[name]], flush=True)
    if "--write" in sys.argv:
        json.dump(out, open(DATA, "w"), indent=1); print("written", DATA)
