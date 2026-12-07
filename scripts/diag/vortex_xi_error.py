"""Single vortex T = 8, N = 64: error of the transported reference map against the exact map (each
cell centre traced back to t = 0 by RK4 with 20x finer steps), in the solid and per band layer,
at several times before the breakdown of the transport (spurious solid from t ~ 0.66)."""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_transport_tests as T
from scipy.ndimage import distance_transform_edt
from pyRMT.functions import advect_reference_map, extrapolate_reference_map
N = int(sys.argv[1]) if len(sys.argv) > 1 else 64; TT = 8.0
h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; X, Y = np.meshgrid(xc, xc); Xg, Yg = np.meshgrid(np.arange(N) * h, np.arange(N) * h)
def exact_xi(t):
    x, y = X.copy(), Y.copy(); k = int(np.ceil(t / (0.25 * h / 20))); d = -t / k; s = t
    for _ in range(k):
        f = lambda a, b, tt: T.velocity("vortex", a, b, tt, TT)
        k1 = f(x, y, s); k2 = f(x + .5 * d * k1[0], y + .5 * d * k1[1], s + .5 * d); k3 = f(x + .5 * d * k2[0], y + .5 * d * k2[1], s + .5 * d)
        k4 = f(x + d * k3[0], y + d * k3[1], s + d); x = x + d / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); y = y + d / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]); s += d
    return x, y
phi = T.phi_disc(X, Y); m = (phi <= 0).astype(float); X1, X2 = extrapolate_reference_map(X * m, Y * m, phi, h, h, T.NL)
nstep = int(np.ceil(TT / (0.25 * h))); dt = TT / nstep; checks = [0.2, 0.4, 0.55, 0.62, 0.66]
for n in range(nstep):
    uc, vc = T.velocity("vortex", X, Y, (n + 0.5) * dt, TT)
    phi = T.phi_disc(X1, X2); m = (phi <= 0).astype(float)
    X1 = advect_reference_map(X1, uc, vc, Xg, Yg, dt, h, h, phi, "semilagrangian_cubic", 0.0) * m
    X2 = advect_reference_map(X2, uc, vc, Xg, Yg, dt, h, h, phi, "semilagrangian_cubic", 0.0) * m
    X1, X2 = extrapolate_reference_map(X1, X2, T.phi_disc(X1, X2), h, h, T.NL)
    t = (n + 1) * dt
    if checks and t >= checks[0] - 1e-12:
        checks.pop(0); e1, e2 = exact_xi(t); err = np.hypot(X1 - e1, X2 - e2)
        sol = T.phi_disc(e1, e2) <= 0; lay = distance_transform_edt(~sol)
        cmp_ = (T.phi_disc(X1, X2) <= 0) != sol
        g = np.hypot(*np.gradient(e1, h)) .max()
        print(f't={t:.2f}: |grad xi| max {g:.1f}; xi error solid max {err[sol].max():.1e}; band layer 1 {err[(lay>0)&(lay<=1.5)].max():.1e}, '
              f'2 {err[(lay>1.5)&(lay<=2.5)].max():.1e}, 3-5 {err[(lay>2.5)&(lay<=5)].max():.1e}; cells with wrong side {cmp_.sum()}', flush=True)
    if not checks: break
