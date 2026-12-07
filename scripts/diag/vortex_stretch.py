"""Largest principal stretch in the solid of the single vortex from the exact map (cell centres traced
back to t = 0), at given (T, t, N)."""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_transport_tests as T
def stretch(TT, t, N=256):
    h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; X, Y = np.meshgrid(xc, xc); x, y = X.copy(), Y.copy()
    k = int(np.ceil(t / 1e-3)); d = -t / k; s = t; f = lambda a, b, tt: T.velocity("vortex", a, b, tt, TT)
    for _ in range(k):
        k1 = f(x, y, s); k2 = f(x + .5 * d * k1[0], y + .5 * d * k1[1], s + .5 * d); k3 = f(x + .5 * d * k2[0], y + .5 * d * k2[1], s + .5 * d)
        k4 = f(x + d * k3[0], y + d * k3[1], s + d); x = x + d / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); y = y + d / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]); s += d
    g11, g12 = np.gradient(x, h, axis=1), np.gradient(x, h, axis=0); g21, g22 = np.gradient(y, h, axis=1), np.gradient(y, h, axis=0)
    sol = T.phi_disc(x, y) <= 0; sv = []
    for a, b, c, e in zip(g11[sol], g12[sol], g21[sol], g22[sol]):
        sv.append(1.0 / np.linalg.svd(np.array([[a, b], [c, e]]), compute_uv=False).min())   # stretch = 1/min sv of grad xi
    return max(sv)
for TT, t, lab in ((2.0, 1.0, 'T=2 peak (works)'), (8.0, 0.66, 'T=8 onset N=64'), (8.0, 0.87, 'T=8 onset N=128'), (8.0, 4.0, 'T=8 peak')):
    print(f'{lab:18s} t={t}: max stretch in the solid {stretch(TT, t):.2f}', flush=True)
