"""Oscillating disc (jain_rm, N given): is the clamp of the bicubic interpolation to the stencil range
what keeps the coupled scheme stable? The semi-Lagrangian transport of the map is replaced by a copy
with the clamp removed from the velocity interpolation (backtrace), from the map interpolation, or both."""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import numpy as np, iim_tg_cases as T, pyRMT.functions as FN
from pyRMT.interpolators import bicubic_interpolate as cl
from vortex_area_sources import cr_noclamp as nc
def make(vel, val):
    def adv(q, a, b, X, Y, dt, dx, dy):
        Ny, Nx = q.shape; f = lambda Xq, Yq: (vel(a, Xq, Yq, dx, dy, Nx, Ny), vel(b, Xq, Yq, dx, dy, Nx, Ny))
        k1 = f(X, Y); k2 = f(X - .5 * dt * k1[0], Y - .5 * dt * k1[1]); k3 = f(X - .5 * dt * k2[0], Y - .5 * dt * k2[1]); k4 = f(X - dt * k3[0], Y - dt * k3[1])
        Xb = X - dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); Yb = Y - dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        qp = np.pad(q, 2, mode="reflect", reflect_type="odd"); return val(qp, Xb + 2 * dx, Yb + 2 * dy, dx, dy, Nx + 4, Ny + 4)
    return adv
N = int(sys.argv[1])
for lab, vel, val in (("both clamped (copy of the solver)", cl, cl), ("velocity unclamped", nc, cl), ("map unclamped", cl, nc), ("both unclamped", nc, nc)):
    FN.advect_semilagrangian_cubic_rk4 = make(vel, val)
    h, _ = T.run('jain_rm', N); t, KE, W, A, D, _, dis = h.T[:7]
    e = (KE + W + np.cumsum(dis * np.diff(t, prepend=0.0))) / (KE[0] + W[0]) - 1
    print(f'N={N} {lab:34s}: t_end {t[-1]:.2f} area end {100 * (A[-1] / A[0] - 1):+.3f}% W peak {W.max():.5f} e_E max {100 * np.abs(e).max():.2f}%', flush=True)
