"""Oscillating disc (jain_rm): energy-budget residual with one ingredient of the step changed at a time.
Residual = (KE + W + int dissipation)/E0 - 1, reported as its largest magnitude on [0,1] and at t = 1.
Usage: ... N variant [variant ...]; variants: base, grid, solid_vel, noJ2, keep9, keepsolid, plane,
bilinear, cells, noiso, weno5, central2"""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_tg_cases as T
V = dict(base={}, grid=dict(xv="grid"), solid_vel=dict(xv="solid"), noJ2=dict(J2=False), keep9=dict(stress_keep="nb9"),
         keepsolid=dict(stress_keep="solid"), plane=dict(xi_order=1), bilinear=dict(scheme="semilagrangian"),
         cells=dict(bulk="cells"), noiso=dict(isochoric=False), weno5=dict(scheme="weno5"), central2=dict(scheme="central2"))
N = int(sys.argv[1]); D0 = dict(T.ABL)
for name in sys.argv[2:]:
    o = dict(V[name]); xv = o.pop("xv", T.XI_VELOCITY); T.ABL = dict(D0, **o)
    h, _ = T.run('jain_rm', N, xi_velocity=xv); t, KE, W, A, D, dis = h.T[:6]
    e = (KE + W + np.cumsum(dis * np.diff(t, prepend=0.0))) / (KE[0] + W[0]) - 1
    i5 = np.argmin(abs(t - 0.5))
    print(f'N={N} {name:10s}: t_end {t[-1]:.2f}  residual max {100 * abs(e).max():.2f}%  t=0.5 {100 * e[i5]:+.2f}%  t=1 {100 * e[-1]:+.2f}%'
          f'  | W peak {W.max():.5f}  area {100 * (A[-1] / A[0] - 1):+.2f}%', flush=True)
