"""Energy-budget residual of the Jain Taylor-Green flow with the solid stress switched off.

Separates the residual of the fluid scheme and of the diagnostic (KE + W + int dissipation) from
the part caused by the interface: with mu_s = G = 0 the disc is a passive fluid region.
Usage: python benchmarks/diag/tg_budget_fluid.py N
"""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_tg_cases as T
N = int(sys.argv[1])
T.CASES['fluid'] = dict(T.CASES['jain_rm'], mu_s=0.0, G=0.0)
h, _ = T.run('fluid', N, xi_velocity=T.XI_VELOCITY); t, KE, W, A, D, dis = h.T[:6]
Ed = np.cumsum(dis * np.diff(t, prepend=0.0)); tot = KE + W + Ed; E0 = KE[0] + W[0]
e = tot / E0 - 1
print(f'fluid-only N={N}: residual t=0.5 {100*e[np.argmin(abs(t-0.5))]:+.3f}%  t=1 {100*e[-1]:+.3f}%  max|.| {100*abs(e).max():.3f}%  '
      f'dissipated {100*Ed[-1]/E0:.2f}% of E0, KE(1)/KE0 {KE[-1]/KE[0]:.5f}, exact decay {np.exp(-2*T.CASES["fluid"]["mu_f"]*2*(2*np.pi)**2*t[-1]):.5f}', flush=True)
