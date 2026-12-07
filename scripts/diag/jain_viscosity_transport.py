"""Oscillating disc with the viscosity raised to mu (jain_rm otherwise): do the kept-band and the
stream-function transports run when the interfacial shear layer is resolved? Settings by environment
(PYRMT_XI_KEEP, PYRMT_XI_TRANSPORT). Usage: ... mu N [N ...]"""
import os, sys, warnings; warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks')); sys.path.insert(0, ROOT)
import numpy as np, iim_tg_cases as T
mu = float(sys.argv[1]); T.CASES['visc'] = dict(T.CASES['jain_rm'], mu_f=mu)
tag = f'keep{T.XI_KEEP} {T.XI_TRANSPORT}'
for N in [int(a) for a in sys.argv[2:]]:
    h, _ = T.run('visc', N); t, KE, W, A, D, _, dis = h.T[:7]
    e = (KE + W + np.cumsum(dis * np.diff(t, prepend=0.0))) / (KE[0] + W[0]) - 1; a = A / A[0] - 1
    print(f'mu={mu:g} [{tag}] N={N}: t_end {t[-1]:.2f} area min {100 * a.min():+.3f}% max {100 * a.max():+.3f}% end {100 * a[-1]:+.3f}% | W peak {W.max():.5f} | e_E max {100 * np.abs(e).max():.2f}%', flush=True)
